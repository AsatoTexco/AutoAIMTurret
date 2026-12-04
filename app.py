import argparse
import atexit
import datetime
import ipaddress
import os
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
from flask import Flask, Response, jsonify, redirect, render_template, request
from werkzeug.serving import ThreadedWSGIServer, WSGIRequestHandler

from turret_controller import (
    DEFAULT_STREAM_URL,
    DEFAULT_TURRET_URL,
    AutoAimEngine,
    us_to_deg,
)

# Enable HTTP/1.1 keep-alive so single-flight GET /servo requests reuse TCP connections
WSGIRequestHandler.protocol_version = "HTTP/1.1"


class QuietStatusRequestHandler(WSGIRequestHandler):
    """HTTP/1.1 WSGI request handler with TCP_NODELAY that suppresses routine 200/204 access logs."""

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    _QUIET_PATHS = ("/api/status", "/servo", "/api/frame.jpg", "/api/vr_info")

    def make_environ(self):
        env = super().make_environ()
        if isinstance(self.connection, ssl.SSLSocket):
            env["wsgi.url_scheme"] = "https"
        else:
            env["wsgi.url_scheme"] = "http"
        return env

    def log_request(self, code="-", size="-"):
        path = (getattr(self, "path", "") or "").split("?", 1)[0]
        try:
            status_code = int(code)
        except (TypeError, ValueError):
            status_code = None
        if status_code in (200, 204) and path in self._QUIET_PATHS:
            return
        super().log_request(code, size)


class DualProtocolWSGIServer(ThreadedWSGIServer):
    """Single-port HTTP + HTTPS server on port 5000 (auto-detects TLS ClientHello 0x16)."""

    def __init__(self, host, port, flask_app, dual_ssl_ctx=None, **kwargs):
        self._dual_ssl_ctx = dual_ssl_ctx
        super().__init__(host, port, flask_app, **kwargs)

    def process_request_thread(self, request, client_address):
        if self._dual_ssl_ctx is not None:
            try:
                request.settimeout(3.0)
                first = request.recv(1, socket.MSG_PEEK)
                request.settimeout(None)
                if not first:
                    self.shutdown_request(request)
                    return
                if first == b"\x16":
                    request = self._dual_ssl_ctx.wrap_socket(request, server_side=True)
            except (ssl.SSLError, OSError):
                self.shutdown_request(request)
                return
        super().process_request_thread(request, client_address)


app = Flask(__name__)
engine: Optional[AutoAimEngine] = None
_web_server = None
_vr_server_info = {
    "https_enabled": False,
    "port": 5000,
    "lan_ips": [],
    "https_urls": [],
}


def _get_lan_ips() -> List[str]:
    """Discover non-loopback IPv4 addresses of this host for LAN HTTPS SAN certs."""
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.2)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.add(ip)
        finally:
            s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and not ip.startswith("169.254."):
                ips.add(ip)
    except OSError:
        pass
    return sorted(ips)


def _ensure_self_signed_cert(cert_dir: Path, lan_ips: List[str]) -> Optional[Tuple[str, str]]:
    """Generate or reuse a local self-signed TLS certificate for Quest 3S WebXR HTTPS."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "vr_cert.pem"
    key_path = cert_dir / "vr_key.pem"
    meta_path = cert_dir / "vr_san.txt"
    san_fingerprint = ",".join(sorted(set(lan_ips)))

    if cert_path.exists() and key_path.exists() and meta_path.exists():
        try:
            age_days = (time.time() - cert_path.stat().st_mtime) / 86400.0
            if meta_path.read_text(encoding="utf-8").strip() == san_fingerprint and age_days < 300:
                return str(cert_path), str(key_path)
        except OSError:
            pass

    # Primary: generate with Python cryptography library (no external binaries required)
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, "AutoAIM Turret VR"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "AutoAIM Local"),
        ])

        san_entries = [
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        ]
        hostname = socket.gethostname()
        if hostname and hostname != "localhost":
            try:
                san_entries.append(x509.DNSName(hostname))
                if "." not in hostname:
                    san_entries.append(x509.DNSName(f"{hostname}.local"))
            except ValueError:
                pass
        for ip_str in lan_ips:
            try:
                san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))
            except ValueError:
                pass

        now_utc = datetime.datetime.now(datetime.timezone.utc)
        builder = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        )
        if hasattr(builder, "not_valid_before_utc"):
            builder = builder.not_valid_before_utc(now_utc - datetime.timedelta(days=1))
            builder = builder.not_valid_after_utc(now_utc + datetime.timedelta(days=365))
        else:
            naive_now = now_utc.replace(tzinfo=None)
            builder = builder.not_valid_before(naive_now - datetime.timedelta(days=1))
            builder = builder.not_valid_after(naive_now + datetime.timedelta(days=365))

        cert = builder.sign(private_key=key, algorithm=hashes.SHA256())
        key_path.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        meta_path.write_text(san_fingerprint, encoding="utf-8")
        return str(cert_path), str(key_path)
    except Exception as exc:
        print(f"[AutoAIM][VR] Falha ao gerar cert via cryptography ({exc}); tentando openssl...")

    # Fallback: OpenSSL CLI
    try:
        san_items = ["DNS:localhost", "IP:127.0.0.1"] + [f"IP:{ip}" for ip in lan_ips]
        cmd = [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(key_path), "-out", str(cert_path),
            "-days", "365", "-subj", "/CN=AutoAIM Turret VR",
            "-addext", "subjectAltName=" + ",".join(san_items),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        meta_path.write_text(san_fingerprint, encoding="utf-8")
        return str(cert_path), str(key_path)
    except Exception as exc:
        print(f"[AutoAIM][VR] HTTPS desativado (não foi possível gerar certificado: {exc})")
        return None


@app.before_request
def redirect_lan_http_to_https():
    """Keep everything on ONE port (5000): redirect LAN browser page loads from HTTP -> HTTPS."""
    if (
        _vr_server_info["https_enabled"]
        and request.scheme == "http"
        and request.method == "GET"
        and request.path == "/"
    ):
        host_only = (request.host or "").split(":", 1)[0].lower()
        if host_only not in ("localhost", "127.0.0.1", "::1", ""):
            return redirect(f"https://{request.host}/", code=307)
    return None


@app.after_request
def add_cors_headers(response: Response) -> Response:
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/servo", methods=["GET", "OPTIONS"])
def servo_control():
    """Real-time actuator control route mirroring ESP32-CAM GET /servo on port 80.

    Accepted optional & combinable query parameters (<= 95 chars):
      x=0..180     -> Servo 1 angle (GPIO 14, X-axis, immediate PWM, 500 ms Auto-Detach)
      y=0..180     -> Servo 2 angle (GPIO 13, Y-axis, immediate PWM, 500 ms Auto-Detach)
      laser=0|1    -> Green Laser (GPIO 15)
      led=0|1      -> Flash LED (GPIO 4)
    """
    if request.method == "OPTIONS":
        return Response("", status=204)

    if engine is None:
        return Response("ENGINE NOT READY", status=503, mimetype="text/plain")

    def _parse_float(key: str) -> Optional[float]:
        raw = request.args.get(key)
        if raw is None or raw == "":
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    def _parse_bool_int(key: str) -> Optional[bool]:
        raw = request.args.get(key)
        if raw is None or raw == "":
            return None
        try:
            return int(raw) != 0
        except ValueError:
            return raw.lower() in ("true", "on")

    xu = _parse_float("xu")
    yu = _parse_float("yu")
    x = us_to_deg(int(round(xu))) if xu is not None else _parse_float("x")
    y = us_to_deg(int(round(yu))) if yu is not None else _parse_float("y")
    led = _parse_bool_int("led")
    laser = _parse_bool_int("laser")

    engine.apply_servo_command(
        x=x,
        y=y,
        led=led,
        laser=laser,
        disable_auto_aim=(x is not None or y is not None),
    )
    resp = Response("OK", status=200, mimetype="text/plain")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/cam", methods=["GET", "OPTIONS"])
def cam_control():
    """Camera & servo settings route forwarded to ESP32-CAM GET /cmd on port 80.

    Accepted optional & combinable query parameters:
      res=0..2      -> Resolution (0=QVGA, 1=CIF, 2=VGA default)
      qual=10..35   -> JPEG quality (lower = sharper, default 14)
      smooth=0|1    -> Servo smoothing (0=Direto, 1=Suave)
      idle=0..10000 -> Auto-detach in ms (0=Sempre firme, default 1500)
    """
    if request.method == "OPTIONS":
        return Response("", status=204)

    if engine is None:
        return Response("ENGINE NOT READY", status=503, mimetype="text/plain")

    def _parse_int(key: str) -> Optional[int]:
        raw = request.args.get(key)
        if raw is None or raw == "":
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    engine.apply_cam_command(
        res=_parse_int("res"),
        qual=_parse_int("qual"),
        smooth=_parse_int("smooth"),
        idle=_parse_int("idle"),
        force=True,
    )
    resp = Response("OK", status=200, mimetype="text/plain")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/video_feed")
def video_feed():
    def generate():
        last_id = -1
        registered_engine: Optional[AutoAimEngine] = None
        try:
            while True:
                cur_engine = engine
                if cur_engine is None:
                    time.sleep(0.1)
                    continue
                if registered_engine is not cur_engine:
                    if registered_engine is not None:
                        registered_engine.unregister_video_client()
                    cur_engine.register_video_client()
                    registered_engine = cur_engine
                if cur_engine.is_stopped():
                    break
                jpg, cur_id = cur_engine.wait_for_annotated_jpeg(last_id, timeout=1.0)
                if jpg is None or cur_id == last_id:
                    continue
                last_id = cur_id
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    + jpg
                    + b"\r\n"
                )
        finally:
            if registered_engine is not None:
                registered_engine.unregister_video_client()

    resp = Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


@app.route("/api/vr_info", methods=["GET"])
def api_vr_info():
    resp = jsonify(_vr_server_info)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/frame.jpg", methods=["GET"])
def api_frame_jpg():
    if engine is None:
        return Response(b"", status=503, mimetype="image/jpeg")
    after_raw = request.args.get("after")
    after_id = -1
    if after_raw is not None:
        try:
            after_id = int(after_raw)
        except ValueError:
            after_id = -1

    engine.register_video_client()
    try:
        if after_id >= 0:
            jpg, fid = engine.wait_for_annotated_jpeg(after_id, timeout=0.45)
        else:
            jpg, fid = engine.get_annotated_jpeg()
            if jpg is None:
                jpg, fid = engine.wait_for_annotated_jpeg(-1, timeout=0.45)
    finally:
        engine.unregister_video_client()

    if jpg is None or (after_id >= 0 and fid == after_id):
        return Response(b"", status=204)
    resp = Response(jpg, status=200, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["X-Frame-Id"] = str(fid)
    return resp


@app.route("/api/status", methods=["GET"])
def api_status():
    if engine is None:
        return jsonify({"error": "engine not initialized"}), 503
    resp = jsonify(engine.get_status())
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/config", methods=["POST", "OPTIONS"])
def api_config():
    if request.method == "OPTIONS":
        return Response("", status=204)
    if engine is None:
        return jsonify({"error": "engine not initialized"}), 503
    data = request.get_json(silent=True) or {}
    engine.update_config(data)
    return jsonify({"ok": True, "status": engine.get_status()})


@app.route("/api/action", methods=["POST", "OPTIONS"])
def api_action():
    if request.method == "OPTIONS":
        return Response("", status=204)
    if engine is None:
        return jsonify({"error": "engine not initialized"}), 503
    data = request.get_json(silent=True) or {}
    action = data.get("action")
    if action == "center":
        engine.center_turret()
    elif action in ("fire_on", "led_on"):
        engine.set_manual_led(True)
    elif action in ("fire_off", "led_off"):
        engine.set_manual_led(False)
    elif action == "laser_on":
        engine.set_manual_laser(True)
    elif action == "laser_off":
        engine.set_manual_laser(False)
    elif action == "set_angles":
        x = float(data.get("x", 90))
        y = float(data.get("y", 90))
        engine.set_manual_angles(x, y)
    elif action == "set_resolution":
        res_code = int(data.get("res", 1))
        engine.set_resolution(res_code)
    elif action == "set_cam":
        engine.apply_cam_command(
            res=int(data["res"]) if data.get("res") is not None else None,
            qual=int(data["qual"]) if data.get("qual") is not None else None,
            smooth=int(data["smooth"]) if data.get("smooth") is not None else None,
            idle=int(data["idle"]) if data.get("idle") is not None else None,
            force=True,
        )
    elif action == "reset_cam":
        engine.reset_cam_defaults()
    elif action in ("failsafe", "all_off"):
        engine.failsafe_off()
    elif action == "discord_test":
        ok, msg = engine.send_discord_test()
        return jsonify({"ok": ok, "message": msg, "status": engine.get_status()}), (200 if ok else 400)
    else:
        return jsonify({"ok": False, "error": f"Unknown action: {action}"}), 400
    return jsonify({"ok": True, "status": engine.get_status()})


def _cleanup() -> None:
    global engine, _web_server
    if _web_server is not None:
        try:
            _web_server.shutdown()
        except Exception:
            pass
        _web_server = None
    if engine is not None:
        engine.stop()
        engine = None


def _signal_handler(signum, frame) -> None:
    _cleanup()
    sys.exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoAIM Mini Turret CV Controller")
    parser.add_argument("--turret-url", default=DEFAULT_TURRET_URL, help="Base URL da torreta ESP32-CAM")
    parser.add_argument("--stream-url", default=DEFAULT_STREAM_URL, help="URL do stream MJPEG da torreta")
    parser.add_argument("--host", default="0.0.0.0", help="Host do servidor web Flask")
    parser.add_argument("--port", type=int, default=5000, help="Porta única HTTP + HTTPS (WebXR) do servidor")
    parser.add_argument("--no-ssl", action="store_true", help="Desativar HTTPS automático na porta principal")
    parser.add_argument("--no-auto-aim", action="store_true", help="Iniciar em modo manual")
    parser.add_argument("--show-window", action="store_true", help="Exibir janela nativa OpenCV (cv2.imshow)")
    args = parser.parse_args()

    global engine, _web_server
    engine = AutoAimEngine(
        stream_url=args.stream_url,
        turret_url=args.turret_url,
        auto_aim=not args.no_auto_aim,
    )
    atexit.register(_cleanup)
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _signal_handler)

    engine.start()
    lan_ips = _get_lan_ips()
    _vr_server_info["lan_ips"] = lan_ips
    _vr_server_info["port"] = args.port
    _vr_server_info["https_enabled"] = False
    _vr_server_info["https_urls"] = []

    ssl_ctx = None
    if not args.no_ssl:
        cert_dir = Path(__file__).resolve().parent / "certs"
        cert_pair = _ensure_self_signed_cert(cert_dir, lan_ips)
        if cert_pair is not None:
            try:
                ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ssl_ctx.load_cert_chain(certfile=cert_pair[0], keyfile=cert_pair[1])
                https_urls = [f"https://{ip}:{args.port}/" for ip in lan_ips]
                https_urls.append(f"https://localhost:{args.port}/")
                _vr_server_info["https_enabled"] = True
                _vr_server_info["https_urls"] = https_urls
            except Exception as exc:
                ssl_ctx = None
                print(f"[AutoAIM][VR] Não foi possível ativar HTTPS na porta {args.port}: {exc}")

    _web_server = DualProtocolWSGIServer(
        args.host,
        args.port,
        app,
        dual_ssl_ctx=ssl_ctx,
        handler=QuietStatusRequestHandler,
    )

    print(
        f"[AutoAIM] Stream: {args.stream_url} | Controle WS: {args.turret_url}/ws | "
        f"CMD/Fallback: {args.turret_url}/cmd"
    )
    print(f"[AutoAIM] Dashboard Web (porta única {args.port}): http://localhost:{args.port}/")
    if _vr_server_info["https_enabled"]:
        for u in _vr_server_info["https_urls"]:
            print(f"[AutoAIM] Acesso LAN & Modo VR Quest 3S (mesma porta {args.port}): {u}")

    if args.show_window:
        engine.set_window_enabled(True)
        flask_thread = threading.Thread(
            target=_web_server.serve_forever,
            daemon=True,
        )
        flask_thread.start()
        try:
            last_id = -1
            while True:
                frame, fid = engine.get_annotated_frame()
                if frame is not None and fid != last_id:
                    last_id = fid
                    cv2.imshow("AutoAIM Turret Controller", frame)
                if cv2.waitKey(15) & 0xFF == ord("q"):
                    break
        finally:
            cv2.destroyAllWindows()
            _cleanup()
    else:
        _web_server.serve_forever()


if __name__ == "__main__":
    main()
