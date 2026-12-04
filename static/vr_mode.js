/* ============================================================================
 * AutoAIM Turret — Modo VR Nativo (Meta Quest 3S / WebXR Stereo Cockpit)
 *
 * - 100% compatível com Meta Quest 3S Browser (WebXR immersive-vr & immersive-ar Passthrough)
 * - Head tracking preciso em 180° horizontal (Pan) × 180° vertical (Tilt) com:
 *     * Extração por vetor frontal de quatérnio (sem gimbal lock)
 *     * Desembrulho contínuo de yaw (sem inversão brusca além de ±90°)
 *     * Proteção de zênite (olhar ±90° cima/baixo sem giro espúrio de yaw)
 *     * Filtro EMA independente da taxa de atualização (72 / 90 / 120 Hz) + zona morta
 * - Pipeline de vídeo MJPEG off-thread (fetch ReadableStream -> createImageBitmap -> WebGL2)
 *   para nunca congelar quando o navegador do Quest pausa a pintura do DOM em WebXR
 * - Controles nativos Meta Quest Touch Plus (gatilhos, grip, A/B/X/Y, analógicos, hápticos)
 *   + Hand Tracking (pinça) + Modo Preview 180°×180° para PC/Mobile sem headset
 * ============================================================================ */

(function () {
  'use strict';

  const GAIN_PRESETS = [1.0, 1.25, 1.5, 2.0];

  const vrState = {
    // Capabilities & server HTTPS info
    xrSupportedVr: false,
    xrSupportedAr: false,
    vrInfo: null,

    // Active session flags
    active: false,
    previewActive: false,
    sessionMode: localStorage.getItem('autoaim_vr_session_mode') || 'immersive-vr',
    paused: false,
    clutchHeld: false,

    // Precision 180x180 head-tracking parameters
    gainX: parseFloat(localStorage.getItem('autoaim_vr_gain_x') || '1.0') || 1.0,
    gainY: parseFloat(localStorage.getItem('autoaim_vr_gain_y') || '1.0') || 1.0,
    smoothing: parseFloat(localStorage.getItem('autoaim_vr_smooth') || '0.25'),
    deadbandDeg: parseFloat(localStorage.getItem('autoaim_vr_deadband') || '0.25'),
    recenterPitch: localStorage.getItem('autoaim_vr_recenter_pitch') !== '0',
    visorDist: parseFloat(localStorage.getItem('autoaim_vr_dist') || '1.85') || 1.85,
    visorFovDeg: parseFloat(localStorage.getItem('autoaim_vr_fov') || '60') || 60,
    showCage: localStorage.getItem('autoaim_vr_cage') !== '0',

    // Calibration & live tracking state
    calibrated: false,
    refYawDeg: 0,
    refPitchDeg: 0,
    lastRawYawDeg: 0,
    unwrappedYawDeg: 0,
    rawPitchDeg: 0,
    smoothYawDeg: 0,
    smoothPitchDeg: 0,
    targetX: 90.0,
    targetY: 90.0,
    lastSentX: 90.0,
    lastSentY: 90.0,
    atLimitX: false,
    atLimitY: false,
    prevAtLimit: false,
    lastFrameTime: 0,

    // Quest 3S controller / hand states
    rightTriggerHeld: false,
    leftTriggerHeld: false,
    prevButtons: { a: false, b: false, x: false, y: false, stickL: false, stickR: false },
    bothGripSince: 0,
    lastStickGainTs: 0,
    showHintsUntil: 0,
    vrToastMsg: '',
    vrToastUntil: 0,

    // WebXR & WebGL handles
    session: null,
    refSpace: null,
    glCanvas: null,
    gl: null,
    videoTex: null,
    hudTex: null,
    hudCanvas: null,
    hudCtx: null,
    lastHudDrawTs: 0,
    videoAspect: 4 / 3,
    videoFramesRx: 0,
    videoFps: 0,
    videoFpsWinStart: 0,
    videoFpsWinCount: 0,

    // Off-thread MJPEG bitmap pump
    streamAbort: null,
    pendingBitmap: null,
    decodingBitmap: false,
    latestRawJpeg: null,

    // GL programs & geometry
    texProg: null,
    lineProg: null,
    visorGeom: null,
    hudGeom: null,
    cageGeom: null,
    visorGeomKey: '',

    // Desktop / Mobile preview state
    previewYaw: 0,
    previewPitch: 0,
    previewDragging: false,
    previewLastX: 0,
    previewLastY: 0,
    gyroEnabled: false,
    gyroRefAlpha: null,
    gyroRefBeta: null,
  };

  if (Number.isNaN(vrState.smoothing)) vrState.smoothing = 0.25;
  if (Number.isNaN(vrState.deadbandDeg)) vrState.deadbandDeg = 0.25;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function wrapDeg180(deg) {
    let d = deg;
    while (d > 180) d -= 360;
    while (d < -180) d += 360;
    return d;
  }

  function vrNotify(msg, ms = 2200) {
    vrState.vrToastMsg = msg;
    vrState.vrToastUntil = performance.now() + ms;
    vrState.lastHudDrawTs = 0;
  }

  /* ================= MATRIX MATH (COLUMN-MAJOR 4x4) ================= */
  function mulMat4(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      const i = col * 4;
      const b0 = b[i], b1 = b[i + 1], b2 = b[i + 2], b3 = b[i + 3];
      out[i]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
      out[i + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
      out[i + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[i + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  function rotYMat4(rad) {
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    const m = new Float32Array(16);
    m[0] = c;   m[8] = s;
    m[5] = 1;
    m[2] = -s;  m[10] = c;
    m[15] = 1;
    return m;
  }

  /* ================= WEBGL SHADERS & GEOMETRY ================= */
  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error('Shader compile error: ' + log);
    }
    return sh;
  }

  function createProgram(gl, vsSrc, fsSrc) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error('Program link error: ' + log);
    }
    return prog;
  }

  /**
   * Builds a curved cylindrical visor mesh in Head Space at radius `dist` facing +Z.
   * UV: u=0 left -> u=1 right, v=0 top -> v=1 bottom (matches UNPACK_FLIP_Y_WEBGL=false).
   */
  function buildCurvedVisorGeom(gl, dist, hfovDeg, aspect, segments = 28) {
    const hfov = (hfovDeg * Math.PI) / 180;
    const arcWidth = dist * hfov;
    const halfH = (arcWidth / Math.max(0.5, aspect)) * 0.5;

    const verts = [];
    const indices = [];
    for (let i = 0; i <= segments; i++) {
      const u = i / segments;
      const theta = (u - 0.5) * hfov;
      const x = dist * Math.sin(theta);
      const z = -dist * Math.cos(theta);
      // Top vertex (v = 0)
      verts.push(x, halfH, z, u, 0);
      // Bottom vertex (v = 1)
      verts.push(x, -halfH, z, u, 1);
    }
    for (let i = 0; i < segments; i++) {
      const a = i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      indices.push(a, b, c, c, b, d);
    }

    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);

    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);

    return { vbo, ibo, count: indices.length };
  }

  /**
   * Builds a world-locked 180° horizontal × 180° vertical spherical reference cage
   * (radius 4.2m) with cyan grid, bright center cross, and amber ±90° boundary arc.
   * Vertex format: [x, y, z, r, g, b, a]
   */
  function build180CageGeom(gl, radius = 4.2) {
    const verts = [];
    const pushPt = (yawDeg, pitchDeg, col) => {
      const yr = (yawDeg * Math.PI) / 180;
      const pr = (pitchDeg * Math.PI) / 180;
      const cp = Math.cos(pr);
      const x = radius * cp * Math.sin(yr);
      const y = radius * Math.sin(pr);
      const z = -radius * cp * Math.cos(yr);
      verts.push(x, y, z, col[0], col[1], col[2], col[3]);
    };

    const colGrid = [0.22, 0.74, 0.97, 0.22];
    const colAxis = [0.22, 0.85, 0.98, 0.48];
    const colLim  = [0.96, 0.62, 0.08, 0.58];

    // Meridians: -90° to +90° every 30°
    for (let yaw = -90; yaw <= 90; yaw += 30) {
      const col = Math.abs(yaw) === 90 ? colLim : yaw === 0 ? colAxis : colGrid;
      for (let p = -90; p < 90; p += 6) {
        pushPt(yaw, p, col);
        pushPt(yaw, p + 6, col);
      }
    }

    // Parallels: -75° to +75° every 15° (from yaw -90° to +90°)
    for (let pitch = -75; pitch <= 75; pitch += 15) {
      const col = pitch === 0 ? colAxis : colGrid;
      for (let y = -90; y < 90; y += 6) {
        pushPt(y, pitch, col);
        pushPt(y + 6, pitch, col);
      }
    }

    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
    return { vbo, count: verts.length / 7 };
  }

  function initWebGLForXR() {
    if (!vrState.glCanvas) {
      vrState.glCanvas = document.createElement('canvas');
    }
    const glOpts = {
      xrCompatible: true,
      alpha: true,
      antialias: true,
      depth: true,
      powerPreference: 'high-performance',
    };
    const gl = vrState.glCanvas.getContext('webgl2', glOpts) || vrState.glCanvas.getContext('webgl', glOpts);
    if (!gl) {
      throw new Error('WebGL não disponível neste navegador.');
    }
    vrState.gl = gl;

    // Textured quad shader (video + HUD)
    const texVS = `
      attribute vec3 aPos;
      attribute vec2 aUv;
      uniform mat4 uMvp;
      varying vec2 vUv;
      void main() {
        vUv = aUv;
        gl_Position = uMvp * vec4(aPos, 1.0);
      }
    `;
    const texFS = `
      precision mediump float;
      uniform sampler2D uTex;
      uniform float uAlpha;
      varying vec2 vUv;
      void main() {
        vec4 c = texture2D(uTex, vUv);
        gl_FragColor = vec4(c.rgb, c.a * uAlpha);
      }
    `;
    const tProg = createProgram(gl, texVS, texFS);
    vrState.texProg = {
      prog: tProg,
      aPos: gl.getAttribLocation(tProg, 'aPos'),
      aUv: gl.getAttribLocation(tProg, 'aUv'),
      uMvp: gl.getUniformLocation(tProg, 'uMvp'),
      uTex: gl.getUniformLocation(tProg, 'uTex'),
      uAlpha: gl.getUniformLocation(tProg, 'uAlpha'),
    };

    // Colored line shader (180x180 reference cage)
    const lineVS = `
      attribute vec3 aPos;
      attribute vec4 aCol;
      uniform mat4 uMvp;
      varying vec4 vCol;
      void main() {
        vCol = aCol;
        gl_Position = uMvp * vec4(aPos, 1.0);
      }
    `;
    const lineFS = `
      precision mediump float;
      varying vec4 vCol;
      void main() {
        gl_FragColor = vCol;
      }
    `;
    const lProg = createProgram(gl, lineVS, lineFS);
    vrState.lineProg = {
      prog: lProg,
      aPos: gl.getAttribLocation(lProg, 'aPos'),
      aCol: gl.getAttribLocation(lProg, 'aCol'),
      uMvp: gl.getUniformLocation(lProg, 'uMvp'),
    };

    // Video texture
    const vTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, vTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
      new Uint8Array([10, 14, 22, 255])
    );
    vrState.videoTex = vTex;

    // HUD Canvas + Texture
    if (!vrState.hudCanvas) {
      vrState.hudCanvas = document.createElement('canvas');
      vrState.hudCanvas.width = 1024;
      vrState.hudCanvas.height = 640;
      vrState.hudCtx = vrState.hudCanvas.getContext('2d');
    }
    const hTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, hTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    vrState.hudTex = hTex;

    vrState.cageGeom = build180CageGeom(gl, 4.2);
    vrState.visorGeomKey = '';
    ensureVisorGeometry();
  }

  function ensureVisorGeometry() {
    const gl = vrState.gl;
    if (!gl) return;
    const key = `${vrState.visorDist.toFixed(2)}_${vrState.visorFovDeg.toFixed(1)}_${vrState.videoAspect.toFixed(3)}`;
    if (key === vrState.visorGeomKey && vrState.visorGeom && vrState.hudGeom) return;
    vrState.visorGeomKey = key;

    if (vrState.visorGeom) {
      gl.deleteBuffer(vrState.visorGeom.vbo);
      gl.deleteBuffer(vrState.visorGeom.ibo);
    }
    if (vrState.hudGeom) {
      gl.deleteBuffer(vrState.hudGeom.vbo);
      gl.deleteBuffer(vrState.hudGeom.ibo);
    }

    vrState.visorGeom = buildCurvedVisorGeom(gl, vrState.visorDist, vrState.visorFovDeg, vrState.videoAspect, 28);
    // HUD floats 5 cm closer than video for crisp stereo depth separation
    vrState.hudGeom = buildCurvedVisorGeom(gl, Math.max(0.8, vrState.visorDist - 0.05), vrState.visorFovDeg * 1.06, 1024 / 640, 28);
  }

  /* ================= OFF-THREAD MJPEG STREAM READER FOR WEBXR ================= */
  function findSeq(buf, seq, start = 0) {
    const limit = buf.length - seq.length;
    outer: for (let i = start; i <= limit; i++) {
      for (let j = 0; j < seq.length; j++) {
        if (buf[i + j] !== seq[j]) continue outer;
      }
      return i;
    }
    return -1;
  }

  function triggerBitmapDecode() {
    if (vrState.decodingBitmap || !vrState.latestRawJpeg || !vrState.active) return;
    const jpgBytes = vrState.latestRawJpeg;
    vrState.latestRawJpeg = null;
    vrState.decodingBitmap = true;

    const blob = new Blob([jpgBytes], { type: 'image/jpeg' });
    createImageBitmap(blob)
      .then((bmp) => {
        if (!vrState.active) {
          bmp.close();
          return;
        }
        if (vrState.pendingBitmap) {
          try { vrState.pendingBitmap.close(); } catch (_e) {}
        }
        vrState.pendingBitmap = bmp;
        vrState.videoFramesRx++;
        vrState.videoFpsWinCount++;
        const now = performance.now();
        if (!vrState.videoFpsWinStart) vrState.videoFpsWinStart = now;
        const dt = now - vrState.videoFpsWinStart;
        if (dt >= 1000) {
          vrState.videoFps = (vrState.videoFpsWinCount * 1000) / dt;
          vrState.videoFpsWinCount = 0;
          vrState.videoFpsWinStart = now;
        }
      })
      .catch(() => {})
      .finally(() => {
        vrState.decodingBitmap = false;
        if (vrState.latestRawJpeg && vrState.active) {
          triggerBitmapDecode();
        }
      });
  }

  async function startVrVideoPump() {
    stopVrVideoPump();
    if (typeof createImageBitmap !== 'function' || typeof ReadableStream === 'undefined') {
      return; // Fallback to #videoFeed <img>
    }
    const ctrl = new AbortController();
    vrState.streamAbort = ctrl;
    vrState.videoFpsWinStart = performance.now();
    vrState.videoFpsWinCount = 0;

    const CRLF2 = new Uint8Array([13, 10, 13, 10]);
    const decoder = new TextDecoder('ascii');

    while (vrState.active && !ctrl.signal.aborted) {
      try {
        const resp = await fetch(`/video_feed?vr=${Date.now()}`, {
          cache: 'no-store',
          signal: ctrl.signal,
        });
        if (!resp.ok || !resp.body) {
          await new Promise((r) => setTimeout(r, 800));
          continue;
        }

        const reader = resp.body.getReader();
        let buf = new Uint8Array(0);

        while (vrState.active && !ctrl.signal.aborted) {
          const { value, done } = await reader.read();
          if (done) break;
          if (!value || value.length === 0) continue;

          // Append chunk
          const merged = new Uint8Array(buf.length + value.length);
          merged.set(buf, 0);
          merged.set(value, buf.length);
          buf = merged;

          // Safety cap (512 KB) to prevent runaway memory if headers desync
          if (buf.length > 524288) {
            buf = buf.slice(buf.length - 65536);
          }

          // Parse complete multipart JPEG parts
          while (true) {
            const hdrEnd = findSeq(buf, CRLF2, 0);
            if (hdrEnd === -1) break;
            const hdrText = decoder.decode(buf.subarray(0, hdrEnd));
            const m = /Content-Length:\s*(\d+)/i.exec(hdrText);
            if (!m) {
              buf = buf.slice(hdrEnd + 4);
              continue;
            }
            const bodyLen = parseInt(m[1], 10);
            const bodyStart = hdrEnd + 4;
            if (buf.length < bodyStart + bodyLen) {
              break; // Wait for more bytes
            }
            const jpg = buf.slice(bodyStart, bodyStart + bodyLen);
            buf = buf.slice(bodyStart + bodyLen);
            if (jpg.length >= 4 && jpg[0] === 0xff && jpg[1] === 0xd8) {
              vrState.latestRawJpeg = jpg;
              triggerBitmapDecode();
            }
          }
        }
      } catch (_err) {
        if (ctrl.signal.aborted || !vrState.active) break;
        await new Promise((r) => setTimeout(r, 700));
      }
    }
  }

  function stopVrVideoPump() {
    if (vrState.streamAbort) {
      try { vrState.streamAbort.abort(); } catch (_e) {}
      vrState.streamAbort = null;
    }
    vrState.latestRawJpeg = null;
    if (vrState.pendingBitmap) {
      try { vrState.pendingBitmap.close(); } catch (_e) {}
      vrState.pendingBitmap = null;
    }
  }

  /* ================= 2D TACTICAL HUD RENDERER (INSIDE QUEST 3S) ================= */
  function drawVrHud(now) {
    const ctx = vrState.hudCtx;
    const w = vrState.hudCanvas.width;
    const h = vrState.hudCanvas.height;
    ctx.clearRect(0, 0, w, h);

    const laserOn = typeof getEffectiveManualLaser === 'function' ? getEffectiveManualLaser() : false;
    const ledOn = typeof getEffectiveManualLed === 'function' ? getEffectiveManualLed() : false;
    const isPaused = vrState.paused || vrState.clutchHeld;
    const atLim = vrState.atLimitX || vrState.atLimitY;

    const accent = laserOn ? '#22c55e' : ledOn ? '#f59e0b' : atLim ? '#ef4444' : isPaused ? '#c084fc' : '#38bdf8';

    // 1. Visor corner brackets
    ctx.strokeStyle = accent;
    ctx.lineWidth = 3;
    const pad = 28;
    const bLen = 42;
    ctx.beginPath();
    // TL
    ctx.moveTo(pad, pad + bLen); ctx.lineTo(pad, pad); ctx.lineTo(pad + bLen, pad);
    // TR
    ctx.moveTo(w - pad - bLen, pad); ctx.lineTo(w - pad, pad); ctx.lineTo(w - pad, pad + bLen);
    // BL
    ctx.moveTo(pad, h - pad - bLen); ctx.lineTo(pad, h - pad); ctx.lineTo(pad + bLen, h - pad);
    // BR
    ctx.moveTo(w - pad - bLen, h - pad); ctx.lineTo(w - pad, h - pad); ctx.lineTo(w - pad, h - pad - bLen);
    ctx.stroke();

    // 2. Top Telemetry Pill Bar
    ctx.fillStyle = 'rgba(7, 11, 18, 0.72)';
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.18)';
    ctx.lineWidth = 1.5;
    roundRect(ctx, 110, 18, w - 220, 44, 12);
    ctx.fill();
    ctx.stroke();

    ctx.font = '700 18px ui-monospace, Menlo, Consolas, monospace';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';

    const modeTag = isPaused ? 'PAUSADO' : 'VR 180°×180°';
    ctx.fillStyle = isPaused ? '#c084fc' : '#38bdf8';
    ctx.fillText(modeTag, 132, 40);

    ctx.fillStyle = '#f1f5f9';
    const panStr = `PAN ${vrState.targetX.toFixed(1).padStart(5, ' ')}°`;
    const tiltStr = `TILT ${vrState.targetY.toFixed(1).padStart(5, ' ')}°`;
    const gainStr = `${vrState.gainX.toFixed(2).replace(/\.00$/, '.0')}x`;
    const rttStr = sf && sf.lastRttMs != null ? `${Math.round(sf.lastRttMs)}ms` : '--ms';
    const fpsStr = vrState.videoFps > 0 ? `${vrState.videoFps.toFixed(0)}FPS` : '';
    ctx.fillText(`${panStr}  ·  ${tiltStr}  ·  ${gainStr}  ·  ${rttStr} ${fpsStr}`, 290, 40);

    // Laser / Flash chips on top-right
    ctx.textAlign = 'right';
    ctx.fillStyle = laserOn ? '#4ade80' : '#64748b';
    ctx.fillText(laserOn ? '● LASER ON' : '○ LASER', w - 215, 40);
    ctx.fillStyle = ledOn ? '#fbbf24' : '#64748b';
    ctx.fillText(ledOn ? '● FLASH' : '○ FLASH', w - 125, 40);

    // 3. Horizontal 180° Pan Compass Bar (top, below telemetry)
    const barW = 460;
    const barX = (w - barW) * 0.5;
    const barY = 76;
    ctx.fillStyle = 'rgba(7, 11, 18, 0.58)';
    roundRect(ctx, barX, barY, barW, 20, 6);
    ctx.fill();

    // Ticks every 30°
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let deg = 0; deg <= 180; deg += 30) {
      const tx = barX + (deg / 180) * barW;
      ctx.moveTo(tx, barY + (deg === 90 ? 2 : 6));
      ctx.lineTo(tx, barY + 18);
    }
    ctx.stroke();

    // Pan indicator (maps visual left -> right so user intuition matches gaze!)
    const visualPanNorm = clamp(0.5 + (vrState.smoothYawDeg * vrState.gainX) / 180, 0, 1);
    const panMarkerX = barX + visualPanNorm * barW;
    ctx.fillStyle = vrState.atLimitX ? '#ef4444' : '#38bdf8';
    ctx.beginPath();
    ctx.moveTo(panMarkerX, barY + 2);
    ctx.lineTo(panMarkerX - 7, barY + 17);
    ctx.lineTo(panMarkerX + 7, barY + 17);
    ctx.closePath();
    ctx.fill();

    ctx.font = '600 12px ui-monospace, monospace';
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'right';
    ctx.fillText('-90° ESQ', barX - 10, barY + 11);
    ctx.textAlign = 'left';
    ctx.fillText('+90° DIR', barX + barW + 10, barY + 11);

    // 4. Vertical 180° Tilt Ladder (right side)
    const ladX = w - 66;
    const ladH = 300;
    const ladY = (h - ladH) * 0.5;
    ctx.fillStyle = 'rgba(7, 11, 18, 0.58)';
    roundRect(ctx, ladX, ladY, 20, ladH, 6);
    ctx.fill();

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let deg = 0; deg <= 180; deg += 30) {
      const ty = ladY + (deg / 180) * ladH;
      ctx.moveTo(ladX + (deg === 90 ? 2 : 6), ty);
      ctx.lineTo(ladX + 18, ty);
    }
    ctx.stroke();

    // Up (+90°) -> top of ladder, Down (-90°) -> bottom of ladder
    const visualTiltNorm = clamp(0.5 - (vrState.smoothPitchDeg * vrState.gainY) / 180, 0, 1);
    const tiltMarkerY = ladY + visualTiltNorm * ladH;
    ctx.fillStyle = vrState.atLimitY ? '#ef4444' : '#38bdf8';
    ctx.beginPath();
    ctx.moveTo(ladX + 2, tiltMarkerY);
    ctx.lineTo(ladX + 17, tiltMarkerY - 7);
    ctx.lineTo(ladX + 17, tiltMarkerY + 7);
    ctx.closePath();
    ctx.fill();

    ctx.textAlign = 'center';
    ctx.fillStyle = '#94a3b8';
    ctx.fillText('+90°', ladX + 10, ladY - 10);
    ctx.fillText('-90°', ladX + 10, ladY + ladH + 14);

    // 5. Center Tactical Reticle
    const cx = w * 0.5;
    const cy = h * 0.5;
    ctx.strokeStyle = accent;
    ctx.lineWidth = laserOn ? 3 : 2;
    ctx.beginPath();
    ctx.arc(cx, cy, laserOn ? 24 : 30, 0, Math.PI * 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(cx - 48, cy); ctx.lineTo(cx - 14, cy);
    ctx.moveTo(cx + 14, cy); ctx.lineTo(cx + 48, cy);
    ctx.moveTo(cx, cy - 48); ctx.lineTo(cx, cy - 14);
    ctx.moveTo(cx, cy + 14); ctx.lineTo(cx, cy + 48);
    ctx.stroke();

    ctx.fillStyle = laserOn ? '#4ade80' : accent;
    ctx.beginPath();
    ctx.arc(cx, cy, laserOn ? 4.5 : 3, 0, Math.PI * 2);
    ctx.fill();

    // Limit / Pause alert above reticle
    if (isPaused) {
      ctx.fillStyle = 'rgba(88, 28, 135, 0.85)';
      roundRect(ctx, cx - 155, cy - 92, 310, 32, 8);
      ctx.fill();
      ctx.fillStyle = '#f3e8ff';
      ctx.font = '700 15px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(vrState.clutchHeld ? 'TRAVA DE MIRA (GRIP)' : 'TRACKING PAUSADO (B para retomar)', cx, cy - 76);
    } else if (atLim) {
      ctx.fillStyle = 'rgba(153, 27, 27, 0.85)';
      roundRect(ctx, cx - 140, cy - 92, 280, 32, 8);
      ctx.fill();
      ctx.fillStyle = '#fee2e2';
      ctx.font = '700 15px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('LIMITE MECÂNICO 180° ATINGIDO', cx, cy - 76);
    }

    // 6. VR Toast notification
    if (vrState.vrToastMsg && now < vrState.vrToastUntil) {
      ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.8;
      roundRect(ctx, cx - 230, h - 122, 460, 40, 10);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#e0f2fe';
      ctx.font = '700 17px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(vrState.vrToastMsg, cx, h - 102);
    }

    // 7. Bottom Controller Legend (shown initially & while holding grip)
    if (now < vrState.showHintsUntil || vrState.clutchHeld) {
      ctx.fillStyle = 'rgba(7, 11, 18, 0.76)';
      roundRect(ctx, 76, h - 68, w - 152, 36, 10);
      ctx.fill();
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '600 14px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(
        'Gatilho Dir: Laser  ·  Gatilho Esq: Flash  ·  A / Stick: Centro 90°  ·  B: Pausar  ·  Stick Dir: Ganho  ·  2 Grips: Sair',
        cx,
        h - 50
      );
    }
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  /* ================= QUEST 3S HAPTICS & CONTROLLER POLLING ================= */
  function pulseController(src, intensity = 0.5, durationMs = 30) {
    try {
      const gp = src && src.gamepad;
      if (!gp) return;
      if (gp.hapticActuators && gp.hapticActuators.length > 0) {
        gp.hapticActuators[0].pulse(intensity, durationMs);
      } else if (gp.vibrationActuator && typeof gp.vibrationActuator.playEffect === 'function') {
        gp.vibrationActuator.playEffect('dual-rumble', {
          duration: durationMs,
          strongMagnitude: intensity,
          weakMagnitude: intensity * 0.6,
        });
      }
    } catch (_e) {}
  }

  function pulseAllControllers(session, intensity = 0.45, durationMs = 35) {
    if (!session || !session.inputSources) return;
    for (const src of session.inputSources) {
      pulseController(src, intensity, durationMs);
    }
  }

  function pollQuestControllers(session, now, dt) {
    let rTrig = false;
    let lTrig = false;
    let rGrip = false;
    let lGrip = false;
    let rightSrc = null;
    let leftSrc = null;

    for (const src of session.inputSources) {
      const gp = src.gamepad;
      if (!gp || !gp.buttons) continue;

      const hand = src.handedness; // 'right' | 'left' | 'none'
      const triggerVal = gp.buttons[0] ? (gp.buttons[0].value || (gp.buttons[0].pressed ? 1 : 0)) : 0;
      const gripVal = gp.buttons[1] ? (gp.buttons[1].value || (gp.buttons[1].pressed ? 1 : 0)) : 0;
      const stickBtn = Boolean(gp.buttons[3] && gp.buttons[3].pressed);
      const btnPrimary = Boolean(gp.buttons[4] && gp.buttons[4].pressed);   // A (right) / X (left)
      const btnSecondary = Boolean(gp.buttons[5] && gp.buttons[5].pressed); // B (right) / Y (left)
      const axisX = gp.axes && gp.axes.length >= 4 ? gp.axes[2] : (gp.axes && gp.axes[0]) || 0;
      const axisY = gp.axes && gp.axes.length >= 4 ? gp.axes[3] : (gp.axes && gp.axes[1]) || 0;

      if (hand === 'left') {
        leftSrc = src;
        if (triggerVal > 0.35) lTrig = true;
        if (gripVal > 0.55) lGrip = true;

        // X -> Toggle Laser Latch
        if (btnPrimary && !vrState.prevButtons.x) {
          if (typeof toggleManualLaser === 'function') toggleManualLaser();
          pulseController(src, 0.55, 40);
          vrNotify(state.latchLaser ? 'TRAVA LASER: LIGADA' : 'TRAVA LASER: DESLIGADA', 1600);
        }
        vrState.prevButtons.x = btnPrimary;

        // Y -> Toggle Flash Latch
        if (btnSecondary && !vrState.prevButtons.y) {
          if (typeof toggleManualLed === 'function') toggleManualLed();
          pulseController(src, 0.45, 35);
          vrNotify(state.latchLed ? 'FLASH CONTÍNUO: LIGADO' : 'FLASH CONTÍNUO: DESLIGADO', 1600);
        }
        vrState.prevButtons.y = btnSecondary;

        // Left Stick Press -> Recenter
        if (stickBtn && !vrState.prevButtons.stickL) {
          recenterVrView(true);
          pulseController(src, 0.7, 50);
        }
        vrState.prevButtons.stickL = stickBtn;

        // Left Stick Y -> Adjust visor distance (zoom comfort)
        if (Math.abs(axisY) > 0.25) {
          vrState.visorDist = clamp(vrState.visorDist + axisY * dt * 0.9, 1.15, 2.90);
          localStorage.setItem('autoaim_vr_dist', vrState.visorDist.toFixed(2));
          ensureVisorGeometry();
        }
      } else {
        // Right controller (or single/unknown handedness)
        rightSrc = src;
        if (triggerVal > 0.35) rTrig = true;
        if (gripVal > 0.55) rGrip = true;

        // A -> Recenter (current gaze = 90°, 90°)
        if (btnPrimary && !vrState.prevButtons.a) {
          recenterVrView(true);
          pulseController(src, 0.7, 50);
        }
        vrState.prevButtons.a = btnPrimary;

        // B -> Toggle Tracking Pause
        if (btnSecondary && !vrState.prevButtons.b) {
          vrState.paused = !vrState.paused;
          pulseController(src, 0.5, 40);
          vrNotify(vrState.paused ? 'HEAD TRACKING PAUSADO' : 'HEAD TRACKING RETOMADO', 1800);
        }
        vrState.prevButtons.b = btnSecondary;

        // Right Stick Press -> Recenter
        if (stickBtn && !vrState.prevButtons.stickR) {
          recenterVrView(true);
          pulseController(src, 0.7, 50);
        }
        vrState.prevButtons.stickR = stickBtn;

        // Right Stick X -> Cycle Gain presets (1.0x / 1.25x / 1.5x / 2.0x)
        if (Math.abs(axisX) > 0.72 && now - vrState.lastStickGainTs > 420) {
          vrState.lastStickGainTs = now;
          const idx = GAIN_PRESETS.findIndex((g) => Math.abs(g - vrState.gainX) < 0.05);
          const curIdx = idx === -1 ? 0 : idx;
          const nextIdx = clamp(curIdx + (axisX > 0 ? 1 : -1), 0, GAIN_PRESETS.length - 1);
          if (nextIdx !== curIdx) {
            setVrGain(GAIN_PRESETS[nextIdx]);
            pulseController(src, 0.5, 35);
            vrNotify(`GANHO: ${GAIN_PRESETS[nextIdx]}x (${GAIN_PRESETS[nextIdx] === 1.0 ? '180° EXATO 1:1' : 'AMPLIADO'})`, 1800);
          }
        }
      }
    }

    // Apply trigger hold state with 0 ms immediate priority
    let actChanged = false;
    if (rTrig !== vrState.rightTriggerHeld) {
      vrState.rightTriggerHeld = rTrig;
      state.vrLaserHeld = rTrig;
      actChanged = true;
      if (rTrig && rightSrc) pulseController(rightSrc, 0.65, 35);
    }
    if (lTrig !== vrState.leftTriggerHeld) {
      vrState.leftTriggerHeld = lTrig;
      state.vrLedHeld = lTrig;
      actChanged = true;
      if (lTrig && leftSrc) pulseController(leftSrc, 0.45, 30);
    }
    if (actChanged && typeof pushUnifiedManualState === 'function') {
      pushUnifiedManualState({ includeAngles: !state.autoAim });
    }

    // Right grip = Clutch (pause tracking while held); Both grips held 0.8s = Exit VR
    vrState.clutchHeld = rGrip && !lGrip;
    if (rGrip && lGrip) {
      if (!vrState.bothGripSince) {
        vrState.bothGripSince = now;
        vrNotify('SEGURE OS DOIS GRIPS PARA SAIR DO VR...', 900);
      } else if (now - vrState.bothGripSince >= 800) {
        vrState.bothGripSince = 0;
        exitVrMode();
      }
    } else {
      vrState.bothGripSince = 0;
    }
  }

  /* ================= 180° × 180° PRECISION HEAD TRACKING ================= */
  function extractYawPitchFromQuat(q) {
    const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
    // Rotate forward vector (0, 0, -1) by unit quaternion q
    const fx = -2 * (qx * qz + qw * qy);
    const fy = -2 * (qy * qz - qw * qx);
    const fz = 2 * (qx * qx + qy * qy) - 1;

    const horizLen = Math.hypot(fx, fz);
    const pitchDeg = Math.asin(clamp(fy, -1, 1)) * (180 / Math.PI);
    const yawDeg = horizLen > 0.01 ? Math.atan2(fx, -fz) * (180 / Math.PI) : vrState.lastRawYawDeg;
    return { yawDeg, pitchDeg, horizLen };
  }

  function recenterVrView(sendCenterNow = true) {
    vrState.calibrated = false;
    vrState.unwrappedYawDeg = 0;
    vrState.smoothYawDeg = 0;
    vrState.smoothPitchDeg = 0;
    vrState.targetX = 90.0;
    vrState.targetY = 90.0;
    vrState.lastSentX = 90.0;
    vrState.lastSentY = 90.0;
    vrState.atLimitX = false;
    vrState.atLimitY = false;

    if (sendCenterNow && typeof state !== 'undefined') {
      state.manualX = 90.0;
      state.manualY = 90.0;
      if (typeof pushUnifiedManualState === 'function') {
        pushUnifiedManualState({ includeAngles: true });
      }
    }
    vrNotify('CENTRO RECALIBRADO (90° / 90°)', 1800);
  }

  function processHeadPose(pose, dt, session) {
    const { yawDeg, pitchDeg, horizLen } = extractYawPitchFromQuat(pose.transform.orientation);
    vrState.rawPitchDeg = pitchDeg;

    if (!vrState.calibrated) {
      vrState.refYawDeg = yawDeg;
      vrState.refPitchDeg = vrState.recenterPitch ? clamp(pitchDeg, -45, 45) : 0;
      vrState.lastRawYawDeg = yawDeg;
      vrState.unwrappedYawDeg = 0;
      vrState.smoothYawDeg = 0;
      vrState.smoothPitchDeg = 0;
      vrState.calibrated = true;
      return;
    }

    // Continuous unwrapped yaw with smooth zenith lock when looking near ±90° vertical
    const dYaw = wrapDeg180(yawDeg - vrState.lastRawYawDeg);
    vrState.lastRawYawDeg = yawDeg;
    const zenWeight = clamp((horizLen - 0.05) / 0.15, 0, 1);
    vrState.unwrappedYawDeg = clamp(vrState.unwrappedYawDeg + dYaw * zenWeight, -155, 155);

    const relPitchDeg = clamp(pitchDeg - vrState.refPitchDeg, -90, 90);

    if (vrState.paused || vrState.clutchHeld) {
      return;
    }

    // Frame-rate independent EMA smoothing (tau: 0ms at smoothing=0 .. 60ms at smoothing=0.8)
    const tau = vrState.smoothing <= 0.01 ? 0 : vrState.smoothing * 0.075;
    const alpha = tau <= 0.0005 ? 1.0 : 1.0 - Math.exp(-dt / tau);
    vrState.smoothYawDeg += (vrState.unwrappedYawDeg - vrState.smoothYawDeg) * alpha;
    vrState.smoothPitchDeg += (relPitchDeg - vrState.smoothPitchDeg) * alpha;

    // Exact 180° H × 180° V mapping respecting AutoAIMTurret axis convention
    const dirX = state.invertX ? 1.0 : -1.0;
    const dirY = state.invertY ? 1.0 : -1.0;
    const rawX = 90.0 + dirX * vrState.smoothYawDeg * vrState.gainX;
    const rawY = 90.0 + dirY * vrState.smoothPitchDeg * vrState.gainY;

    vrState.atLimitX = rawX <= 0.2 || rawX >= 179.8;
    vrState.atLimitY = rawY <= 0.2 || rawY >= 179.8;
    const anyLimit = vrState.atLimitX || vrState.atLimitY;
    if (anyLimit && !vrState.prevAtLimit) {
      pulseAllControllers(session, 0.35, 25);
    }
    vrState.prevAtLimit = anyLimit;

    const clampedX = clamp(rawX, 0, 180);
    const clampedY = clamp(rawY, 0, 180);
    vrState.targetX = clampedX;
    vrState.targetY = clampedY;

    // Deadband eliminates micro-tremor so ESP32 Auto-Detach works smoothly when still
    const dx = Math.abs(clampedX - vrState.lastSentX);
    const dy = Math.abs(clampedY - vrState.lastSentY);
    const hitHardEdge =
      (clampedX === 0 && vrState.lastSentX !== 0) ||
      (clampedX === 180 && vrState.lastSentX !== 180) ||
      (clampedY === 0 && vrState.lastSentY !== 0) ||
      (clampedY === 180 && vrState.lastSentY !== 180);

    if (dx >= vrState.deadbandDeg || dy >= vrState.deadbandDeg || hitHardEdge) {
      vrState.lastSentX = clampedX;
      vrState.lastSentY = clampedY;
      state.manualX = clampedX;
      state.manualY = clampedY;
      if (typeof pushUnifiedManualState === 'function') {
        pushUnifiedManualState({ includeAngles: true });
      }
    }
  }

  /* ================= WEBXR STEREO RENDER LOOP (72/90/120 Hz) ================= */
  function drawTexturedMesh(gl, progInfo, geom, mvp, tex, alpha) {
    gl.useProgram(progInfo.prog);
    gl.uniformMatrix4fv(progInfo.uMvp, false, mvp);
    gl.uniform1f(progInfo.uAlpha, alpha);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(progInfo.uTex, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, geom.vbo);
    gl.enableVertexAttribArray(progInfo.aPos);
    gl.vertexAttribPointer(progInfo.aPos, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(progInfo.aUv);
    gl.vertexAttribPointer(progInfo.aUv, 2, gl.FLOAT, false, 20, 12);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, geom.ibo);
    gl.drawElements(gl.TRIANGLES, geom.count, gl.UNSIGNED_SHORT, 0);
  }

  function drawCageMesh(gl, progInfo, geom, mvp) {
    gl.useProgram(progInfo.prog);
    gl.uniformMatrix4fv(progInfo.uMvp, false, mvp);
    gl.bindBuffer(gl.ARRAY_BUFFER, geom.vbo);
    gl.enableVertexAttribArray(progInfo.aPos);
    gl.vertexAttribPointer(progInfo.aPos, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(progInfo.aCol);
    gl.vertexAttribPointer(progInfo.aCol, 4, gl.FLOAT, false, 28, 12);
    gl.drawArrays(gl.LINES, 0, geom.count);
  }

  function onXRFrame(time, frame) {
    const session = frame.session;
    if (!vrState.active || session !== vrState.session) return;
    session.requestAnimationFrame(onXRFrame);

    const now = performance.now();
    const dt = vrState.lastFrameTime
      ? clamp((now - vrState.lastFrameTime) / 1000, 0.001, 0.05)
      : 1 / 72;
    vrState.lastFrameTime = now;

    // 1. Poll Quest 3S Touch Plus controllers
    pollQuestControllers(session, now, dt);

    // 2. Get Viewer Pose & run 180°×180° Head Tracking
    const pose = frame.getViewerPose(vrState.refSpace);
    if (!pose) return;
    processHeadPose(pose, dt, session);

    const gl = vrState.gl;
    const glLayer = session.renderState.baseLayer;
    gl.bindFramebuffer(gl.FRAMEBUFFER, glLayer.framebuffer);

    // 3. Upload latest video frame (off-thread ImageBitmap preferred, <img> fallback)
    if (vrState.pendingBitmap) {
      const bmp = vrState.pendingBitmap;
      vrState.pendingBitmap = null;
      if (bmp.width > 0 && bmp.height > 0) {
        const aspect = bmp.width / bmp.height;
        if (Math.abs(aspect - vrState.videoAspect) > 0.02) {
          vrState.videoAspect = aspect;
          ensureVisorGeometry();
        }
        gl.bindTexture(gl.TEXTURE_2D, vrState.videoTex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
      }
      try { bmp.close(); } catch (_e) {}
    } else if (vrState.videoFramesRx === 0) {
      const img = document.getElementById('videoFeed');
      if (img && img.complete && img.naturalWidth > 0 && img.naturalHeight > 0) {
        const aspect = img.naturalWidth / img.naturalHeight;
        if (Math.abs(aspect - vrState.videoAspect) > 0.02) {
          vrState.videoAspect = aspect;
          ensureVisorGeometry();
        }
        try {
          gl.bindTexture(gl.TEXTURE_2D, vrState.videoTex);
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        } catch (_e) {}
      }
    }

    // 4. Redraw 2D Tactical HUD texture at ~20 Hz (zero waste at 90/120 Hz)
    if (now - vrState.lastHudDrawTs >= 50) {
      vrState.lastHudDrawTs = now;
      drawVrHud(now);
      gl.bindTexture(gl.TEXTURE_2D, vrState.hudTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, vrState.hudCanvas);
    }

    // 5. Render Left + Right Eye Views
    const isAr = vrState.sessionMode === 'immersive-ar';
    gl.clearColor(isAr ? 0.0 : 0.02, isAr ? 0.0 : 0.035, isAr ? 0.0 : 0.06, isAr ? 0.0 : 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const headMat = pose.transform.matrix;
    const cageMat = rotYMat4((-vrState.refYawDeg * Math.PI) / 180);

    for (const view of pose.views) {
      const vp = glLayer.getViewport(view);
      gl.viewport(vp.x, vp.y, vp.width, vp.height);

      const viewMat = view.transform.inverse.matrix;
      const projMat = view.projectionMatrix;
      const vpMat = mulMat4(projMat, viewMat);

      // (a) World-locked 180°×180° spatial reference cage
      if (vrState.showCage && !isAr) {
        gl.disable(gl.DEPTH_TEST);
        const cageMvp = mulMat4(vpMat, cageMat);
        drawCageMesh(gl, vrState.lineProg, vrState.cageGeom, cageMvp);
      }

      // (b) Head-locked curved video visor (proper stereo IPD convergence!)
      gl.enable(gl.DEPTH_TEST);
      const headMvp = mulMat4(vpMat, headMat);
      drawTexturedMesh(gl, vrState.texProg, vrState.visorGeom, headMvp, vrState.videoTex, 1.0);

      // (c) Head-locked tactical HUD overlay (5 cm closer for clean stereo depth)
      gl.disable(gl.DEPTH_TEST);
      drawTexturedMesh(gl, vrState.texProg, vrState.hudGeom, headMvp, vrState.hudTex, 1.0);
    }
  }

  /* ================= SESSION LIFECYCLE ================= */
  async function startWebXRSession(modeOverride = null) {
    const mode = modeOverride || vrState.sessionMode || 'immersive-vr';
    if (!navigator.xr) {
      showToast('WebXR indisponível neste navegador. Use HTTPS no Meta Quest 3S.');
      return false;
    }

    // Leave Pointer Lock / Game Mode cleanly before entering VR
    if (state.pointerLocked && document.exitPointerLock) {
      try { document.exitPointerLock(); } catch (_e) {}
    }
    if (state.gameMode && typeof exitGameMode === 'function') {
      exitGameMode();
    }

    try {
      initWebGLForXR();
      if (typeof vrState.gl.makeXRCompatible === 'function') {
        await vrState.gl.makeXRCompatible();
      }

      const session = await navigator.xr.requestSession(mode, {
        optionalFeatures: ['local', 'local-floor', 'hand-tracking'],
      });

      vrState.session = session;
      vrState.sessionMode = mode;
      vrState.active = true;
      state.vrActive = true;
      vrState.paused = false;
      vrState.clutchHeld = false;
      vrState.calibrated = false;
      vrState.lastFrameTime = 0;
      vrState.showHintsUntil = performance.now() + 8000;
      vrState.prevButtons = { a: false, b: false, x: false, y: false, stickL: false, stickR: false };

      closeVrModal();

      // Switch turret to Manual mode & center ready for 180x180 head tracking
      if (state.autoAim && typeof setOperatingMode === 'function') {
        setOperatingMode(false, { silent: true });
      }
      sf.sendAngles = true;

      // Bind hand-tracking / gaze select events (pinch to fire Laser / Flash!)
      session.addEventListener('selectstart', (ev) => {
        const hand = ev.inputSource && ev.inputSource.handedness;
        if (hand === 'left') {
          state.vrLedHeld = true;
        } else {
          state.vrLaserHeld = true;
        }
        if (typeof pushUnifiedManualState === 'function') {
          pushUnifiedManualState({ includeAngles: !state.autoAim });
        }
      });
      session.addEventListener('selectend', (ev) => {
        const hand = ev.inputSource && ev.inputSource.handedness;
        if (hand === 'left') {
          state.vrLedHeld = false;
        } else {
          state.vrLaserHeld = false;
        }
        if (typeof pushUnifiedManualState === 'function') {
          pushUnifiedManualState({ includeAngles: !state.autoAim });
        }
      });
      session.addEventListener('squeeze', () => {
        // Hand-tracking squeeze gesture recenters gaze
        recenterVrView(true);
      });
      session.addEventListener('end', onXRSessionEnded);

      let scaleFactor = 1.0;
      if (typeof XRWebGLLayer !== 'undefined' && typeof XRWebGLLayer.getNativeFramebufferScaleFactor === 'function') {
        scaleFactor = Math.min(1.25, XRWebGLLayer.getNativeFramebufferScaleFactor(session));
      }
      const glLayer = new XRWebGLLayer(session, vrState.gl, {
        framebufferScaleFactor: scaleFactor,
        alpha: mode === 'immersive-ar',
        antialias: true,
        depth: true,
      });
      session.updateRenderState({ baseLayer: glLayer });

      // Prefer 'local' reference space (origin at head level, ideal for seated/standing 180° tracking)
      try {
        vrState.refSpace = await session.requestReferenceSpace('local');
      } catch (_e) {
        vrState.refSpace = await session.requestReferenceSpace('viewer');
      }

      // Listen for Quest system Recenter button (holding Meta button!)
      if (vrState.refSpace && typeof vrState.refSpace.addEventListener === 'function') {
        vrState.refSpace.addEventListener('reset', () => {
          recenterVrView(true);
        });
      }

      startVrVideoPump();
      vrNotify('MODO VR ATIVO · OLHE LIVREMENTE 180°×180°', 3200);
      renderVrButtons();
      session.requestAnimationFrame(onXRFrame);
      return true;
    } catch (err) {
      vrState.active = false;
      state.vrActive = false;
      console.error('[VR] Falha ao iniciar sessão WebXR:', err);
      showToast(`Não foi possível iniciar WebXR: ${err.message || err}`, 3600);
      renderVrButtons();
      return false;
    }
  }

  function onXRSessionEnded() {
    vrState.active = false;
    state.vrActive = false;
    vrState.session = null;
    vrState.refSpace = null;
    vrState.rightTriggerHeld = false;
    vrState.leftTriggerHeld = false;
    vrState.clutchHeld = false;
    state.vrLaserHeld = false;
    state.vrLedHeld = false;
    stopVrVideoPump();

    // Fail-safe: turn off momentary laser/flash on VR exit
    if (typeof pushUnifiedManualState === 'function') {
      pushUnifiedManualState({ includeAngles: !state.autoAim });
    }
    renderVrButtons();
    showToast('Modo VR encerrado', 2000);
  }

  async function exitVrMode() {
    if (vrState.previewActive) {
      exitVrPreviewMode();
      return;
    }
    if (vrState.session) {
      try {
        await vrState.session.end();
      } catch (_e) {
        onXRSessionEnded();
      }
    }
  }

  /* ================= DESKTOP / MOBILE 180°×180° VR PREVIEW MODE ================= */
  function startVrPreviewMode() {
    closeVrModal();
    if (state.autoAim && typeof setOperatingMode === 'function') {
      setOperatingMode(false, { silent: true });
    }
    vrState.previewActive = true;
    state.vrActive = true;
    vrState.previewYaw = 0;
    vrState.previewPitch = 0;
    vrState.gyroEnabled = false;
    vrState.gyroRefAlpha = null;
    vrState.gyroRefBeta = null;

    const ov = document.getElementById('vrPreviewOverlay');
    if (ov) {
      ov.classList.add('open');
      ov.setAttribute('aria-hidden', 'false');
    }
    document.body.classList.add('game-mode-active');

    const pvImg = document.getElementById('vrPreviewImg');
    if (pvImg) pvImg.src = `/video_feed?vrp=${Date.now()}`;

    state.manualX = 90;
    state.manualY = 90;
    if (typeof pushUnifiedManualState === 'function') {
      pushUnifiedManualState({ includeAngles: true });
    }
    updatePreviewHud();
    renderVrButtons();
  }

  function exitVrPreviewMode() {
    vrState.previewActive = false;
    state.vrActive = false;
    vrState.gyroEnabled = false;
    state.vrLaserHeld = false;
    state.vrLedHeld = false;
    window.removeEventListener('deviceorientation', onPreviewDeviceOrientation);

    const ov = document.getElementById('vrPreviewOverlay');
    if (ov) {
      ov.classList.remove('open');
      ov.setAttribute('aria-hidden', 'true');
    }
    const pvImg = document.getElementById('vrPreviewImg');
    if (pvImg) pvImg.removeAttribute('src');
    document.body.classList.remove('game-mode-active');

    if (typeof pushUnifiedManualState === 'function') {
      pushUnifiedManualState({ includeAngles: !state.autoAim });
    }
    renderVrButtons();
  }

  function applyPreviewAngles(yawDeg, pitchDeg) {
    vrState.previewYaw = clamp(yawDeg, -90, 90);
    vrState.previewPitch = clamp(pitchDeg, -90, 90);
    const dirX = state.invertX ? 1.0 : -1.0;
    const dirY = state.invertY ? 1.0 : -1.0;
    const x = clamp(90.0 + dirX * vrState.previewYaw * vrState.gainX, 0, 180);
    const y = clamp(90.0 + dirY * vrState.previewPitch * vrState.gainY, 0, 180);
    state.manualX = x;
    state.manualY = y;
    vrState.targetX = x;
    vrState.targetY = y;
    if (typeof pushUnifiedManualState === 'function') {
      pushUnifiedManualState({ includeAngles: true });
    }
    updatePreviewHud();
  }

  function updatePreviewHud() {
    const elPan = document.getElementById('vrPrevPan');
    const elTilt = document.getElementById('vrPrevTilt');
    const elYaw = document.getElementById('vrPrevYaw');
    const elPitch = document.getElementById('vrPrevPitch');
    const elBar = document.getElementById('vrPrevPanDot');
    const elLad = document.getElementById('vrPrevTiltDot');
    if (elPan) elPan.textContent = `${vrState.targetX.toFixed(1)}°`;
    if (elTilt) elTilt.textContent = `${vrState.targetY.toFixed(1)}°`;
    if (elYaw) elYaw.textContent = `${vrState.previewYaw >= 0 ? '+' : ''}${vrState.previewYaw.toFixed(0)}°`;
    if (elPitch) elPitch.textContent = `${vrState.previewPitch >= 0 ? '+' : ''}${vrState.previewPitch.toFixed(0)}°`;
    if (elBar) elBar.style.left = `${clamp(50 + (vrState.previewYaw / 90) * 50, 0, 100)}%`;
    if (elLad) elLad.style.top = `${clamp(50 - (vrState.previewPitch / 90) * 50, 0, 100)}%`;
  }

  function onPreviewDeviceOrientation(ev) {
    if (!vrState.previewActive || !vrState.gyroEnabled) return;
    if (ev.alpha == null || ev.beta == null) return;
    if (vrState.gyroRefAlpha === null) {
      vrState.gyroRefAlpha = ev.alpha;
      vrState.gyroRefBeta = ev.beta;
    }
    // Alpha increases counter-clockwise -> negate for right-positive yaw
    const relYaw = -wrapDeg180(ev.alpha - vrState.gyroRefAlpha);
    const relPitch = clamp(ev.beta - vrState.gyroRefBeta, -90, 90);
    applyPreviewAngles(relYaw, relPitch);
  }

  async function togglePreviewGyro() {
    if (vrState.gyroEnabled) {
      vrState.gyroEnabled = false;
      window.removeEventListener('deviceorientation', onPreviewDeviceOrientation);
      const b = document.getElementById('btnVrPrevGyro');
      if (b) b.classList.remove('active');
      return;
    }
    if (typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function') {
      try {
        const perm = await DeviceOrientationEvent.requestPermission();
        if (perm !== 'granted') {
          showToast('Permissão de giroscópio negada.');
          return;
        }
      } catch (_e) {
        showToast('Erro ao ativar giroscópio.');
        return;
      }
    }
    vrState.gyroRefAlpha = null;
    vrState.gyroRefBeta = null;
    vrState.gyroEnabled = true;
    window.addEventListener('deviceorientation', onPreviewDeviceOrientation);
    const b = document.getElementById('btnVrPrevGyro');
    if (b) b.classList.add('active');
    showToast('Giroscópio 180°×180° ativado!');
  }

  function recenterPreview() {
    vrState.gyroRefAlpha = null;
    vrState.gyroRefBeta = null;
    applyPreviewAngles(0, 0);
    showToast('Centro VR recalibrado (90° / 90°)');
  }

  /* ================= MODAL & SETTINGS UI ================= */
  async function detectVrCapabilities() {
    // 1. Fetch server HTTPS info for Quest 3S one-click HTTPS redirect
    try {
      const r = await fetch('/api/vr_info', { cache: 'no-store' });
      if (r.ok) {
        vrState.vrInfo = await r.json();
      }
    } catch (_e) {}

    // 2. Check WebXR support (Meta Quest 3S Browser exposes navigator.xr on HTTPS)
    if (navigator.xr && typeof navigator.xr.isSessionSupported === 'function') {
      try {
        vrState.xrSupportedVr = await navigator.xr.isSessionSupported('immersive-vr');
      } catch (_e) {
        vrState.xrSupportedVr = false;
      }
      try {
        vrState.xrSupportedAr = await navigator.xr.isSessionSupported('immersive-ar');
      } catch (_e) {
        vrState.xrSupportedAr = false;
      }
    }

    renderVrButtons();
    renderVrModalState();
  }

  function renderVrButtons() {
    const ids = ['btnHeaderVr', 'btnStageVr', 'btnGameVr'];
    for (const id of ids) {
      const btn = document.getElementById(id);
      if (!btn) continue;
      btn.classList.toggle('vr-active', vrState.active || vrState.previewActive);
      btn.classList.toggle('vr-ready', vrState.xrSupportedVr);
    }
  }

  function renderVrModalState() {
    const statusBanner = document.getElementById('vrCapBanner');
    const httpsBox = document.getElementById('vrHttpsBox');
    const httpsLink = document.getElementById('vrHttpsLink');
    const lanUrlCode = document.getElementById('vrLanUrlCode');
    const btnLaunch = document.getElementById('btnVrLaunchNow');
    const arOpt = document.getElementById('vrModeArBtn');

    const isSecure = Boolean(window.isSecureContext);
    const sslPort = (vrState.vrInfo && vrState.vrInfo.ssl_port) || 5443;
    const httpsEnabled = Boolean(vrState.vrInfo && vrState.vrInfo.https_enabled);
    const bestHttpsUrl =
      (vrState.vrInfo && vrState.vrInfo.https_urls && vrState.vrInfo.https_urls[0]) ||
      `https://${location.hostname}:${sslPort}/`;
    const currentHostHttps = `https://${location.hostname}:${sslPort}${location.pathname}`;

    if (lanUrlCode) lanUrlCode.textContent = bestHttpsUrl;
    if (httpsLink) httpsLink.href = currentHostHttps;

    if (arOpt) {
      arOpt.disabled = !vrState.xrSupportedAr;
      arOpt.title = vrState.xrSupportedAr
        ? 'Realidade Mista com Passthrough colorido do Quest 3S'
        : 'Disponível no navegador do Meta Quest 3S via HTTPS';
    }

    if (vrState.xrSupportedVr) {
      if (statusBanner) {
        statusBanner.className = 'vr-status-banner ready';
        statusBanner.innerHTML = '<strong>Meta Quest / WebXR Detectado!</strong> Pronto para entrar em Modo VR estereoscópico 180°×180°.';
      }
      if (httpsBox) httpsBox.classList.add('hidden');
      if (btnLaunch) {
        btnLaunch.disabled = false;
        btnLaunch.textContent = vrState.sessionMode === 'immersive-ar'
          ? 'Entrar em Passthrough MR (Quest 3S)'
          : 'Entrar em Modo VR (Quest 3S)';
      }
    } else if (!isSecure) {
      if (statusBanner) {
        statusBanner.className = 'vr-status-banner warn';
        statusBanner.innerHTML =
          '<strong>HTTPS necessário no Meta Quest 3S:</strong> o navegador do Quest só libera WebXR (<code>navigator.xr</code>) em conexões <b>HTTPS</b>.';
      }
      if (httpsBox) httpsBox.classList.toggle('hidden', !httpsEnabled);
      if (btnLaunch) {
        btnLaunch.disabled = true;
        btnLaunch.textContent = 'WebXR requer HTTPS (:5443)';
      }
    } else {
      if (statusBanner) {
        statusBanner.className = 'vr-status-banner info';
        statusBanner.innerHTML =
          '<strong>Headset WebXR não detectado neste dispositivo.</strong> Abra o endereço HTTPS abaixo no navegador do <b>Meta Quest 3S</b> ou teste agora no <b>Preview 180°×180°</b>.';
      }
      if (httpsBox) httpsBox.classList.add('hidden');
      if (btnLaunch) {
        btnLaunch.disabled = true;
        btnLaunch.textContent = 'Abra no Meta Quest 3S para WebXR';
      }
    }

    // Sync controls inside modal
    document.querySelectorAll('#vrGainSeg .seg-btn').forEach((b) => {
      b.classList.toggle('active', Math.abs(parseFloat(b.dataset.gain) - vrState.gainX) < 0.05);
    });
    document.querySelectorAll('#vrSessionSeg .seg-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.mode === vrState.sessionMode);
    });
    const elSmooth = document.getElementById('vrSmoothRange');
    const elSmoothVal = document.getElementById('vrSmoothVal');
    if (elSmooth) elSmooth.value = String(vrState.smoothing);
    if (elSmoothVal) elSmoothVal.textContent = vrState.smoothing <= 0.01 ? '0% (Instantâneo)' : `${Math.round(vrState.smoothing * 100)}%`;

    const elDead = document.getElementById('vrDeadbandRange');
    const elDeadVal = document.getElementById('vrDeadbandVal');
    if (elDead) elDead.value = String(vrState.deadbandDeg);
    if (elDeadVal) elDeadVal.textContent = `${vrState.deadbandDeg.toFixed(2)}°`;

    const elCage = document.getElementById('vrShowCage');
    if (elCage) elCage.checked = vrState.showCage;
    const elRecPitch = document.getElementById('vrRecenterPitch');
    if (elRecPitch) elRecPitch.checked = vrState.recenterPitch;
  }

  function openVrModal({ autoLaunchIfReady = false } = {}) {
    if (vrState.active || vrState.previewActive) {
      exitVrMode();
      return;
    }
    if (autoLaunchIfReady && vrState.xrSupportedVr) {
      startWebXRSession(vrState.sessionMode);
      return;
    }
    renderVrModalState();
    const modal = document.getElementById('vrModal');
    if (modal) {
      modal.classList.add('open');
      modal.setAttribute('aria-hidden', 'false');
    }
  }

  function closeVrModal() {
    const modal = document.getElementById('vrModal');
    if (modal) {
      modal.classList.remove('open');
      modal.setAttribute('aria-hidden', 'true');
    }
  }

  function setVrGain(g) {
    const v = clamp(parseFloat(g) || 1.0, 0.5, 2.5);
    vrState.gainX = v;
    vrState.gainY = v;
    localStorage.setItem('autoaim_vr_gain_x', String(v));
    localStorage.setItem('autoaim_vr_gain_y', String(v));
    renderVrModalState();
  }

  function setVrSessionMode(m) {
    vrState.sessionMode = m === 'immersive-ar' ? 'immersive-ar' : 'immersive-vr';
    localStorage.setItem('autoaim_vr_session_mode', vrState.sessionMode);
    renderVrModalState();
  }

  function setVrSmoothing(val) {
    vrState.smoothing = clamp(parseFloat(val) || 0, 0, 0.85);
    localStorage.setItem('autoaim_vr_smooth', String(vrState.smoothing));
    renderVrModalState();
  }

  function setVrDeadband(val) {
    vrState.deadbandDeg = clamp(parseFloat(val) || 0, 0, 1.5);
    localStorage.setItem('autoaim_vr_deadband', String(vrState.deadbandDeg));
    renderVrModalState();
  }

  function setVrShowCage(checked) {
    vrState.showCage = Boolean(checked);
    localStorage.setItem('autoaim_vr_cage', vrState.showCage ? '1' : '0');
  }

  function setVrRecenterPitch(checked) {
    vrState.recenterPitch = Boolean(checked);
    localStorage.setItem('autoaim_vr_recenter_pitch', vrState.recenterPitch ? '1' : '0');
  }

  function copyVrLanUrl() {
    const el = document.getElementById('vrLanUrlCode');
    const txt = el ? el.textContent.trim() : '';
    if (!txt) return;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(
        () => showToast('URL HTTPS copiada! Cole no navegador do Quest 3S.'),
        () => showToast(txt)
      );
    } else {
      showToast(txt);
    }
  }

  /* ================= PREVIEW POINTER BINDING ================= */
  function initPreviewBindings() {
    const surface = document.getElementById('vrPreviewSurface');
    if (surface) {
      surface.addEventListener('pointerdown', (ev) => {
        if (!vrState.previewActive) return;
        ev.preventDefault();
        try { surface.setPointerCapture(ev.pointerId); } catch (_e) {}
        vrState.previewDragging = true;
        vrState.previewLastX = ev.clientX;
        vrState.previewLastY = ev.clientY;
      });
      surface.addEventListener('pointermove', (ev) => {
        if (!vrState.previewActive || !vrState.previewDragging) return;
        ev.preventDefault();
        const dx = ev.clientX - vrState.previewLastX;
        const dy = ev.clientY - vrState.previewLastY;
        vrState.previewLastX = ev.clientX;
        vrState.previewLastY = ev.clientY;
        applyPreviewAngles(vrState.previewYaw + dx * 0.25, vrState.previewPitch - dy * 0.25);
      });
      const endDrag = () => { vrState.previewDragging = false; };
      surface.addEventListener('pointerup', endDrag);
      surface.addEventListener('pointercancel', endDrag);
    }

    // Preview hold Laser / Flash buttons
    const bindPrevHold = (id, key) => {
      const btn = document.getElementById(id);
      if (!btn) return;
      const setHeld = (on) => {
        state[key] = on;
        btn.classList.toggle('active', on);
        if (typeof pushUnifiedManualState === 'function') {
          pushUnifiedManualState({ includeAngles: !state.autoAim });
        }
      };
      btn.addEventListener('pointerdown', (e) => { e.preventDefault(); setHeld(true); });
      btn.addEventListener('pointerup', () => setHeld(false));
      btn.addEventListener('pointercancel', () => setHeld(false));
      btn.addEventListener('pointerleave', () => setHeld(false));
    };
    bindPrevHold('btnVrPrevLaser', 'vrLaserHeld');
    bindPrevHold('btnVrPrevFlash', 'vrLedHeld');
  }

  /* ================= EXPORT PUBLIC API ================= */
  window.vrMode = {
    open: openVrModal,
    closeModal: closeVrModal,
    launchXR: startWebXRSession,
    exit: exitVrMode,
    recenter: recenterVrView,
    startPreview: startVrPreviewMode,
    exitPreview: exitVrPreviewMode,
    recenterPreview,
    togglePreviewGyro,
    setGain: setVrGain,
    setSessionMode: setVrSessionMode,
    setSmoothing: setVrSmoothing,
    setDeadband: setVrDeadband,
    setShowCage: setVrShowCage,
    setRecenterPitch: setVrRecenterPitch,
    copyLanUrl: copyVrLanUrl,
    isActive: () => vrState.active || vrState.previewActive,
    getState: () => vrState,
  };

  window.enterVrMode = function () {
    // On Meta Quest 3S (HTTPS + WebXR ready), open modal OR launch directly?
    // Opening the VR launch modal lets the user pick VR vs Passthrough MR & 1:1 gain,
    // OR clicking the big launch button starts WebXR in 1 tap (preserving user-gesture requirement!).
    // Even better: if user holds Shift or already opened from modal, launch directly;
    // on Quest 3S clicking "Modo VR" launches WebXR IMMEDIATELY with 1 tap for impeccable usability,
    // while a small gear icon (or non-XR device) opens the VR Settings / HTTPS modal!
    if (vrState.active || vrState.previewActive) {
      exitVrMode();
      return;
    }
    if (vrState.xrSupportedVr) {
      startWebXRSession(vrState.sessionMode);
    } else {
      openVrModal({ autoLaunchIfReady: false });
    }
  };

  window.openVrSettings = function () {
    openVrModal({ autoLaunchIfReady: false });
  };

  document.addEventListener('DOMContentLoaded', () => {
    initPreviewBindings();
    detectVrCapabilities();
    if (navigator.xr && typeof navigator.xr.addEventListener === 'function') {
      navigator.xr.addEventListener('devicechange', detectVrCapabilities);
    }
  });
})();
