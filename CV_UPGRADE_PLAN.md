# Plano de Evolução da Visão Computacional — AutoAIM Turret (AMD RX 580 8GB)

Documento de referência com a arquitetura recomendada, análise de mercado e cálculo de custo CPU/GPU para evoluir o pipeline de visão computacional de `turret_controller.py` rodando em **Ubuntu Server + Docker + AMD Radeon RX 580 8GB (Mesa RADV Vulkan + ncnn)**.

---

## 1. Diagnóstico do Estado Atual
- **Backend GPU:** `ncnn` via Vulkan Compute (Mesa RADV) — **escolha correta para Polaris (GCN 4.0)**, já que ROCm/MIGraphX não suportam RX 580 e DirectML é instável/Windows-only.
- **Manter FP32 na Polaris:** `use_fp16_packed/storage/arithmetic = False` (RX 580 não tem FP16 packed 2× nativo).
- **Folga de GPU:** A RX 580 tem **6,17 TFLOPS FP32** e **256 GB/s**; com `YOLOv8n` (~5–8 ms/frame) a 22,5 FPS (janela de `44,4 ms/frame`), usa apenas ~15% da GPU.
- **Principais limitações atuais:**
  1. `YOLOv8n` (~37,3 mAP) perde alvos ocluídos, de perfil ou em baixa luz.
  2. Mira `head`/`upper`/`center` usa fração fixa da bounding box (erra quando a pessoa agacha ou inclina).
  3. Sem tracker com ID persistente e sem Filtro de Kalman / *Lead Tracking* (alvos andando rápido ficam atrás da mira).

---

## 2. Roadmap Sequencial Recomendado

### Fase 1 — Upgrade do Detector: `YOLOv8n` → `YOLO11s` (ou `YOLO11m`) em `ncnn` Vulkan
- **Por que YOLO11 e não YOLOv12 / RT-DETR / D-FINE:** CNNs puras (`YOLO11s/m`, C3k2) rodam 100% em shaders Vulkan otimizados no `ncnn`; modelos com atenção espacial/deformável sofrem fallback/overhead no `ncnn`.
- **Ganho:** `YOLO11s` (`47,0 mAP`, +9,7 mAP) ou `YOLO11m` (`51,5 mAP`, +14,2 mAP) com o mesmo tensor `[1, 84, 8400]`.
- **Custo estimado:** GPU `9–13 ms` (`11s`) ou `18–26 ms` (`11m`); **+0 ms CPU**.

### Fase 2 — Tracker Multi-Objeto (ByteTrack leve) + Kalman no Espaço Angular de Mundo + *Lead Tracking*
- Associação em 2 estágios (alta + baixa confiança por IoU) para manter `track_id` fixo (evita troca de pessoa e permite clicar para travar em um alvo).
- Filtro de Kalman de 4 estados `[\theta_x, \theta_y, \dot{\theta}_x, \dot{\theta}_y]` reaproveitando `hardware.get_pose_at(frame_ts - camera_latency)` — compensa o movimento da câmera sem precisar do Optical Flow caro do BoT-SORT.
- Predição balística (`pos + vel * latencia_total`) + *coast-through* em oclusões breves (3–6 frames).
- **Custo estimado:** **+0,2 a +0,5 ms CPU** (~0,3% de uma CPU 4-core).

### Fase 3 — Mira Anatômica Real com `YOLO11s-pose` (17 Keypoints)
- Se apenas `Pessoa` estiver ativo: 1 passada única de `YOLO11s-pose` (17 keypoints: nariz, olhos, orelhas, ombros, quadris).
- Se `Pessoa + Cachorro` estiverem ativos: `YOLO11s` (frame inteiro) + `YOLO11n-pose` (256×256) no crop da pessoa travada.
- Cabeça = média ponderada nariz/olhos/orelhas; Peito = ponto médio entre ombros; Centro = centróide ombros+quadris.
- **Custo estimado:** GPU `+1–3 ms`; CPU **+0,2 a +0,5 ms**.

### Fase 4 — Visão Noturna Adaptativa (CLAHE Condicional) + Thread de `imencode`
- Quando `ambient_luma < 75`, aplicar CLAHE leve no canal Y (`8×8`, `clipLimit=2.2`) antes da inferência.
- Desacoplar `cv2.imencode('.jpg')` do `/video_feed` em thread dedicada para reduzir ~2,5 ms da latência de controle do servo.
- **Custo estimado:** `0 ms` de dia / `+1,0–1,8 ms` CPU à noite.

### Fase 5 (Opcional) — Reconhecimento Facial "Amigo vs. Desconhecido" (Whitelist)
- OpenCV `FaceRecognizerSF` (`SFace` ONNX ~37 MB) em thread assíncrona, rodando apenas 1–2× por novo `track_id`.
- Permite bloquear disparo automático do laser em rostos autorizados ("Friendly Fire Lock") e identificar quem apareceu nos logs do Discord.
- **Custo estimado:** ~10 ms pontuais (< 0,3 ms/frame em média, < 0,3% de 4 cores).

---

## 3. Resumo do Orçamento Total (22,5 FPS = 44,4 ms/frame)
- **Todas as 5 fases com `YOLO11s` + Pose:** ~11–16 ms GPU (~25–36% RX 580) + ~7,5–11,5 ms CPU (~5–7% de uma CPU 4-core). Sobra ~28 ms/frame.
- **Todas as 5 fases com `YOLO11m` + Pose:** ~20–29 ms GPU (~45–65% RX 580) + ~7,5–11,5 ms CPU (~5–7% de uma CPU 4-core). Mantém 22,5 FPS travados.
