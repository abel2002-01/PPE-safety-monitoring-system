---
title: PPE Safety Detector
emoji: 🦺
colorFrom: orange
colorTo: yellow
sdk: gradio
sdk_version: 6.19.0
app_file: app/app.py
pinned: false
license: mit
---

# 🦺 PPE Safety Monitor

YOLOv8s safety-monitoring app for construction-site PPE — hardhat, safety vest, mask, and
their "missing" counterparts — with **optimized inference** (ONNX / OpenVINO / TensorRT),
**spoken-voice alarm**, **HAZARD/SAFE banner + Safety Score**, **ByteTrack per-worker
tracking**, a **violation audit log (CSV)**, and **compliance analytics**. Webcam
real-time + image/video upload.

The voice-alert clips in `assets/audio/` are committed, so the CPU Space plays them with
no TTS engine. `lap` (in `app/requirements.txt`) enables ByteTrack tracking.

## Deploying this Space

This Space runs the whole repo with `app_file: app/app.py`. It needs **one** model
artifact present in `models/` (the app auto-selects it via `src/detect.py`):

- Recommended for CPU Spaces: **`models/best_openvino_model/`** (fastest on CPU), or
- `models/best.onnx`.

Model files are git-ignored in the main repo. When pushing the Space, force-add the
chosen artifact (small for YOLOv8n) or use git-lfs:

```bash
git add -f models/best_openvino_model            # or models/best.onnx
git commit -m "Add OpenVINO model for Space"
git push                                          # to the HF Space remote
```

If no fine-tuned model is found, the app falls back to COCO `yolov8n.pt` so it still
launches (it just won't detect PPE classes until the real weights are added).

## Notes
- Free CPU Spaces: use **YOLOv8n + OpenVINO**. Webcam streaming works; **image/video
  upload is the most reliable** demo path on shared CPU hardware.
- Local GPU users get TensorRT/ONNX-CUDA automatically — no code change.
