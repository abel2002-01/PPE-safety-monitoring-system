# 🦺 Real-Time PPE / Construction-Safety Detection

A computer-vision capstone: a **real-time object-detection** app that flags whether
construction workers are wearing required **PPE** (hardhat, safety vest, mask). Built
with **YOLOv8** transfer learning and **optimized inference** (ONNX → OpenVINO /
TensorRT), deployed as a **Gradio** web app.

> **Problem statement.** Given a live image/video stream of a construction site, the
> system detects whether workers are wearing required PPE (hardhat, safety vest) in
> real time, so that safety officers can spot non-compliance instantly.

## 🔗 Links
- **App (Hugging Face Spaces):** _add link_
- **GitHub repo:** _add link_
- **Documentation (PDF):** [`docs/main.tex`](docs/main.tex) → compile on Overleaf
- **Demo video (≤1:30):** _add link_

## ✨ Highlights
This is a full **safety-monitoring system**, not just a detector:
- **🔊 Spoken-voice alarm** — says "Warning, hardhat missing" when PPE is absent (clips bundled, work on Spaces).
- **🚦 HAZARD / SAFE banner + live Safety Score (0–100)** — instant visual verdict per scene.
- **👷 Per-worker tracking (ByteTrack)** — "Worker #3 — no hardhat", IDs persist across frames.
- **📋 Violation audit log + CSV export** — timestamped, downloadable compliance report.
- **📊 Compliance analytics** — per-class detection bar chart.
- **Transfer learning** from COCO-pretrained YOLOv8s onto a curated 10-class PPE dataset.
- **Data-centric cleaning**: dropped 15 sparse vehicle/equipment classes (`src/clean_data.py`).
- **Optimized inference** with a measured PyTorch vs ONNX vs OpenVINO speed comparison.
- **Backend auto-select**: TensorRT/PyTorch on a local GPU, OpenVINO/ONNX on CPU (Spaces) — same app code.
- **Three input modes**: live webcam, image upload, video upload.

## 📁 Structure
```
src/        get_data, clean_data, train, evaluate, export, benchmark, detect, make_voice
app/        Gradio app (app.py) + style.css + Spaces config
assets/     examples/ (demo images) + audio/ (voice-alert clips)
notebooks/  Colab training fallback
models/     trained + exported weights (git-ignored)
docs/       LaTeX report + figures
data/       YOLO data config (images pulled from Roboflow)
```

`src/detect.py` is the core: backend auto-select + `compliance_report()` (Safety Score,
status, violations) + `track()` (ByteTrack) + `assign_ppe_to_workers()` (per-worker PPE).

## 🚀 Quickstart
```bash
python -m venv .venv && . .venv/Scripts/activate     # Windows: .venv\Scripts\activate
# GPU torch first (CUDA 12.x driver):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 1) Data  (needs a free Roboflow API key)
set ROBOFLOW_API_KEY=...    &&  python src/get_data.py
python src/clean_data.py                 # curate -> 10 PPE-focused classes (data/PPE_clean)

# 2) Train (auto-uses the RTX 3050)
python src/train.py --model yolov8s.pt --data data/PPE_clean/data.yaml --epochs 100 --batch 12 --patience 30

# 3) Evaluate (mAP, confusion matrix, failure cases)
python src/evaluate.py

# 4) Export optimized formats + benchmark
python src/export.py
python src/benchmark.py

# 5) Run the app
python app/app.py
```
No GPU locally? Use [`notebooks/01_train_colab.ipynb`](notebooks/01_train_colab.ipynb).

## 📊 Results
Fill in after training (see `docs/figures/`):

| Metric | Value |
|---|---|
| mAP@0.5 | **0.653** |
| mAP@0.5:0.95 | **0.417** |
| Precision | **0.799** |
| Recall | **0.623** |

Model: YOLOv8s · Dataset: 10-class PPE clean subset (717 images) · Best epoch: 74/100

Per-class mAP@0.5: Safety Cone 0.85 · Mask 0.81 · Hardhat 0.76 · Person 0.74 · Safety Vest 0.68 · NO-Safety Vest 0.65 · NO-Hardhat 0.56 · NO-Mask 0.53

| Backend | Latency (ms) | FPS | Note |
|---|---|---|---|
| PyTorch (GPU, RTX 3050) | **21.1** | **47.4** | Local real-time |
| ONNX (CPU) | — | — | portable baseline |
| OpenVINO (CPU) | 71.1 | 14.1 | HF Spaces deploy |

## 🗂️ Dataset
Roboflow Universe — *Construction Site Safety* v30 (YOLOv8 export, CC BY 4.0), 25
classes, 717 images (521 train / 114 valid / 82 test). The PPE-relevant classes used for
the compliance verdict — `Hardhat, NO-Hardhat, Safety Vest, NO-Safety Vest, Person, Mask,
NO-Mask` — each have 100+ instances; the remaining equipment/vehicle classes are
long-tail extras from the source set. See `src/get_data.py` for the exact per-class
distribution dump.

## 📦 Tech
YOLOv8 (Ultralytics) · ONNX Runtime · OpenVINO · TensorRT · Gradio · OpenCV ·
Python 3.12 · NVIDIA RTX 3050.

## License
MIT.
