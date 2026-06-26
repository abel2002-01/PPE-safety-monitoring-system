"""Fine-tune YOLOv8n (COCO-pretrained) on the PPE dataset — transfer learning.

Device is auto-selected: the local NVIDIA RTX 3050 (6 GB) if available, else CPU.
Batch size and AMP are tuned to fit 6 GB of VRAM.

Usage:
    python src/train.py                       # sensible defaults
    python src/train.py --epochs 60 --batch 12
    python src/train.py --model yolov8s.pt    # a bit more accurate, still 6 GB-friendly
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"CUDA available -> training on GPU 0 ({name})")
        return "0"
    print("CUDA not available -> training on CPU (slow; prefer Colab GPU).")
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data" / "PPE" / "data.yaml"),
                    help="Path to dataset data.yaml (Roboflow export).")
    ap.add_argument("--model", default="yolov8n.pt", help="Pretrained weights to fine-tune.")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="Lower to 8 if you hit OOM on 6 GB.")
    ap.add_argument("--patience", type=int, default=15, help="Early-stopping patience.")
    ap.add_argument("--name", default="ppe_yolov8n")
    args = ap.parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        # Fall back to the repo's reference config if the Roboflow export isn't here yet.
        fallback = ROOT / "data" / "data.yaml"
        print(f"{data_yaml} not found; falling back to {fallback}.")
        print("Run `python src/get_data.py` first to download the dataset.")
        data_yaml = fallback

    from ultralytics import YOLO

    device = pick_device()
    model = YOLO(args.model)  # loads COCO-pretrained weights -> transfer learning

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        amp=True,                 # mixed precision -> fits 6 GB, faster
        cache=False,              # set "ram" if you have spare RAM and want speed
        patience=args.patience,
        project=str(ROOT / "runs"),
        name=args.name,
        plots=True,               # writes confusion matrix, PR curve, etc.
        seed=42,
    )

    # Promote the best checkpoint to models/best.pt for export/app to consume.
    best = Path(results.save_dir) / "weights" / "best.pt"
    if best.exists():
        dst = ROOT / "models" / "best.pt"
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(best, dst)
        print(f"\nBest weights -> {dst}")
        print(f"Training plots & metrics in: {results.save_dir}")
    else:
        print("Warning: best.pt not found; check the run directory.")


if __name__ == "__main__":
    main()
