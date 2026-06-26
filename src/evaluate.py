"""Evaluate the fine-tuned model and collect failure cases for the report.

Runs Ultralytics validation (mAP@0.5, mAP@0.5:0.95, per-class P/R, confusion
matrix, PR curve -> saved under runs/val/...), then scans the test split for a few
illustrative failure cases (low-confidence or empty predictions) and copies them to
docs/figures/failure_cases/ for discussion.

Usage:
    python src/evaluate.py
    python src/evaluate.py --data data/PPE/data.yaml --n-failures 5
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(MODELS / "best.pt"))
    ap.add_argument("--data", default=str(ROOT / "data" / "PPE_clean" / "data.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n-failures", type=int, default=5)
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"{weights} not found — train first (python src/train.py).")
    data = Path(args.data)
    if not data.exists():
        data = ROOT / "data" / "data.yaml"

    from ultralytics import YOLO

    model = YOLO(str(weights))

    print("Running validation ...")
    metrics = model.val(data=str(data), imgsz=args.imgsz,
                        project=str(ROOT / "runs"), name="val", plots=True)
    print("\n=== Metrics ===")
    print(f"mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"Precision    : {metrics.box.mp:.4f}")
    print(f"Recall       : {metrics.box.mr:.4f}")
    print(f"\nPlots (confusion matrix, PR curve) saved under: {metrics.save_dir}")
    print("Copy confusion_matrix.png and PR_curve.png into docs/figures/.")

    # ---- Collect a few failure cases from the test split ----
    test_imgs = ROOT / "data" / "PPE_clean" / "test" / "images"
    if not test_imgs.exists():
        print("\nNo test split found; skipping failure-case collection.")
        return

    out_dir = ROOT / "docs" / "figures" / "failure_cases"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\nScanning test split for failure cases (empty / low-confidence) ...")

    collected = 0
    for img in sorted(test_imgs.glob("*.*")):
        if collected >= args.n_failures:
            break
        res = model.predict(str(img), imgsz=args.imgsz, conf=0.25, verbose=False)[0]
        confs = res.boxes.conf.tolist()
        # Heuristic "failure": nothing detected, or best detection is weak.
        if not confs or max(confs) < 0.45:
            annotated = res.plot()  # BGR
            import cv2
            cv2.imwrite(str(out_dir / f"failure_{collected+1}_{img.stem}.jpg"), annotated)
            collected += 1
    print(f"Saved {collected} failure case(s) -> {out_dir}")
    print("Discuss likely causes (occlusion, small/distant workers, low light, "
          "vest-vs-clothing) in the report's Results section.")


if __name__ == "__main__":
    main()
