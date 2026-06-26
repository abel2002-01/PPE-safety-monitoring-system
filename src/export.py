"""Export the fine-tuned YOLOv8 model to optimized inference formats.

Produces (into models/):
    best.onnx                  ONNX (portable baseline; simplified)
    best_openvino_model/       OpenVINO IR (fast CPU -> HF Spaces deploy path)
    best.engine                TensorRT FP16 (local NVIDIA GPU, real-time)

TensorRT export is attempted only when a CUDA GPU + the `tensorrt` package are
present; otherwise it is skipped with a note (ONNX-CUDA covers local GPU instead).

Usage:
    python src/export.py
    python src/export.py --weights models/best.pt --no-trt
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def _move_into_models(src: str | Path, dst_name: str) -> None:
    src = Path(src).resolve()
    if not src.exists():
        return
    dst = (MODELS / dst_name).resolve()
    if src == dst:
        print(f"  -> {dst} (already in place)")
        return
    if dst.exists():
        shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
    shutil.move(str(src), str(dst))
    print(f"  -> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(MODELS / "best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--no-trt", action="store_true", help="Skip TensorRT export.")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"{weights} not found — train first (python src/train.py).")

    from ultralytics import YOLO
    import torch

    MODELS.mkdir(exist_ok=True)

    # ---- ONNX (portable baseline) ----
    print("\n[1/3] Exporting ONNX ...")
    onnx_path = YOLO(str(weights)).export(
        format="onnx", imgsz=args.imgsz, opset=12, simplify=True, dynamic=False
    )
    _move_into_models(onnx_path, "best.onnx")

    # ---- OpenVINO (CPU deploy) ----
    print("\n[2/3] Exporting OpenVINO ...")
    ov_path = YOLO(str(weights)).export(format="openvino", imgsz=args.imgsz)
    # Ultralytics writes a "<stem>_openvino_model" directory.
    _move_into_models(ov_path, "best_openvino_model")

    # ---- TensorRT (local GPU, optional) ----
    if args.no_trt:
        print("\n[3/3] TensorRT skipped (--no-trt).")
    elif not torch.cuda.is_available():
        print("\n[3/3] TensorRT skipped: no CUDA GPU detected.")
    else:
        try:
            import tensorrt  # noqa: F401
            print("\n[3/3] Exporting TensorRT (FP16) ...")
            trt_path = YOLO(str(weights)).export(
                format="engine", imgsz=args.imgsz, half=True
            )
            _move_into_models(trt_path, "best.engine")
        except ImportError:
            print("\n[3/3] TensorRT skipped: `tensorrt` not installed.")
            print("      (ONNX-CUDA already covers local GPU real-time.)")
        except Exception as e:  # engine build can fail on low VRAM / driver mismatch
            print(f"\n[3/3] TensorRT export failed ({type(e).__name__}: {e}). Skipping.")

    print("\nExport complete. Artifacts in models/.")


if __name__ == "__main__":
    main()
