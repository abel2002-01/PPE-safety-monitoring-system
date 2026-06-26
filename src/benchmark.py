"""Benchmark inference speed across backends and print a results table.

Compares mean latency (ms) and throughput (FPS) for whichever of these are
available in models/:  PyTorch (.pt), ONNX (.onnx), OpenVINO (dir), TensorRT (.engine).
Runs warmup + timed iterations on a single fixed image so the comparison is fair.

Usage:
    python src/benchmark.py
    python src/benchmark.py --runs 100 --image assets/examples/sample.jpg
Outputs the table to stdout and to docs/figures/benchmark.csv for the report.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def _backends() -> list[tuple[str, Path]]:
    return [(label, MODELS / fname) for label, fname in [
        ("PyTorch", "best.pt"),
        ("ONNX", "best.onnx"),
        ("OpenVINO", "best_openvino_model"),
        ("TensorRT", "best.engine"),
    ] if (MODELS / fname).exists()]


def _bench_one(weights: Path, image: np.ndarray, runs: int, warmup: int, imgsz: int) -> float:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    for _ in range(warmup):
        model.predict(image, imgsz=imgsz, verbose=False)
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(image, imgsz=imgsz, verbose=False)
    return (time.perf_counter() - t0) / runs * 1000.0  # ms/frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    backends = _backends()
    if not backends:
        raise SystemExit("No model artifacts in models/. Run train.py + export.py first.")

    if args.image and Path(args.image).exists():
        import cv2
        image = cv2.imread(args.image)[:, :, ::-1]  # BGR->RGB
    else:
        print("No --image given; using a random 640x640 frame.")
        image = np.random.randint(0, 255, (args.imgsz, args.imgsz, 3), dtype=np.uint8)

    rows = []
    for label, weights in backends:
        print(f"Benchmarking {label} ...")
        try:
            ms = _bench_one(weights, image, args.runs, args.warmup, args.imgsz)
            rows.append((label, ms, 1000.0 / ms))
        except Exception as e:
            print(f"  {label} failed: {type(e).__name__}: {e}")

    rows.sort(key=lambda r: r[1])
    print("\n=== Inference benchmark"
          f" ({args.runs} runs, imgsz={args.imgsz}) ===")
    print(f"{'Backend':<12}{'Latency (ms)':>14}{'FPS':>10}{'Speedup':>10}")
    print("-" * 46)
    slowest = max(r[1] for r in rows)
    for label, ms, fps in rows:
        print(f"{label:<12}{ms:>14.2f}{fps:>10.1f}{slowest / ms:>9.2f}x")

    out = ROOT / "docs" / "figures" / "benchmark.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("backend,latency_ms,fps,speedup\n")
        for label, ms, fps in rows:
            f.write(f"{label},{ms:.2f},{fps:.1f},{slowest / ms:.2f}\n")
    print(f"\nSaved table -> {out}")


if __name__ == "__main__":
    main()
