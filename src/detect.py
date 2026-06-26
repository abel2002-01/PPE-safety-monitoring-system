"""Shared inference helper: backend auto-selection, PPE compliance, and tracking.

Picks the fastest model artifact available, in priority order:
    1. TensorRT engine   (models/best.engine)        -> local NVIDIA GPU, fastest
    2. PyTorch           (models/best.pt)             -> always loads (GPU or CPU)
    3. OpenVINO          (models/best_openvino_model) -> fast CPU (HF Spaces deploy)
    4. ONNX              (models/best.onnx)           -> portable fallback
If none of the fine-tuned artifacts exist, falls back to COCO ``yolov8n.pt`` so the
app still launches.

Ultralytics' ``YOLO`` loads every one of these formats with a uniform predict()/track()
API, so the app code never has to branch on the backend.

Beyond raw detection this module turns boxes into a **safety report**: per-frame PPE
compliance, a 0-100 Safety Score, and (when tracking) a per-worker breakdown that powers
the alarm, banner, audit log and analytics in the app.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# PPE classes that matter for the compliance verdict.
POSITIVE = {"Hardhat", "Safety Vest", "Mask"}
NEGATIVE = {"NO-Hardhat", "NO-Safety Vest", "NO-Mask"}
# Map a "missing" class to the voice-clip key (highest priority first).
VIOLATION_PRIORITY = ["NO-Hardhat", "NO-Safety Vest", "NO-Mask"]
VIOLATION_AUDIO = {
    "NO-Hardhat": "no_hardhat",
    "NO-Safety Vest": "no_vest",
    "NO-Mask": "no_mask",
}


def _resolve_weights() -> tuple[str, str]:
    """Return (path, human-label) of the best available model artifact.

    PyTorch is placed above ONNX because onnxruntime-gpu needs a specific cuDNN/CUDA
    version that may be absent; the plain .pt always loads.
    """
    candidates = [
        (MODELS / "best.engine", "TensorRT (GPU)"),
        (MODELS / "best.pt",     "PyTorch"),
        (MODELS / "best_openvino_model", "OpenVINO (CPU)"),
        (MODELS / "best.onnx",   "ONNX Runtime"),
    ]
    for path, label in candidates:
        if path.exists():
            return str(path), label
    print("No fine-tuned weights found in models/ — falling back to COCO yolov8n.pt.")
    return "yolov8n.pt", "PyTorch (COCO fallback)"


def _iou_contain(person: np.ndarray, item: np.ndarray) -> float:
    """Overlap of `item` with `person` as a fraction of the item's own area.

    Better than plain IoU for associating a small PPE box (hardhat) with the larger
    person box that contains it: returns ~1.0 when the item sits inside the person.
    Boxes are xyxy.
    """
    ix1, iy1 = max(person[0], item[0]), max(person[1], item[1])
    ix2, iy2 = min(person[2], item[2]), min(person[3], item[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    item_area = max(1e-6, (item[2] - item[0]) * (item[3] - item[1]))
    return inter / item_area


class Detector:
    """Ultralytics YOLO wrapper + PPE compliance / tracking logic."""

    def __init__(self, weights: str | None = None):
        from ultralytics import YOLO

        self.weights, self.backend = (weights, "custom") if weights else _resolve_weights()
        self.model = YOLO(self.weights)
        self.names = self.model.names  # {id: name}
        print(f"Loaded model: {self.weights}  [{self.backend}]")

    # ---- inference ----
    def predict(self, image: np.ndarray, conf: float = 0.35,
                classes: list[int] | None = None, imgsz: int = 640):
        """Run detection on a single RGB image; returns the Ultralytics Result."""
        return self.model.predict(
            image, conf=conf, classes=classes, imgsz=imgsz, verbose=False
        )[0]

    def track(self, image: np.ndarray, conf: float = 0.35,
              classes: list[int] | None = None, imgsz: int = 640):
        """Detection + ByteTrack IDs for sequential frames (webcam/video).

        Falls back to a plain predict() if tracking is unavailable (e.g. missing `lap`).
        """
        try:
            return self.model.track(
                image, conf=conf, classes=classes, imgsz=imgsz,
                persist=True, tracker="bytetrack.yaml", verbose=False,
            )[0]
        except Exception as e:  # pragma: no cover - environment dependent
            print(f"track() unavailable ({type(e).__name__}: {e}); using predict().")
            return self.predict(image, conf=conf, classes=classes, imgsz=imgsz)

    def annotate(self, result) -> np.ndarray:
        """Return the image with boxes/labels (and track IDs if present) drawn (RGB)."""
        return result.plot()[:, :, ::-1]  # plot() is BGR -> RGB for Gradio

    # ---- per-worker association ----
    def assign_ppe_to_workers(self, result) -> list[dict]:
        """Map tracked Person boxes to the PPE violations that overlap them.

        Returns [{id, missing:[names], compliant:bool}]. Heuristic and fully guarded:
        any failure yields [] so callers fall back to frame-level counts.
        """
        try:
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                return []
            xyxy = boxes.xyxy.cpu().numpy()
            cls = [self.names[int(c)] for c in boxes.cls.tolist()]
            ids = [int(i) for i in boxes.id.tolist()]

            persons = [(ids[i], xyxy[i]) for i, n in enumerate(cls) if n == "Person"]
            neg_items = [(cls[i], xyxy[i]) for i, n in enumerate(cls) if n in NEGATIVE]

            workers = []
            for pid, pbox in persons:
                missing = []
                for name, ibox in neg_items:
                    if _iou_contain(pbox, ibox) > 0.5 and name not in missing:
                        missing.append(name)
                workers.append({"id": pid, "missing": missing, "compliant": not missing})
            return workers
        except Exception as e:  # pragma: no cover
            print(f"assign_ppe_to_workers failed ({type(e).__name__}: {e}).")
            return []

    # ---- structured report ----
    def compliance_report(self, result, workers: list[dict] | None = None) -> dict:
        """Structured safety report consumed by the app (banner/score/voice/log/charts)."""
        counts: dict[str, int] = {}
        for c in result.boxes.cls.tolist():
            name = self.names[int(c)]
            counts[name] = counts.get(name, 0) + 1

        persons = counts.get("Person", 0)
        missing = sum(counts.get(n, 0) for n in NEGATIVE)
        present = sum(counts.get(n, 0) for n in POSITIVE)
        violations = [(n, counts[n]) for n in VIOLATION_PRIORITY if counts.get(n)]

        # Status + score.
        if not counts:
            status = "empty"
        elif missing > 0:
            status = "hazard"
        else:
            status = "safe"

        if workers:  # per-worker score when tracking is active
            total = len(workers)
            compliant = sum(1 for w in workers if w["compliant"])
            safety_score = round(100 * compliant / total) if total else 100
        elif present + missing == 0:
            safety_score = 100 if status != "empty" else 0
        else:
            safety_score = round(100 * present / (present + missing))

        # Top violation -> which voice clip to play.
        top_violation = violations[0][0] if violations else None
        audio_key = VIOLATION_AUDIO.get(top_violation, "hazard") if status == "hazard" else None

        # Markdown summary.
        if status == "empty":
            summary_md = "No objects detected."
        else:
            lines = [f"**Detections:** {sum(counts.values())} objects"]
            if persons:
                lines.append(f"- Persons: {persons}")
            for n in ("Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest", "Mask", "NO-Mask"):
                if counts.get(n):
                    lines.append(f"- {n}: {counts[n]}")
            if status == "hazard":
                lines.append(f"\n### ⚠️ NON-COMPLIANT — {missing} PPE violation(s)")
            else:
                lines.append("\n### ✅ COMPLIANT — required PPE present")
            summary_md = "\n".join(lines)

        return {
            "counts": counts,
            "persons": persons,
            "violations": violations,
            "missing": missing,
            "present": present,
            "status": status,
            "safety_score": safety_score,
            "audio_key": audio_key,
            "workers": workers or [],
            "summary_md": summary_md,
        }

    # ---- backward-compatible string helper ----
    def compliance_summary(self, result) -> str:
        return self.compliance_report(result)["summary_md"]
