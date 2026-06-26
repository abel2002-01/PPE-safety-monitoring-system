"""Build a PPE-focused dataset by keeping only well-populated safety classes.

The raw Roboflow export has 25 classes, but ~15 are sparse vehicle/equipment classes
(1-122 instances) that hurt mean mAP and are irrelevant to PPE compliance. This script
keeps the 10 safety-relevant classes, remaps their label IDs to a contiguous 0..9, and
writes a clean dataset to data/PPE_clean (images hard-linked/copied, labels rewritten).

Images whose every box was dropped become valid "background" frames (kept).

Usage:
    python src/clean_data.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "PPE"
DST = ROOT / "data" / "PPE_clean"

# Safety/PPE classes to keep (new IDs assigned in this order).
KEEP = [
    "Hardhat", "NO-Hardhat", "Mask", "NO-Mask",
    "Safety Vest", "NO-Safety Vest", "Person", "Safety Cone",
    "Gloves", "Ladder",
]


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        import os
        os.link(src, dst)          # hard link (instant, no extra disk) on NTFS
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    src_names = yaml.safe_load(open(SRC / "data.yaml"))["names"]
    if isinstance(src_names, dict):
        src_names = [src_names[k] for k in sorted(src_names)]
    name_to_old = {n: i for i, n in enumerate(src_names)}

    missing = [n for n in KEEP if n not in name_to_old]
    if missing:
        raise SystemExit(f"KEEP classes not in dataset: {missing}")

    # old class id -> new class id
    remap = {name_to_old[n]: new for new, n in enumerate(KEEP)}

    kept_boxes = dropped_boxes = imgs = 0
    for split in ("train", "valid", "test"):
        img_dir = SRC / split / "images"
        lbl_dir = SRC / split / "labels"
        if not img_dir.exists():
            continue
        for img in img_dir.glob("*.*"):
            _link_or_copy(img, DST / split / "images" / img.name)
            imgs += 1
            lbl = lbl_dir / f"{img.stem}.txt"
            out_lines = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    old = int(parts[0])
                    if old in remap:
                        out_lines.append(" ".join([str(remap[old])] + parts[1:]))
                        kept_boxes += 1
                    else:
                        dropped_boxes += 1
            out_lbl = DST / split / "labels" / f"{img.stem}.txt"
            out_lbl.parent.mkdir(parents=True, exist_ok=True)
            out_lbl.write_text("\n".join(out_lines))

    data_yaml = {
        "path": str(DST).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(KEEP),
        "names": {i: n for i, n in enumerate(KEEP)},
    }
    with open(DST / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print(f"Clean dataset -> {DST}")
    print(f"Images: {imgs} | kept boxes: {kept_boxes} | dropped boxes: {dropped_boxes}")
    print(f"Classes ({len(KEEP)}): {KEEP}")


if __name__ == "__main__":
    main()
