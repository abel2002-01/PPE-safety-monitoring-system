"""Download the Construction Site Safety (PPE) dataset from Roboflow.

Usage:
    set ROBOFLOW_API_KEY=xxxx        (Windows)   /   export ROBOFLOW_API_KEY=xxxx
    python src/get_data.py

This pulls the dataset in YOLOv8 format into ``data/PPE`` and prints the per-class
image/instance distribution so it can be documented in the report.

If you prefer to download manually from Roboflow Universe, just unzip the YOLOv8
export into ``data/PPE`` (so that ``data/PPE/train/images`` etc. exist) and run
``python src/get_data.py --stats-only``.
"""
from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "PPE"

# Default Roboflow Universe project (override via flags if it changes/relocates).
DEFAULT_WORKSPACE = "roboflow-universe-projects"
DEFAULT_PROJECT = "construction-site-safety"
DEFAULT_VERSION = 30


def download(workspace: str, project: str, version: int) -> None:
    from roboflow import Roboflow  # imported lazily so --stats-only needs no install

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit(
            "ROBOFLOW_API_KEY is not set. Get a free key at roboflow.com "
            "(Settings -> API) and set it before running."
        )
    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    print(f"Downloading {workspace}/{project} v{version} (YOLOv8) -> {DATA_DIR} ...")
    proj.version(version).download("yolov8", location=str(DATA_DIR))
    print("Done.")


def class_distribution() -> None:
    """Print images-per-split and instances-per-class from the YOLO label files."""
    import yaml

    yaml_path = DATA_DIR / "data.yaml"
    names = None
    if yaml_path.exists():
        with open(yaml_path) as f:
            names = yaml.safe_load(f).get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]

    print("\n=== Dataset distribution ===")
    grand = Counter()
    for split in ("train", "valid", "test"):
        img_dir = DATA_DIR / split / "images"
        lbl_dir = DATA_DIR / split / "labels"
        if not img_dir.exists():
            continue
        n_images = len(list(img_dir.glob("*.*")))
        counter: Counter = Counter()
        for lbl in lbl_dir.glob("*.txt"):
            for line in lbl.read_text().splitlines():
                if line.strip():
                    counter[int(line.split()[0])] += 1
        grand.update(counter)
        print(f"\n[{split}] {n_images} images")
        for cid in sorted(counter):
            label = names[cid] if names and cid < len(names) else str(cid)
            print(f"   {cid:>2} {label:<16} {counter[cid]:>6} instances")

    print("\n[ALL SPLITS] instances per class:")
    for cid in sorted(grand):
        label = names[cid] if names and cid < len(names) else str(cid)
        print(f"   {cid:>2} {label:<16} {grand[cid]:>6}")
    print("\nTip: paste this table / a bar chart of it into the report's Data section.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    ap.add_argument("--version", type=int, default=DEFAULT_VERSION)
    ap.add_argument("--stats-only", action="store_true",
                    help="Skip download; just print distribution of existing data/PPE.")
    args = ap.parse_args()

    if not args.stats_only:
        download(args.workspace, args.project, args.version)
    class_distribution()


if __name__ == "__main__":
    main()
