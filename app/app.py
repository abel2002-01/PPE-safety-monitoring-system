"""PPE Safety Monitor — real-time construction-safety monitoring system (Gradio).

More than a detector: it raises a **spoken-voice alarm** and a flashing **HAZARD/SAFE
banner** when PPE is missing, scores each scene with a live **Safety Score**, keeps a
**violation audit log** (downloadable CSV), shows **compliance analytics**, and uses
**ByteTrack** so alerts read "Worker #3 — no hardhat".

Three input modes (so the demo always works, even on a CPU Space):
  • Image upload   — single-frame analysis.
  • Webcam (live)  — real-time tracking + transition-gated voice alarm + FPS.
  • Video upload   — annotated MP4 out + session summary.

Backend auto-selected by src/detect.py (PyTorch GPU locally, OpenVINO CPU on Spaces).

Run locally:   python app/app.py
On HF Spaces:  app_file = app/app.py
"""
from __future__ import annotations

import csv
import itertools
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detect import Detector  # noqa: E402

DETECTOR = Detector()
CLASS_NAMES = [DETECTOR.names[i] for i in sorted(DETECTOR.names)]
EXAMPLES_DIR = ROOT / "assets" / "examples"
AUDIO_DIR = ROOT / "assets" / "audio"
AUDIT_COLS = ["Time", "Worker", "Violation"]


def _audio_path(key: str | None) -> str | None:
    if not key:
        return None
    for ext in (".wav", ".mp3"):
        p = AUDIO_DIR / f"{key}{ext}"
        if p.exists():
            return str(p)
    return None


_alarm_counter = itertools.count()


def _alarm(key: str | None) -> str | None:
    """Copy the alert clip to a uniquely-named temp file so the browser always replays it.

    Returning the same static path twice gets de-duplicated by the browser/Gradio (same
    URL → no replay), which is why a fresh filename is used for every trigger.
    """
    src = _audio_path(key)
    if not src:
        return None
    dst = Path(tempfile.gettempdir()) / f"ppe_alarm_{next(_alarm_counter)}{Path(src).suffix}"
    shutil.copyfile(src, dst)
    return str(dst)


def _selected_class_ids(selected: list[str] | None) -> list[int] | None:
    if not selected:
        return None
    name_to_id = {v: k for k, v in DETECTOR.names.items()}
    return [name_to_id[s] for s in selected if s in name_to_id]


# ---------- shared UI builders ----------
def _banner_html(status: str) -> str:
    text = {
        "hazard": "⚠️ HAZARD — PPE VIOLATION DETECTED",
        "safe": "✅ SAFE — ALL REQUIRED PPE PRESENT",
        "empty": "— NO WORKERS DETECTED —",
    }[status]
    return f'<div class="ppe-banner banner-{status}">{text}</div>'


def _score_html(score: int, status: str) -> str:
    cls = "score-good" if score >= 80 else "score-warn" if score >= 50 else "score-bad"
    if status == "empty":
        cls = "score-warn"
    return (f'<div class="score-box"><div class="num {cls}">{score}'
            f'<span style="font-size:18px">/100</span></div>'
            f'<div class="lbl">Safety Score</div></div>')


def _analytics_df(counts: dict) -> pd.DataFrame:
    if not counts:
        return pd.DataFrame({"class": ["(none)"], "count": [0]})
    items = sorted(counts.items(), key=lambda x: -x[1])
    return pd.DataFrame({"class": [k for k, _ in items], "count": [v for _, v in items]})


def _worker_lines(workers: list[dict]) -> str:
    if not workers:
        return ""
    lines = ["\n**Per-worker status:**"]
    for w in workers:
        if w["compliant"]:
            lines.append(f"- Worker #{w['id']}: ✅ compliant")
        else:
            miss = ", ".join(m.replace("NO-", "no ") for m in w["missing"])
            lines.append(f"- Worker #{w['id']}: ⚠️ {miss}")
    return "\n".join(lines)


def _new_audit_rows(report: dict, workers: list[dict]) -> list[list[str]]:
    """Build audit rows for a hazard event (per-worker if tracked, else frame-level)."""
    ts = datetime.now().strftime("%H:%M:%S")
    rows = []
    if workers:
        for w in workers:
            for m in w["missing"]:
                rows.append([ts, f"#{w['id']}", m])
    else:
        for vtype, cnt in report["violations"]:
            rows.append([ts, "—", f"{vtype} (x{cnt})"])
    return rows


# ---------- Image ----------
def process_image(image, conf, classes, audit):
    if image is None:
        empty = pd.DataFrame({"class": [], "count": []})
        return (None, _banner_html("empty"), _score_html(0, "empty"),
                "Upload an image to begin.", None, audit, _df_to_show(audit), empty)
    res = DETECTOR.predict(image, conf=conf, classes=_selected_class_ids(classes))
    report = DETECTOR.compliance_report(res)
    # Still image -> play the alarm once (no loop).
    audio = gr.update(value=_alarm(report["audio_key"]), loop=False)
    if report["status"] == "hazard":
        audit = audit + _new_audit_rows(report, [])
    return (DETECTOR.annotate(res), _banner_html(report["status"]),
            _score_html(report["safety_score"], report["status"]),
            report["summary_md"], audio, audit, _df_to_show(audit),
            _analytics_df(report["counts"]))


# ---------- Webcam (streaming, tracked) ----------
def process_stream(frame, conf, classes, audit, prev_status):
    if frame is None:
        return (None, gr.update(), gr.update(), "", gr.update(),
                audit, gr.update(), gr.update(), prev_status)
    t0 = time.perf_counter()
    res = DETECTOR.track(frame, conf=conf, classes=_selected_class_ids(classes))
    workers = DETECTOR.assign_ppe_to_workers(res)
    report = DETECTOR.compliance_report(res, workers=workers)
    fps = 1.0 / max(time.perf_counter() - t0, 1e-6)

    status = report["status"]
    summary = (f"**{fps:4.1f} FPS** · {DETECTOR.backend}\n\n"
               + report["summary_md"] + _worker_lines(workers))

    # Start the looping alarm on entry to hazard; stop it on return to safe; leave it
    # untouched (still looping) while the hazard persists across frames.
    if status == "hazard" and prev_status != "hazard":
        audio = gr.update(value=_alarm(report["audio_key"]), loop=True)
        audit = audit + _new_audit_rows(report, workers)
        audit_view = _df_to_show(audit)
    elif status != "hazard" and prev_status == "hazard":
        audio = gr.update(value=None)
        audit_view = gr.update()
    else:
        audio = gr.update()
        audit_view = gr.update()

    return (DETECTOR.annotate(res), _banner_html(status),
            _score_html(report["safety_score"], status), summary, audio,
            audit, audit_view, _analytics_df(report["counts"]), status)


# ---------- Video ----------
def process_video(video_path, conf, classes, audit, progress=gr.Progress()):
    if not video_path:
        return None, gr.update(), gr.update(), "", audit, gr.update(), gr.update()
    import cv2

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = str(Path(video_path).with_name("ppe_annotated.mp4"))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    ids = _selected_class_ids(classes)

    i, peak_missing, prev_status, agg_counts = 0, 0, "safe", {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = DETECTOR.track(frame[:, :, ::-1], conf=conf, classes=ids)  # BGR->RGB
        workers = DETECTOR.assign_ppe_to_workers(res)
        report = DETECTOR.compliance_report(res, workers=workers)
        for k, v in report["counts"].items():
            agg_counts[k] = agg_counts.get(k, 0) + v
        if report["status"] == "hazard" and prev_status != "hazard":
            audit = audit + _new_audit_rows(report, workers)
        prev_status = report["status"]
        peak_missing = max(peak_missing, report["missing"])
        writer.write(res.plot())  # BGR matches VideoWriter
        i += 1
        if total:
            progress(i / total, desc=f"Processing frame {i}/{total}")
    cap.release()
    writer.release()

    final_status = "hazard" if peak_missing else "safe"
    summary = (f"Processed **{i} frames**. Peak simultaneous violations: "
               f"**{peak_missing}**. Total violation events logged: "
               f"**{len(audit)}**.")
    return (out_path, _banner_html(final_status),
            _score_html(0 if peak_missing else 100, final_status), summary,
            audit, _df_to_show(audit), _analytics_df(agg_counts))


# ---------- audit helpers ----------
def _df_to_show(audit: list[list[str]]) -> pd.DataFrame:
    rows = list(reversed(audit))[:50]
    return pd.DataFrame(rows, columns=AUDIT_COLS)


def export_csv(audit):
    path = ROOT / "ppe_audit_report.csv"
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([AUDIT_COLS] + audit)
    return str(path)


def clear_audit():
    return [], pd.DataFrame([], columns=AUDIT_COLS)


THEME = gr.themes.Soft(primary_hue="orange", secondary_hue="amber")
HEADER = """
<div id="app-header">
<h1>🦺 PPE Safety Monitor</h1>
<p>Real-time construction-site PPE compliance — voice alarm · safety score · audit log ·
analytics · per-worker tracking. Powered by YOLOv8 + optimized inference.</p>
</div>
"""

CSS_PATH = str(Path(__file__).parent / "style.css")

with gr.Blocks(title="PPE Safety Monitor") as demo:
    gr.HTML(HEADER)

    # shared state
    audit_state = gr.State([])
    prev_status_state = gr.State("safe")

    # status row
    with gr.Row():
        banner = gr.HTML(_banner_html("empty"))
        score = gr.HTML(_score_html(0, "empty"))
    # Visible so the browser actually renders & autoplays it (hidden audio is often
    # suppressed). Plays siren + spoken warning when a violation is detected.
    # loop=True so the alarm keeps sounding for as long as the webcam scene stays
    # hazardous (stopped by setting value=None when it goes safe). The image tab
    # overrides loop=False to play once.
    voice = gr.Audio(label="🔊 Safety alarm", autoplay=True, loop=True, interactive=False)

    with gr.Row():
        conf = gr.Slider(0.05, 0.95, value=0.35, step=0.05, label="Confidence threshold")
        classes = gr.Dropdown(CLASS_NAMES, multiselect=True, label="Filter classes (empty = all)")

    with gr.Tabs():
        with gr.Tab("📸 Image"):
            with gr.Row():
                img_in = gr.Image(type="numpy", label="Input image")
                img_out = gr.Image(type="numpy", label="Detections")
            img_summary = gr.Markdown()
            img_btn = gr.Button("Analyze", variant="primary")
            if EXAMPLES_DIR.exists():
                ex = [str(p) for p in sorted(EXAMPLES_DIR.glob("*.jpg"))][:6]
                if ex:
                    gr.Examples(ex, inputs=img_in, label="Examples / failure cases")

        with gr.Tab("🎥 Webcam (real-time)"):
            with gr.Row():
                cam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Webcam")
                cam_out = gr.Image(type="numpy", label="Live detections")
            cam_summary = gr.Markdown()

        with gr.Tab("🎬 Video"):
            vid_in = gr.Video(label="Input video")
            vid_out = gr.Video(label="Annotated output")
            vid_summary = gr.Markdown()
            vid_btn = gr.Button("Process video", variant="primary")

    # analytics + audit
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📊 Detection analytics")
            analytics = gr.BarPlot(_analytics_df({}), x="class", y="count",
                                   title="Objects detected", height=260)
        with gr.Column():
            gr.Markdown("### 📋 Violation audit log")
            audit_table = gr.Dataframe(headers=AUDIT_COLS, value=pd.DataFrame([], columns=AUDIT_COLS),
                                       interactive=False, row_count=(5, "dynamic"))
            with gr.Row():
                csv_file = gr.File(label="Audit report (CSV)", visible=True)
                dl_btn = gr.Button("⬇️ Export audit CSV")
                clr_btn = gr.Button("🗑️ Clear log")

    gr.Markdown(
        f"Active backend: **{DETECTOR.backend}** · Model: `{Path(DETECTOR.weights).name}` · "
        f"Classes: {', '.join(CLASS_NAMES)}"
    )

    # wiring
    img_btn.click(
        process_image, [img_in, conf, classes, audit_state],
        [img_out, banner, score, img_summary, voice, audit_state, audit_table, analytics],
    )
    cam_in.stream(
        process_stream, [cam_in, conf, classes, audit_state, prev_status_state],
        [cam_out, banner, score, cam_summary, voice, audit_state, audit_table,
         analytics, prev_status_state],
        stream_every=0.12, show_progress="hidden",
    )
    vid_btn.click(
        process_video, [vid_in, conf, classes, audit_state],
        [vid_out, banner, score, vid_summary, audit_state, audit_table, analytics],
    )
    dl_btn.click(export_csv, [audit_state], [csv_file])
    clr_btn.click(clear_audit, None, [audit_state, audit_table])


if __name__ == "__main__":
    # `python app/app.py --share` -> public https://*.gradio.live link (temporary, ~72h,
    # tunnels to this machine). Omit for a local-only http://127.0.0.1:7860.
    share = "--share" in sys.argv
    demo.launch(theme=THEME, css_paths=[CSS_PATH], share=share)
