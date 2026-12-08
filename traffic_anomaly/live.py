"""Live Monitoring page: real video/camera processing and simulated demo mode."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from ..constants import CATEGORY_LABELS, REVIEW_NOTICE
from ..detector import DetectorUnavailableError, ModelNotFoundError, YoloDetector, check_model_status
from ..pipeline import DemoRunner, VideoRunner
from ..sources import SourceError, save_upload
from . import styles
from .compat import get_config, get_db, show_df


def _get_detector(cfg):
    """Load YOLO once per (weights, tracker, device, imgsz) and reuse across Streamlit reruns."""
    key = (cfg.model.weights_path, cfg.model.tracker, cfg.model.device, cfg.model.image_size)
    cached = st.session_state.get("detector")
    if cached is not None and st.session_state.get("detector_key") == key:
        cached.cfg = cfg.model  # pick up changed confidence / IoU without reloading
        return cached
    with st.spinner("Loading YOLO model..."):
        det = YoloDetector(cfg.model)
    st.session_state["detector"], st.session_state["detector_key"] = det, key
    return det


def render() -> None:
    cfg, db = get_config(), get_db()
    styles.hero("Live Monitoring", "Process an uploaded MP4, a webcam or a camera stream locally.")
    styles.note(REVIEW_NOTICE)

    mode = st.radio("Mode", ["Real video processing (YOLOv8 + tracking)", "Demo mode (SIMULATED, no AI)"],
                    horizontal=True)
    demo = mode.startswith("Demo")

    override_path = None
    if demo:
        st.warning("Demo mode plays a scripted synthetic scene. Boxes, IDs and events are SIMULATED. "
                   "They exercise the rule engine but are not AI detections. Rows are tagged SIMULATED_DEMO.")
    else:
        status = check_model_status(cfg)
        if status["ready"]:
            st.success(f"Model ready: {Path(status['weights_path']).name} (ultralytics {status['ultralytics_version']})")
        else:
            problems = []
            if not status["weights_found"]:
                problems.append(f"weights not found at `{status['weights_path']}` (run `python scripts/download_model.py`)")
            if not status["ultralytics_installed"]:
                problems.append("`ultralytics` is not installed (run `pip install -r requirements.txt`)")
            st.error("Real processing is not available yet: " + "; ".join(problems) + ". Demo mode still works.")

        src = cfg.source
        src_type = st.radio("Source", ["Upload MP4", "Video path", "Camera", "Stream URL"], horizontal=True,
                            index={"video_file": 1, "camera": 2, "stream_url": 3}.get(src.type, 0))
        run_cfg = cfg.copy()
        if src_type == "Upload MP4":
            run_cfg.source.type = "video_file"
            up = st.file_uploader("Traffic video", type=[e.strip(".") for e in (".mp4", ".avi", ".mov", ".mkv")])
            if up is not None:
                try:
                    saved = save_upload(up.getvalue(), up.name, cfg.resolve(cfg.storage.upload_dir),
                                        cfg.storage.max_upload_mb)
                    override_path = str(saved)
                    st.caption(f"Saved to {saved}")
                except SourceError as exc:
                    st.error(str(exc))
        elif src_type == "Video path":
            run_cfg.source.type = "video_file"
            override_path = st.text_input("Path to a local video file", value=src.video_path)
        elif src_type == "Camera":
            run_cfg.source.type = "camera"
            run_cfg.source.camera_index = int(st.number_input("Camera index", 0, 20, int(src.camera_index)))
        else:
            run_cfg.source.type = "stream_url"
            run_cfg.source.stream_url = st.text_input("Stream URL (rtsp/http/https)", value=src.stream_url)
        max_s = st.number_input("Stop after N seconds of video (0 = whole video)", 0, 36000, 0)

    b1, b2 = st.columns(2)
    start = b1.button("Start", type="primary")
    b2.button("Stop")  # clicking triggers a rerun, which halts any running loop below

    frame_ph = st.empty()
    k1, k2, k3, k4 = st.columns(4)
    m_fps, m_veh, m_status, m_alerts = k1.empty(), k2.empty(), k3.empty(), k4.empty()
    progress = st.progress(0.0)
    events_ph = st.empty()

    if start:
        errors = cfg.validate()
        if errors:
            st.error("Configuration problems: " + "; ".join(errors))
            return
        try:
            if demo:
                runner = DemoRunner(cfg, db)
            else:
                detector = _get_detector(cfg)
                runner = VideoRunner(run_cfg, db, detector, override_path=override_path or None,
                                     max_seconds=float(max_s) or None)
        except (SourceError, ModelNotFoundError, DetectorUnavailableError) as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # unexpected - show it rather than crash the page
            st.error(f"Could not start: {type(exc).__name__}: {exc}")
            return

        recent_rows = []
        total = max(1, runner.total_frames)
        try:
            for i, res in enumerate(runner.frames()):
                frame_ph.image(res.frame_rgb)
                if i % 3 == 0:
                    m_fps.metric("Processing FPS (measured)" if not demo else "FPS", "n/a (simulated)" if demo else f"{res.fps:.1f}")
                    m_veh.metric("Vehicles in view", res.vehicle_count)
                    m_status.metric("Traffic status", res.traffic_status)
                    m_alerts.metric("Candidates this run", len(runner.pipeline.events_emitted))
                    if runner.total_frames:
                        progress.progress(min(1.0, (i + 1) / total))
                for ev in res.events:
                    recent_rows.insert(0, {"video_time_s": ev.video_time_s, "category": CATEGORY_LABELS[ev.category],
                                           "severity": ev.severity, "track": ev.track_id, "message": ev.message})
                    events_ph.dataframe(pd.DataFrame(recent_rows[:15]), hide_index=True)
                st.session_state["last_tracks"] = runner.pipeline.last_track_snapshot
        except SourceError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Processing stopped: {type(exc).__name__}: {exc}")
        finally:
            summary = runner.close()
            st.session_state["last_run_summary"] = {"demo": demo, **summary}

    summary = st.session_state.get("last_run_summary")
    if summary:
        st.subheader("Last run summary")
        if summary.get("demo"):
            st.caption("Simulated run: timing numbers are not AI performance and are not stored.")
        else:
            st.caption("MEASURED on this machine (first 5 frames excluded as warm-up). Stored under Analytics.")
        show_df(pd.DataFrame([summary]).T.rename(columns={0: "value"}))
