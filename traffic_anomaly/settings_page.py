"""Settings page: all configurable parameters with validation."""
from __future__ import annotations

import streamlit as st

from ..config import DIRECTIONS, IMAGE_SIZES, SOURCE_TYPES, TRACKERS, save_config, load_config
from ..constants import USER_CONFIG_PATH
from ..detector import DetectorUnavailableError, ModelNotFoundError, YoloDetector, check_model_status
from . import styles
from .compat import get_config, set_config


def render() -> None:
    cfg = get_config().copy()
    styles.hero("Settings", "Detection, rules, source, storage and optional MQTT. Saved to config/config.json.")

    with st.form("settings_form"):
        st.subheader("Model")
        m = cfg.model
        a, b, c = st.columns(3)
        m.weights_path = a.text_input("Weights path (.pt or exported .onnx)", m.weights_path)
        m.confidence = b.slider("Detection confidence", 0.05, 0.95, float(m.confidence), 0.01)
        m.iou = c.slider("NMS IoU threshold", 0.10, 0.95, float(m.iou), 0.01)
        a, b, c, d = st.columns(4)
        sizes = list(IMAGE_SIZES) if m.image_size in IMAGE_SIZES else list(IMAGE_SIZES) + [m.image_size]
        m.image_size = int(a.selectbox("Inference image size", sizes, index=sizes.index(m.image_size)))
        m.device = b.text_input("Device", m.device, help="'cpu' for a normal laptop; 'cuda:0' if you have an NVIDIA GPU")
        m.tracker = c.selectbox("Tracker", TRACKERS, index=TRACKERS.index(m.tracker))
        m.frame_stride = int(d.number_input("Process every Nth frame", 1, 30, int(m.frame_stride)))
        m.max_frame_width = int(st.number_input("Down-scale frames wider than (px)", 320, 3840, int(m.max_frame_width), 80))

        st.subheader("Rules")
        r = cfg.rules
        a, b, c = st.columns(3)
        with a:
            r.stopped_enabled = st.checkbox("Stopped-vehicle rule", r.stopped_enabled)
            r.stationary_seconds = st.number_input("Stationary duration (s)", 1.0, 600.0, float(r.stationary_seconds), 1.0)
            r.stationary_move_ratio = st.number_input("Max wander (x vehicle size)", 0.02, 1.0, float(r.stationary_move_ratio), 0.01)
        with b:
            r.wrong_way_enabled = st.checkbox("Wrong-way rule", r.wrong_way_enabled)
            r.expected_direction = st.selectbox("Expected lane direction", DIRECTIONS,
                                                index=DIRECTIONS.index(r.expected_direction),
                                                help="'any' disables the rule (two-way road)")
            r.custom_angle_deg = st.number_input("Custom angle (deg, 0=right, 90=down)", 0.0, 359.0, float(r.custom_angle_deg), 5.0)
            r.wrong_way_angle_deg = st.number_input("Wrong-way angle threshold (deg)", 30.0, 180.0, float(r.wrong_way_angle_deg), 5.0)
            r.wrong_way_window_s = st.number_input("Motion window (s)", 0.5, 30.0, float(r.wrong_way_window_s), 0.5)
            r.wrong_way_sustained_s = st.number_input("Sustained for (s)", 0.0, 30.0, float(r.wrong_way_sustained_s), 0.5)
            r.wrong_way_min_displacement_ratio = st.number_input("Min movement (fraction of frame width)", 0.01, 0.8, float(r.wrong_way_min_displacement_ratio), 0.01)
        with c:
            r.congestion_enabled = st.checkbox("High-density rule", r.congestion_enabled)
            r.density_threshold = int(st.number_input("Density threshold (vehicles)", 2, 500, int(r.density_threshold)))
            r.congestion_sustained_s = st.number_input("Sustained for (s) ", 0.0, 600.0, float(r.congestion_sustained_s), 1.0)
            r.moderate_density_ratio = st.number_input("Moderate status from (x threshold)", 0.05, 0.95, float(r.moderate_density_ratio), 0.05)
            r.cooldown_s = st.number_input("Duplicate-alert cooldown (s)", 0.0, 3600.0, float(r.cooldown_s), 5.0)

        st.subheader("Video source (defaults)")
        s = cfg.source
        a, b, c, d = st.columns(4)
        s.type = a.selectbox("Source type", SOURCE_TYPES, index=SOURCE_TYPES.index(s.type))
        s.video_path = b.text_input("Video file path", s.video_path)
        s.camera_index = int(c.number_input("Camera index", 0, 20, int(s.camera_index)))
        s.stream_url = d.text_input("Stream URL", s.stream_url, type="password",
                                    help="Stored in config/config.json. May contain credentials.")

        st.subheader("Storage and MQTT (optional)")
        t = cfg.storage
        a, b, c = st.columns(3)
        t.db_path = a.text_input("SQLite database path", t.db_path)
        t.save_snapshots = b.checkbox("Save annotated snapshot per event", t.save_snapshots)
        t.sample_interval_s = c.number_input("Traffic sample interval (s)", 0.2, 600.0, float(t.sample_interval_s), 0.2)
        q = cfg.mqtt
        a, b, c, d = st.columns(4)
        q.enabled = a.checkbox("Enable MQTT", q.enabled)
        q.host = b.text_input("Broker host", q.host)
        q.port = int(c.number_input("Port", 1, 65535, int(q.port)))
        q.topic = d.text_input("Topic", q.topic)
        q.simulate_if_unavailable = st.checkbox("If no broker: write to local outbox file (clearly marked not transmitted)",
                                                q.simulate_if_unavailable)
        saved = st.form_submit_button("Save settings", type="primary")

    if saved:
        problems = cfg.validate()
        if problems:
            st.error("Not saved. Fix these:\n\n" + "\n".join(f"- {p}" for p in problems))
        else:
            try:
                path = save_config(cfg)
                set_config(cfg)
                st.session_state.pop("detector", None)
                st.success(f"Saved to {path}")
            except OSError as exc:
                st.error(f"Could not write the settings file: {exc}")

    st.divider()
    c1, c2 = st.columns(2)
    if c1.button("Reset to defaults"):
        if USER_CONFIG_PATH.exists():
            USER_CONFIG_PATH.unlink()
        set_config(load_config())
        st.session_state.pop("detector", None)
        st.rerun()
    status = check_model_status(get_config())
    c2.write(f"Weights found: **{status['weights_found']}** | ultralytics installed: **{status['ultralytics_installed']}**")
    if c2.button("Test model load"):
        try:
            YoloDetector(get_config().model)
            st.success("Model loaded successfully.")
        except (ModelNotFoundError, DetectorUnavailableError) as exc:
            st.error(str(exc))
