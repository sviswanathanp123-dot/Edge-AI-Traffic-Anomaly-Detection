"""Anomaly Detection page: how the rules work, current thresholds, latest candidates and track motion."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import analytics
from ..constants import CAT_CONGESTION, CAT_STOPPED, CAT_WRONG_WAY, CATEGORY_LABELS, DATA_SOURCE_LABELS, REVIEW_NOTICE
from . import styles
from .compat import get_config, get_db, show_df, source_filter


def render() -> None:
    cfg, db = get_config(), get_db()
    r = cfg.rules
    sources = source_filter()
    styles.hero("Anomaly Detection", "Interpretable, configurable rules on top of vehicle tracks.")
    styles.note(REVIEW_NOTICE)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### Stopped vehicle")
        st.write(f"Enabled: **{r.stopped_enabled}**")
        st.write(f"A tracked vehicle that stays within **{r.stationary_move_ratio:.2f} x its own size** for "
                 f"**{r.stationary_seconds:.0f} s**.")
    with c2:
        st.markdown("#### Wrong-way movement")
        st.write(f"Enabled: **{r.wrong_way_enabled}** | expected: **{r.expected_direction}**")
        st.write(f"A track whose motion deviates **>= {r.wrong_way_angle_deg:.0f} deg** from the expected direction "
                 f"over **{r.wrong_way_window_s:.1f} s**, sustained **{r.wrong_way_sustained_s:.1f} s**, "
                 f"moving at least {r.wrong_way_min_displacement_ratio:.0%} of the frame width.")
    with c3:
        st.markdown("#### High traffic density")
        st.write(f"Enabled: **{r.congestion_enabled}**")
        st.write(f"**>= {r.density_threshold}** vehicles in view for **{r.congestion_sustained_s:.0f} s**.")
    st.caption(f"Duplicate suppression: the same category + track is not re-alerted within {r.cooldown_s:.0f} s of "
               "video time. Change thresholds on the Settings page.")
    st.info("Collision detection is NOT implemented. It would need a validated method and labelled test data.")

    st.subheader("Latest candidates by category")
    alerts = db.list_alerts(data_sources=sources)
    tabs = st.tabs([CATEGORY_LABELS[c] for c in (CAT_STOPPED, CAT_WRONG_WAY, CAT_CONGESTION)])
    for tab, cat in zip(tabs, (CAT_STOPPED, CAT_WRONG_WAY, CAT_CONGESTION)):
        with tab:
            sub = alerts[alerts["category"] == cat] if not alerts.empty else alerts
            if sub.empty:
                st.info("No candidates of this type in the selected data.")
            else:
                view = sub.head(20).copy()
                view["source"] = view["data_source"].map(DATA_SOURCE_LABELS)
                show_df(view[["id", "created_at", "video_time_s", "severity", "status", "track_id", "source", "message"]],
                        hide_index=True)

    st.subheader("Track motion from the most recent run")
    tracks = st.session_state.get("last_tracks")
    if not tracks:
        st.info("Run Live Monitoring first. Per-track speed, heading and rule timers will appear here.")
    else:
        st.caption("Speed is in pixels per second of video (not km/h: no camera calibration). "
                   "Heading: 0 = right, 90 = down (image coordinates).")
        show_df(pd.DataFrame(tracks), hide_index=True)
