"""Dashboard page."""
from __future__ import annotations

import streamlit as st

from .. import analytics
from ..constants import CATEGORY_LABELS, DATA_SOURCE_LABELS, REVIEW_NOTICE, SRC_DEMO, SRC_REAL
from ..demo import seed_demo_history
from . import charts, styles
from .compat import get_config, get_db, show_df, show_plotly, source_filter


def render() -> None:
    cfg, db = get_config(), get_db()
    sources = source_filter()
    styles.hero("Traffic Operations Dashboard",
                "Edge-AI traffic anomaly candidates from local video analysis. All processing stays on this machine.")
    styles.note(REVIEW_NOTICE)

    alerts = db.list_alerts(data_sources=sources)
    samples = db.list_traffic_samples(data_sources=sources)

    n_real = len(db.list_alerts(data_sources=[SRC_REAL])) + len(db.list_traffic_samples(data_sources=[SRC_REAL]))
    n_demo = len(db.list_alerts(data_sources=[SRC_DEMO])) + len(db.list_traffic_samples(data_sources=[SRC_DEMO]))
    if n_demo and not n_real:
        st.warning("Everything shown is **SIMULATED DEMO data**. No real video has been analysed yet. "
                   "Use Live Monitoring > Real video processing to produce real results.")
    elif n_demo and SRC_DEMO in sources:
        st.info("Simulated demo rows are included in these views (see the Source column). "
                "Use the sidebar filter 'Real AI only' to hide them.")

    k = analytics.kpi_summary(alerts, samples)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(styles.card("Vehicles in view (latest sample)",
                            "-" if k["vehicle_count"] is None else str(k["vehicle_count"]),
                            "unique tracked: " + ("-" if k["unique_vehicles"] is None else str(k["unique_vehicles"]))),
                unsafe_allow_html=True)
    c2.markdown(styles.card("Active alerts", str(k["active_alerts"]), f"{k['new_alerts']} not yet acknowledged"),
                unsafe_allow_html=True)
    c3.markdown(styles.card("Traffic status", k["traffic_status"] or "-", "rule-based, from vehicle count"),
                unsafe_allow_html=True)
    c4.markdown(styles.card("Events (last 24 h)", str(k["alerts_last_24h"]), f"{k['total_alerts']} in total"),
                unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([3, 2])
    with left:
        fig = charts.vehicle_trend(samples)
        if fig is None:
            st.info("No traffic samples yet. Run Demo mode or process a video in Live Monitoring.")
        else:
            show_plotly(fig, key="dash_trend")
    with right:
        fig = charts.category_bar(alerts)
        if fig is None:
            st.info("No events yet.")
        else:
            show_plotly(fig, key="dash_cat")

    st.subheader("Recent events")
    if alerts.empty:
        st.info("No events recorded yet.")
    else:
        recent = analytics.add_category_label(alerts.head(10))
        recent["source"] = recent["data_source"].map(DATA_SOURCE_LABELS)
        show_df(recent[["id", "created_at", "category_label", "severity", "status", "source", "message"]],
                hide_index=True)

    with st.expander("Demo data tools (simulated)"):
        st.caption("Seeds clearly labelled SIMULATED history so the dashboard and analytics have something to "
                   "show before real videos are processed. It is never counted as real AI output.")
        a, b = st.columns(2)
        if a.button("Seed simulated history (72 h)"):
            info = seed_demo_history(db, cfg.rules)
            st.success(f"Inserted {info['samples']} simulated samples and {info['alerts']} simulated alerts.")
            st.rerun()
        if b.button("Delete ALL simulated data"):
            removed = db.clear_demo_data()
            st.success(f"Removed simulated rows: {removed}")
            st.rerun()
