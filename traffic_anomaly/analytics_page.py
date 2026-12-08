"""Analytics page: counts, distributions, trends and MEASURED performance."""
from __future__ import annotations

import streamlit as st

from .. import analytics
from ..constants import DATA_SOURCE_LABELS, SRC_REAL
from . import charts, styles
from .compat import get_db, show_df, show_plotly, source_filter


def _plot(fig, key, empty="No data yet."):
    if fig is None:
        st.info(empty)
    else:
        show_plotly(fig, key=key)


def render() -> None:
    db = get_db()
    sources = source_filter()
    styles.hero("Analytics", "Vehicle counts, anomaly distributions, event trends and measured performance.")
    alerts = db.list_alerts(data_sources=sources)
    samples = db.list_traffic_samples(data_sources=sources)

    t1, t2, t3 = st.tabs(["Traffic", "Anomalies", "Measured performance"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            _plot(charts.vehicle_trend(samples), "an_trend")
        with c2:
            _plot(charts.traffic_status_bar(samples), "an_status")
        _plot(charts.hourly_profile(samples), "an_hourly")
        st.caption("Counts are vehicles visible in a frame at sample time. Cumulative 'unique tracked' values depend "
                   "on tracker ID stability and can over-count when a track is lost and re-created.")
    with t2:
        c1, c2, c3 = st.columns(3)
        with c1:
            _plot(charts.category_bar(alerts), "an_cat")
        with c2:
            _plot(charts.severity_donut(alerts), "an_sev")
        with c3:
            _plot(charts.status_donut(alerts), "an_stat")
        _plot(charts.alerts_timeline(alerts), "an_timeline")
    with t3:
        st.info("Only numbers measured by this application on this machine are shown. Nothing here is estimated, "
                "and simulated demo runs are never stored as performance.")
        perf = db.list_perf_runs(data_sources=[SRC_REAL])
        if perf.empty:
            st.warning("No measured runs yet. Process a real video in Live Monitoring, or run "
                       "`python scripts/benchmark.py --video <file>`. See docs/PERFORMANCE_MEASUREMENT.md.")
        else:
            cols = ["id", "created_at", "source_name", "model_name", "device", "frames_processed", "processing_fps",
                    "end_to_end_fps", "mean_total_ms", "median_total_ms", "p95_total_ms", "notes"]
            show_df(perf[cols], hide_index=True)
            pick = st.selectbox("Run", list(perf["id"]))
            run = perf[perf["id"] == pick].iloc[0]
            _plot(charts.perf_breakdown(run), "an_perf")
            st.caption("processing_fps = 1000 / mean per-frame pipeline time (excludes video decoding and UI drawing). "
                       "end_to_end_fps = frames per wall-clock second including decoding and UI. First 5 frames excluded.")
        st.markdown("**Detection accuracy: not measured.** Computing precision/recall needs ground-truth labels for "
                    "your test videos. See docs/PERFORMANCE_MEASUREMENT.md for how to do this honestly.")
