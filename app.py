"""Streamlit entry point:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Edge-AI Traffic Anomaly Detection", page_icon=":vertical_traffic_light:",
                   layout="wide")

from traffic_anomaly.ui import (alerts_page, analytics_page, anomaly_page, dashboard, live,  # noqa: E402
                                settings_page, styles)
from traffic_anomaly.ui.compat import get_config, get_db  # noqa: E402
from traffic_anomaly.detector import check_model_status  # noqa: E402

PAGES = {
    "Dashboard": dashboard.render,
    "Live Monitoring": live.render,
    "Anomaly Detection": anomaly_page.render,
    "Alert Management": alerts_page.render,
    "Analytics": analytics_page.render,
    "Settings": settings_page.render,
}

styles.inject()
st.sidebar.title("Edge-AI Traffic")
page = st.sidebar.radio("Navigate", list(PAGES), key="nav_page")
st.sidebar.divider()
status = check_model_status(get_config())
st.sidebar.caption("Model: " + ("ready" if status["ready"] else "not ready (demo mode still works)"))
st.sidebar.caption(f"Database: {get_db().path.name}")
PAGES[page]()
