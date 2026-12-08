"""Alert Management page: filter, acknowledge, resolve, export."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path

import streamlit as st

from .. import analytics
from ..constants import (ALERT_STATUSES, CATEGORIES, CATEGORY_LABELS, DATA_SOURCE_LABELS, DATA_SOURCES, REVIEW_NOTICE,
                         SEVERITIES, STATUS_ACK, STATUS_NEW, STATUS_RESOLVED)
from ..db import alerts_to_csv_bytes, now_str
from . import styles
from .compat import edit_df, get_db


def render() -> None:
    db = get_db()
    styles.hero("Alert Management", "Review, acknowledge and resolve anomaly candidates; export the event record.")
    styles.note(REVIEW_NOTICE)

    with st.expander("Filters", expanded=True):
        f1, f2, f3 = st.columns(3)
        cats = f1.multiselect("Category", CATEGORIES, default=list(CATEGORIES), format_func=CATEGORY_LABELS.get)
        sevs = f2.multiselect("Severity", SEVERITIES, default=list(SEVERITIES))
        stats = f3.multiselect("Status", ALERT_STATUSES, default=[STATUS_NEW, STATUS_ACK])
        g1, g2, g3 = st.columns(3)
        srcs = g1.multiselect("Data source", DATA_SOURCES, default=list(DATA_SOURCES),
                              format_func=DATA_SOURCE_LABELS.get)
        d_from = g2.date_input("From", value=date.today() - timedelta(days=30))
        d_to = g3.date_input("To", value=date.today())
        search = st.text_input("Search message / note / source")

    df = db.list_alerts(categories=cats, severities=sevs, statuses=stats, data_sources=srcs,
                        start=datetime.combine(d_from, time.min), end=datetime.combine(d_to, time.max),
                        search=search or None)
    st.caption(f"{len(df)} event(s) match the filters.")

    if df.empty:
        st.info("No events match. Adjust filters, run Demo mode, or process a video.")
        return

    view = analytics.add_category_label(df)
    view["source"] = view["data_source"].map(DATA_SOURCE_LABELS)
    table = view[["id", "created_at", "category_label", "severity", "status", "track_id", "confidence", "source",
                  "message", "operator_note"]].copy()
    table.insert(0, "select", False)
    edited = edit_df(
        table, hide_index=True, key="alerts_editor",
        disabled=[c for c in table.columns if c != "select"],
        column_config={"select": st.column_config.CheckboxColumn("Select"),
                       "confidence": st.column_config.NumberColumn("Vehicle conf.", format="%.2f",
                                                                   help="Detector confidence for the vehicle, "
                                                                        "not the probability of an incident.")})
    selected = [int(i) for i in edited.loc[edited["select"], "id"]]

    note = st.text_input("Operator note (optional)")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Acknowledge selected", disabled=not selected):
        db.update_status(selected, STATUS_ACK, note)
        st.rerun()
    if b2.button("Resolve selected", disabled=not selected):
        db.update_status(selected, STATUS_RESOLVED, note)
        st.rerun()
    if b3.button("Re-open selected", disabled=not selected):
        db.update_status(selected, STATUS_NEW, note)
        st.rerun()
    b4.download_button("Export filtered CSV", alerts_to_csv_bytes(df),
                       file_name=f"traffic_events_{now_str().replace(':', '-').replace(' ', '_')}.csv",
                       mime="text/csv")

    st.subheader("Event details")
    pick = st.selectbox("Event ID", list(df["id"]))
    row = db.get_alert(int(pick))
    if row:
        st.write(f"**{CATEGORY_LABELS.get(row['category'], row['category'])}** | severity **{row['severity']}** | "
                 f"status **{row['status']}** | source **{DATA_SOURCE_LABELS.get(row['data_source'])}**")
        st.write(row["message"])
        st.json(row["details_json"] or "{}")
        snap = row.get("snapshot_path")
        if snap and Path(snap).is_file():
            st.image(snap, caption="Annotated frame at the time of the event")
