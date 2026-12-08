"""Plotly figure builders. Each returns None when there is no data so pages can show a message."""
from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .. import analytics

_LAYOUT = dict(margin=dict(l=10, r=10, t=40, b=10), height=320)


def vehicle_trend(samples: pd.DataFrame, freq: str = "10min") -> Optional[go.Figure]:
    df = analytics.vehicle_trend(samples, freq)
    if df.empty:
        return None
    fig = px.line(df, x="time", y=["mean_count", "max_count"], title="Vehicles in view over time (samples)",
                  labels={"value": "vehicles", "time": "time", "variable": ""})
    fig.update_layout(**_LAYOUT)
    return fig


def category_bar(alerts: pd.DataFrame) -> Optional[go.Figure]:
    df = analytics.category_distribution(alerts)
    if df.empty:
        return None
    fig = px.bar(df, x="category_label", y="count", title="Anomaly candidates by category",
                 labels={"category_label": "", "count": "events"})
    fig.update_layout(**_LAYOUT)
    return fig


def severity_donut(alerts: pd.DataFrame) -> Optional[go.Figure]:
    df = analytics.severity_distribution(alerts)
    if df.empty:
        return None
    fig = px.pie(df, names="severity", values="count", hole=0.5, title="Severity distribution")
    fig.update_layout(**_LAYOUT)
    return fig


def status_donut(alerts: pd.DataFrame) -> Optional[go.Figure]:
    df = analytics.status_distribution_alerts(alerts)
    if df.empty:
        return None
    fig = px.pie(df, names="status", values="count", hole=0.5, title="Alert workflow status")
    fig.update_layout(**_LAYOUT)
    return fig


def alerts_timeline(alerts: pd.DataFrame, freq: str = "1h") -> Optional[go.Figure]:
    df = analytics.alerts_timeline(alerts, freq)
    if df.empty:
        return None
    fig = px.bar(df, x="time", y="count", color="category_label", title="Event trend",
                 labels={"count": "events", "time": "time", "category_label": ""})
    fig.update_layout(**_LAYOUT)
    return fig


def traffic_status_bar(samples: pd.DataFrame) -> Optional[go.Figure]:
    df = analytics.traffic_status_distribution(samples)
    if df.empty:
        return None
    fig = px.bar(df, x="traffic_status", y="count", title="Traffic status (share of samples)",
                 labels={"traffic_status": "", "count": "samples"})
    fig.update_layout(**_LAYOUT)
    return fig


def hourly_profile(samples: pd.DataFrame) -> Optional[go.Figure]:
    df = analytics.hourly_profile(samples)
    if df.empty:
        return None
    fig = px.bar(df, x="hour", y="mean_count", title="Average vehicles in view by hour of day",
                 labels={"mean_count": "mean vehicles", "hour": "hour"})
    fig.update_layout(**_LAYOUT)
    return fig


def perf_breakdown(run: pd.Series) -> Optional[go.Figure]:
    df = analytics.perf_stage_breakdown(run)
    if df.empty:
        return None
    fig = px.bar(df, x="stage", y="mean_ms", title="Measured mean time per pipeline stage (ms/frame)",
                 labels={"mean_ms": "ms per frame", "stage": ""})
    fig.update_layout(**_LAYOUT)
    return fig
