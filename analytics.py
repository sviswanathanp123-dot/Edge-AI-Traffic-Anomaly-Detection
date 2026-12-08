"""Pure-pandas analytics helpers (no Streamlit/Plotly imports, so they are unit-testable)."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from .constants import CATEGORY_LABELS, STATUS_ACK, STATUS_NEW


def _with_time(df: pd.DataFrame, col: str = "created_at") -> pd.DataFrame:
    out = df.copy()
    out[col] = pd.to_datetime(out[col], errors="coerce")
    return out.dropna(subset=[col])


def add_category_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["category_label"] = out["category"].map(CATEGORY_LABELS).fillna(out["category"])
    return out


def latest_traffic_state(samples: pd.DataFrame) -> Dict[str, Any]:
    if samples.empty:
        return {"vehicle_count": None, "traffic_status": None, "unique_vehicles": None, "sample_time": None}
    row = samples.sort_values(["created_at", "id"], ascending=False).iloc[0]
    return {
        "vehicle_count": int(row["vehicle_count"]),
        "traffic_status": row["traffic_status"],
        "unique_vehicles": None if pd.isna(row["unique_vehicles"]) else int(row["unique_vehicles"]),
        "sample_time": row["created_at"],
    }


def kpi_summary(alerts: pd.DataFrame, samples: pd.DataFrame, now: pd.Timestamp | None = None) -> Dict[str, Any]:
    now = now or pd.Timestamp.now()
    state = latest_traffic_state(samples)
    if alerts.empty:
        active = new = last_24h = 0
    else:
        a = _with_time(alerts)
        active = int(a["status"].isin([STATUS_NEW, STATUS_ACK]).sum())
        new = int((a["status"] == STATUS_NEW).sum())
        last_24h = int((a["created_at"] >= now - pd.Timedelta(hours=24)).sum())
    return {**state, "active_alerts": active, "new_alerts": new, "alerts_last_24h": last_24h,
            "total_alerts": int(len(alerts))}


def category_distribution(alerts: pd.DataFrame) -> pd.DataFrame:
    if alerts.empty:
        return pd.DataFrame(columns=["category_label", "count"])
    a = add_category_label(alerts)
    return a.groupby("category_label").size().reset_index(name="count").sort_values("count", ascending=False)


def severity_distribution(alerts: pd.DataFrame) -> pd.DataFrame:
    if alerts.empty:
        return pd.DataFrame(columns=["severity", "count"])
    return alerts.groupby("severity").size().reset_index(name="count")


def status_distribution_alerts(alerts: pd.DataFrame) -> pd.DataFrame:
    if alerts.empty:
        return pd.DataFrame(columns=["status", "count"])
    return alerts.groupby("status").size().reset_index(name="count")


def alerts_timeline(alerts: pd.DataFrame, freq: str = "1h") -> pd.DataFrame:
    """Alert counts per time bucket and category."""
    if alerts.empty:
        return pd.DataFrame(columns=["time", "category_label", "count"])
    a = add_category_label(_with_time(alerts))
    a["time"] = a["created_at"].dt.floor(freq)
    return a.groupby(["time", "category_label"]).size().reset_index(name="count")


def vehicle_trend(samples: pd.DataFrame, freq: str = "10min") -> pd.DataFrame:
    if samples.empty:
        return pd.DataFrame(columns=["time", "mean_count", "max_count"])
    s = _with_time(samples)
    s["time"] = s["created_at"].dt.floor(freq)
    g = s.groupby("time")["vehicle_count"].agg(mean_count="mean", max_count="max").reset_index()
    g["mean_count"] = g["mean_count"].round(2)
    return g


def traffic_status_distribution(samples: pd.DataFrame) -> pd.DataFrame:
    if samples.empty:
        return pd.DataFrame(columns=["traffic_status", "count"])
    return samples.groupby("traffic_status").size().reset_index(name="count")


def hourly_profile(samples: pd.DataFrame) -> pd.DataFrame:
    if samples.empty:
        return pd.DataFrame(columns=["hour", "mean_count"])
    s = _with_time(samples)
    s["hour"] = s["created_at"].dt.hour
    return s.groupby("hour")["vehicle_count"].mean().round(2).reset_index(name="mean_count")


PERF_STAGE_COLUMNS = {
    "mean_preprocess_ms": "Preprocess",
    "mean_detect_track_ms": "Detect + track",
    "mean_analysis_ms": "Rules / analysis",
    "mean_annotate_ms": "Annotate",
    "mean_storage_ms": "Storage",
}


def perf_stage_breakdown(run: pd.Series) -> pd.DataFrame:
    rows = [{"stage": label, "mean_ms": run[col]} for col, label in PERF_STAGE_COLUMNS.items()
            if col in run and pd.notna(run[col])]
    return pd.DataFrame(rows, columns=["stage", "mean_ms"])
