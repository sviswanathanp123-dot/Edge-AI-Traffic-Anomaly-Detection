"""SQLite storage for alerts, traffic samples and measured performance runs."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import pandas as pd

from .constants import (
    ALERT_STATUSES,
    DATA_SOURCES,
    SRC_DEMO,
    STATUS_ACK,
    STATUS_NEW,
    STATUS_RESOLVED,
)
from .models import AnomalyEvent

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL,
    video_time_s    REAL,
    category        TEXT NOT NULL,
    severity        TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'New',
    track_id        INTEGER,
    confidence      REAL,
    message         TEXT NOT NULL,
    details_json    TEXT,
    data_source     TEXT NOT NULL,
    source_name     TEXT,
    snapshot_path   TEXT,
    acknowledged_at TEXT,
    resolved_at     TEXT,
    operator_note   TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_at);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);

CREATE TABLE IF NOT EXISTS traffic_samples (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL,
    video_time_s    REAL,
    vehicle_count   INTEGER NOT NULL,
    unique_vehicles INTEGER,
    traffic_status  TEXT NOT NULL,
    data_source     TEXT NOT NULL,
    source_name     TEXT
);
CREATE INDEX IF NOT EXISTS idx_samples_created ON traffic_samples(created_at);

CREATE TABLE IF NOT EXISTS perf_runs (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at              TEXT NOT NULL,
    data_source             TEXT NOT NULL,
    source_name             TEXT,
    model_name              TEXT,
    device                  TEXT,
    frames_processed        INTEGER,
    warmup_frames_excluded  INTEGER,
    wall_seconds            REAL,
    processing_fps          REAL,
    end_to_end_fps          REAL,
    mean_total_ms           REAL,
    median_total_ms         REAL,
    p95_total_ms            REAL,
    mean_preprocess_ms      REAL,
    mean_detect_track_ms    REAL,
    mean_analysis_ms        REAL,
    mean_annotate_ms        REAL,
    mean_storage_ms         REAL,
    notes                   TEXT
);
"""

SCHEMA_VERSION = 1


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt_dt(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value)


def _check_source(data_source: str) -> None:
    if data_source not in DATA_SOURCES:
        raise ValueError(f"data_source must be one of {DATA_SOURCES}, got {data_source!r}")


class EventDatabase:
    """Thin, dependency-free wrapper. A new connection is opened per call (safe with Streamlit reruns)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    # ---- infrastructure ---------------------------------------------------
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.path), timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create tables if missing. Safe to call repeatedly."""
        with self._conn() as c:
            c.executescript(SCHEMA)
            c.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        try:
            with self._conn() as c:
                c.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass  # WAL is an optimisation only

    def table_names(self) -> List[str]:
        with self._conn() as c:
            rows = c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
        return sorted(r["name"] for r in rows)

    # ---- alerts -----------------------------------------------------------
    def add_alert(
        self,
        event: AnomalyEvent,
        source_name: str = "",
        snapshot_path: Optional[str] = None,
        created_at: Any = None,
        status: str = STATUS_NEW,
        acknowledged_at: Any = None,
        resolved_at: Any = None,
    ) -> int:
        _check_source(event.data_source)
        if status not in ALERT_STATUSES:
            raise ValueError(f"Invalid status {status!r}")
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO alerts (created_at, video_time_s, category, severity, status, track_id,
                       confidence, message, details_json, data_source, source_name, snapshot_path,
                       acknowledged_at, resolved_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    fmt_dt(created_at) or now_str(),
                    event.video_time_s,
                    event.category,
                    event.severity,
                    status,
                    event.track_id,
                    event.confidence,
                    event.message,
                    json.dumps(event.details, default=str),
                    event.data_source,
                    source_name,
                    snapshot_path,
                    fmt_dt(acknowledged_at),
                    fmt_dt(resolved_at),
                ),
            )
            return int(cur.lastrowid)

    def list_alerts(
        self,
        categories: Optional[Sequence[str]] = None,
        severities: Optional[Sequence[str]] = None,
        statuses: Optional[Sequence[str]] = None,
        data_sources: Optional[Sequence[str]] = None,
        start: Any = None,
        end: Any = None,
        search: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        where: List[str] = []
        params: List[Any] = []

        def in_clause(col: str, values: Optional[Sequence[str]]) -> None:
            if values is None:
                return
            values = list(values)
            if not values:
                where.append("1=0")  # explicit empty selection -> no rows
                return
            where.append(f"{col} IN ({','.join('?' * len(values))})")
            params.extend(values)

        in_clause("category", categories)
        in_clause("severity", severities)
        in_clause("status", statuses)
        in_clause("data_source", data_sources)
        if start is not None:
            where.append("created_at >= ?")
            params.append(fmt_dt(start))
        if end is not None:
            where.append("created_at <= ?")
            params.append(fmt_dt(end))
        if search:
            where.append("(message LIKE ? OR operator_note LIKE ? OR source_name LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like])

        sql = "SELECT * FROM alerts"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at DESC, id DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._conn() as c:
            return pd.read_sql_query(sql, c, params=params)

    def get_alert(self, alert_id: int) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            row = c.execute("SELECT * FROM alerts WHERE id=?", (int(alert_id),)).fetchone()
        return dict(row) if row else None

    def update_status(self, alert_ids: Iterable[int], new_status: str, note: Optional[str] = None) -> int:
        """Acknowledge / resolve / re-open alerts. Returns number of rows changed."""
        if new_status not in ALERT_STATUSES:
            raise ValueError(f"Invalid status {new_status!r}; expected one of {ALERT_STATUSES}")
        ids = [int(i) for i in alert_ids]
        if not ids:
            return 0
        ts = now_str()
        marks = ",".join("?" * len(ids))
        note = note.strip() if note and note.strip() else None
        with self._conn() as c:
            if new_status == STATUS_ACK:
                sql = (f"UPDATE alerts SET status=?, acknowledged_at=COALESCE(acknowledged_at, ?), "
                       f"resolved_at=NULL, operator_note=COALESCE(?, operator_note) WHERE id IN ({marks})")
                cur = c.execute(sql, [new_status, ts, note, *ids])
            elif new_status == STATUS_RESOLVED:
                sql = (f"UPDATE alerts SET status=?, acknowledged_at=COALESCE(acknowledged_at, ?), "
                       f"resolved_at=?, operator_note=COALESCE(?, operator_note) WHERE id IN ({marks})")
                cur = c.execute(sql, [new_status, ts, ts, note, *ids])
            else:  # re-open
                sql = (f"UPDATE alerts SET status=?, resolved_at=NULL, "
                       f"operator_note=COALESCE(?, operator_note) WHERE id IN ({marks})")
                cur = c.execute(sql, [new_status, note, *ids])
            return cur.rowcount

    def count_active(self, data_sources: Optional[Sequence[str]] = None) -> int:
        """Active = not yet resolved (New or Acknowledged)."""
        df = self.list_alerts(statuses=[STATUS_NEW, STATUS_ACK], data_sources=data_sources)
        return int(len(df))

    # ---- traffic samples ----------------------------------------------------
    def add_traffic_sample(
        self,
        vehicle_count: int,
        traffic_status: str,
        data_source: str,
        source_name: str = "",
        video_time_s: Optional[float] = None,
        unique_vehicles: Optional[int] = None,
        created_at: Any = None,
    ) -> None:
        _check_source(data_source)
        with self._conn() as c:
            c.execute(
                """INSERT INTO traffic_samples (created_at, video_time_s, vehicle_count, unique_vehicles,
                       traffic_status, data_source, source_name) VALUES (?,?,?,?,?,?,?)""",
                (fmt_dt(created_at) or now_str(), video_time_s, int(vehicle_count), unique_vehicles,
                 traffic_status, data_source, source_name),
            )

    def add_traffic_samples_bulk(self, rows: Sequence[Dict[str, Any]]) -> int:
        for r in rows:
            _check_source(r["data_source"])
        with self._conn() as c:
            c.executemany(
                """INSERT INTO traffic_samples (created_at, video_time_s, vehicle_count, unique_vehicles,
                       traffic_status, data_source, source_name) VALUES (?,?,?,?,?,?,?)""",
                [(fmt_dt(r["created_at"]), r.get("video_time_s"), int(r["vehicle_count"]),
                  r.get("unique_vehicles"), r["traffic_status"], r["data_source"], r.get("source_name", ""))
                 for r in rows],
            )
        return len(rows)

    def list_traffic_samples(
        self, data_sources: Optional[Sequence[str]] = None, limit: Optional[int] = None
    ) -> pd.DataFrame:
        sql, params = "SELECT * FROM traffic_samples", []
        if data_sources is not None:
            ds = list(data_sources)
            if not ds:
                sql += " WHERE 1=0"
            else:
                sql += f" WHERE data_source IN ({','.join('?' * len(ds))})"
                params = ds
        sql += " ORDER BY created_at DESC, id DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._conn() as c:
            return pd.read_sql_query(sql, c, params=params)

    # ---- measured performance ---------------------------------------------------
    def add_perf_run(self, summary: Dict[str, Any], data_source: str, source_name: str = "",
                     model_name: str = "", device: str = "", notes: str = "") -> int:
        _check_source(data_source)
        g = summary.get
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO perf_runs (created_at, data_source, source_name, model_name, device,
                       frames_processed, warmup_frames_excluded, wall_seconds, processing_fps, end_to_end_fps,
                       mean_total_ms, median_total_ms, p95_total_ms, mean_preprocess_ms, mean_detect_track_ms,
                       mean_analysis_ms, mean_annotate_ms, mean_storage_ms, notes)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (now_str(), data_source, source_name, model_name, device,
                 g("frames_processed"), g("warmup_frames_excluded"), g("wall_seconds"),
                 g("processing_fps"), g("end_to_end_fps"), g("mean_total_ms"), g("median_total_ms"),
                 g("p95_total_ms"), g("mean_preprocess_ms"), g("mean_detect_track_ms"),
                 g("mean_analysis_ms"), g("mean_annotate_ms"), g("mean_storage_ms"), notes),
            )
            return int(cur.lastrowid)

    def list_perf_runs(self, data_sources: Optional[Sequence[str]] = None) -> pd.DataFrame:
        sql, params = "SELECT * FROM perf_runs", []
        if data_sources is not None:
            ds = list(data_sources)
            if not ds:
                sql += " WHERE 1=0"
            else:
                sql += f" WHERE data_source IN ({','.join('?' * len(ds))})"
                params = ds
        sql += " ORDER BY created_at DESC, id DESC"
        with self._conn() as c:
            return pd.read_sql_query(sql, c, params=params)

    # ---- maintenance ------------------------------------------------------------
    def clear_demo_data(self) -> Dict[str, int]:
        """Delete every simulated-demo row (alerts, samples, perf runs) and their snapshot files."""
        removed: Dict[str, int] = {}
        with self._conn() as c:
            snaps = [r["snapshot_path"] for r in c.execute(
                "SELECT snapshot_path FROM alerts WHERE data_source=? AND snapshot_path IS NOT NULL", (SRC_DEMO,))]
            for table in ("alerts", "traffic_samples", "perf_runs"):
                removed[table] = c.execute(f"DELETE FROM {table} WHERE data_source=?", (SRC_DEMO,)).rowcount
        for s in snaps:
            try:
                Path(s).unlink()
            except OSError:
                pass
        return removed


def alerts_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV bytes (UTF-8 with BOM so Excel on Windows opens it correctly)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def export_alerts_csv(df: pd.DataFrame, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(alerts_to_csv_bytes(df))
    return p
