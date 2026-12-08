"""Interpretable, configurable anomaly rules on top of vehicle tracks.

Rules (all produce *candidates* for human review):
  * Stopped vehicle   - a tracked vehicle stays within a small area for N seconds.
  * Wrong-way         - a tracked vehicle moves against the expected lane direction for a sustained time.
  * High density      - the vehicle count in the frame stays at/above a threshold for N seconds.

NOT implemented: collision detection. It needs a validated method and labelled data.

All time values are *video time in seconds* so results do not depend on processing speed.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from .config import RulesConfig
from .constants import (
    CAT_CONGESTION,
    CAT_STOPPED,
    CAT_WRONG_WAY,
    CATEGORY_LABELS,
    SEV_HIGH,
    SEV_MEDIUM,
    TRAFFIC_FREE,
    TRAFFIC_HEAVY,
    TRAFFIC_MODERATE,
)
from .models import AnomalyEvent, TrackedDetection


def expected_vector(rules: RulesConfig) -> Optional[Tuple[float, float]]:
    """Unit vector of the expected travel direction in image coordinates (y grows downward)."""
    d = rules.expected_direction
    if d == "left_to_right":
        return (1.0, 0.0)
    if d == "right_to_left":
        return (-1.0, 0.0)
    if d == "top_to_bottom":
        return (0.0, 1.0)
    if d == "bottom_to_top":
        return (0.0, -1.0)
    if d == "custom":
        a = math.radians(rules.custom_angle_deg)
        return (math.cos(a), math.sin(a))
    return None  # "any": rule disabled (two-way road)


def traffic_status(count: int, rules: RulesConfig) -> str:
    """Rule-based status from the vehicle count only (not a measured speed or flow rate)."""
    if count >= rules.density_threshold:
        return TRAFFIC_HEAVY
    if count >= max(1, math.ceil(rules.density_threshold * rules.moderate_density_ratio)):
        return TRAFFIC_MODERATE
    return TRAFFIC_FREE


@dataclass
class _TrackState:
    first_seen: float
    last_seen: float
    hist: Deque[Tuple[float, float, float, float]] = field(default_factory=deque)  # (t, cx, cy, size)
    conf_sum: float = 0.0
    conf_n: int = 0
    last_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    label: str = "vehicle"
    stopped_since: Optional[float] = None
    wrong_since: Optional[float] = None
    stopped_now: bool = False
    wrong_now: bool = False
    speed_px_s: float = 0.0
    heading_deg: Optional[float] = None

    @property
    def mean_conf(self) -> Optional[float]:
        return self.conf_sum / self.conf_n if self.conf_n else None


class AnomalyEngine:
    def __init__(self, rules: RulesConfig):
        self.rules = rules
        self._frame_width = 1.0
        self.reset()

    def reset(self) -> None:
        self._tracks: Dict[int, _TrackState] = {}
        self._over_since: Optional[float] = None
        self._last_alert: Dict[Tuple[str, int], float] = {}
        self.suppressed_count = 0
        self.emitted_count = 0

    # ---- public API -----------------------------------------------------------
    def update(self, detections: Sequence[TrackedDetection], t: float, frame_width: float) -> List[AnomalyEvent]:
        r = self.rules
        self._frame_width = float(frame_width)
        events: List[AnomalyEvent] = []
        seen: List[int] = []

        for d in detections:
            if d.track_id is None:
                continue
            st = self._tracks.get(d.track_id)
            if st is None:
                st = _TrackState(first_seen=t, last_seen=t)
                self._tracks[d.track_id] = st
            cx, cy = d.center
            st.last_seen = t
            st.hist.append((t, cx, cy, max(1.0, math.sqrt(d.width * d.height))))
            st.conf_sum += d.confidence
            st.conf_n += 1
            st.last_bbox = d.bbox
            st.label = d.label
            seen.append(d.track_id)

        retention = max(r.stationary_seconds, r.wrong_way_window_s) + 1.0
        for tid in list(self._tracks):
            st = self._tracks[tid]
            if t - st.last_seen > r.track_timeout_s:
                del self._tracks[tid]
                continue
            while st.hist and st.hist[0][0] < t - retention:
                st.hist.popleft()

        for tid in seen:
            st = self._tracks[tid]
            self._update_motion(st, t)
            for ev in (self._check_stopped(tid, st, t), self._check_wrong_way(tid, st, t)):
                if ev is not None:
                    events.append(ev)

        ev = self._check_congestion(len(detections), t)
        if ev is not None:
            events.append(ev)
        return events

    def active_flags(self) -> Dict[int, List[str]]:
        """Tracks that currently satisfy a rule (used to colour boxes)."""
        flags: Dict[int, List[str]] = {}
        for tid, st in self._tracks.items():
            cats = []
            if st.stopped_now:
                cats.append(CAT_STOPPED)
            if st.wrong_now:
                cats.append(CAT_WRONG_WAY)
            if cats:
                flags[tid] = cats
        return flags

    def snapshot(self, t: float) -> List[Dict[str, object]]:
        """Per-track motion summary, for the Anomaly Detection page."""
        rows = []
        for tid, st in sorted(self._tracks.items()):
            rows.append({
                "track_id": tid,
                "class": st.label,
                "age_s": round(t - st.first_seen, 1),
                "speed_px_per_s": round(st.speed_px_s, 1),
                "heading_deg": None if st.heading_deg is None else round(st.heading_deg, 0),
                "stopped_for_s": round(t - st.stopped_since, 1) if st.stopped_since is not None else 0.0,
                "wrong_way_for_s": round(t - st.wrong_since, 1) if st.wrong_since is not None else 0.0,
                "flags": ", ".join(CATEGORY_LABELS[c] for c in self.active_flags().get(tid, [])),
            })
        return rows

    # ---- internals ------------------------------------------------------------
    def _cooldown_ok(self, category: str, key: int, t: float) -> bool:
        last = self._last_alert.get((category, key))
        if last is not None and 0 <= t - last < self.rules.cooldown_s:
            self.suppressed_count += 1
            return False
        self._last_alert[(category, key)] = t
        self.emitted_count += 1
        return True

    def _update_motion(self, st: _TrackState, t: float) -> None:
        r = self.rules
        win = [s for s in st.hist if s[0] >= t - r.wrong_way_window_s]
        st.speed_px_s, st.heading_deg = 0.0, None
        if len(win) >= 2 and win[-1][0] > win[0][0]:
            dx, dy = win[-1][1] - win[0][1], win[-1][2] - win[0][2]
            st.speed_px_s = math.hypot(dx, dy) / (win[-1][0] - win[0][0])
            if math.hypot(dx, dy) > 1e-6:
                st.heading_deg = math.degrees(math.atan2(dy, dx)) % 360.0

    def _check_stopped(self, tid: int, st: _TrackState, t: float) -> Optional[AnomalyEvent]:
        r = self.rules
        st.stopped_now = False
        if not r.stopped_enabled:
            st.stopped_since = None
            return None
        window = [s for s in st.hist if s[0] >= t - r.stationary_seconds]
        observed = (window[-1][0] - window[0][0]) if window else 0.0
        enough = len(window) >= 3 and observed >= 0.8 * r.stationary_seconds \
            and (t - st.first_seen) >= 0.8 * r.stationary_seconds
        if not enough:
            st.stopped_since = None
            return None
        xs = sorted(s[1] for s in window)
        ys = sorted(s[2] for s in window)
        mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
        spread = max(math.hypot(s[1] - mx, s[2] - my) for s in window)
        size = sorted(s[3] for s in window)[len(window) // 2]
        ratio = spread / size
        if ratio > r.stationary_move_ratio:
            st.stopped_since = None
            return None

        st.stopped_now = True
        if st.stopped_since is None:
            st.stopped_since = t
        stopped_for = observed + (t - st.stopped_since)
        if not self._cooldown_ok(CAT_STOPPED, tid, t):
            return None
        severity = SEV_HIGH if stopped_for >= 2 * r.stationary_seconds else SEV_MEDIUM
        return AnomalyEvent(
            category=CAT_STOPPED, severity=severity, video_time_s=round(t, 2), track_id=tid,
            confidence=st.mean_conf,
            message=(f"Candidate stopped {st.label} (track #{tid}): within {ratio:.2f}x its own size "
                     f"for about {stopped_for:.0f}s. Needs human review."),
            details={"stopped_for_s": round(stopped_for, 1), "movement_ratio": round(ratio, 3),
                     "bbox": [round(v, 1) for v in st.last_bbox],
                     "rule": f"stationary_seconds={r.stationary_seconds}, move_ratio<={r.stationary_move_ratio}"},
        )

    def _check_wrong_way(self, tid: int, st: _TrackState, t: float) -> Optional[AnomalyEvent]:
        r = self.rules
        st.wrong_now = False
        exp = expected_vector(r)
        if not r.wrong_way_enabled or exp is None:
            st.wrong_since = None
            return None
        win = [s for s in st.hist if s[0] >= t - r.wrong_way_window_s]
        if len(win) < 3 or (win[-1][0] - win[0][0]) < 0.8 * r.wrong_way_window_s:
            st.wrong_since = None
            return None
        dx, dy = win[-1][1] - win[0][1], win[-1][2] - win[0][2]
        mag = math.hypot(dx, dy)
        if mag < r.wrong_way_min_displacement_ratio * max(self._frame_width, 1.0):
            st.wrong_since = None
            return None
        cos_a = max(-1.0, min(1.0, (dx * exp[0] + dy * exp[1]) / mag))
        angle = math.degrees(math.acos(cos_a))
        if angle < r.wrong_way_angle_deg:
            st.wrong_since = None
            return None

        if st.wrong_since is None:
            st.wrong_since = t
        if t - st.wrong_since < r.wrong_way_sustained_s:
            return None
        st.wrong_now = True
        if not self._cooldown_ok(CAT_WRONG_WAY, tid, t):
            return None
        return AnomalyEvent(
            category=CAT_WRONG_WAY, severity=SEV_HIGH, video_time_s=round(t, 2), track_id=tid,
            confidence=st.mean_conf,
            message=(f"Candidate wrong-way {st.label} (track #{tid}): moving {angle:.0f} deg away from the "
                     f"expected '{r.expected_direction}' direction. Needs human review."),
            details={"angle_from_expected_deg": round(angle, 1), "displacement_px": round(mag, 1),
                     "expected_direction": r.expected_direction, "bbox": [round(v, 1) for v in st.last_bbox],
                     "rule": f"angle>={r.wrong_way_angle_deg}, window={r.wrong_way_window_s}s, "
                             f"sustained={r.wrong_way_sustained_s}s"},
        )

    def _check_congestion(self, count: int, t: float) -> Optional[AnomalyEvent]:
        r = self.rules
        if not r.congestion_enabled or count < r.density_threshold:
            self._over_since = None
            return None
        if self._over_since is None:
            self._over_since = t
        if t - self._over_since < r.congestion_sustained_s:
            return None
        if not self._cooldown_ok(CAT_CONGESTION, -1, t):
            return None
        severity = SEV_HIGH if count >= 1.5 * r.density_threshold else SEV_MEDIUM
        return AnomalyEvent(
            category=CAT_CONGESTION, severity=severity, video_time_s=round(t, 2), track_id=None,
            confidence=None,
            message=(f"Candidate high traffic density: {count} vehicles in view for "
                     f"{t - self._over_since:.0f}s (threshold {r.density_threshold}). Needs human review."),
            details={"vehicle_count": count, "threshold": r.density_threshold,
                     "sustained_s": round(t - self._over_since, 1)},
        )
