"""Demo mode: a scripted, SIMULATED traffic scene. No camera, no model, no AI inference.

The scene produces synthetic vehicles (coloured rectangles) with synthetic track IDs. These are
fed through the same rule engine as real detections, so the rules can be demonstrated, but every
resulting row is tagged data_source = SIMULATED_DEMO and every frame carries a banner.

Script (default 45 s of simulated video):
  t=0-20, 38+  normal left-to-right traffic
  t=3          one vehicle drives in and stops          -> stopped-vehicle candidate
  t=12         one vehicle drives right-to-left         -> wrong-way candidate
  t=22-38      14 slow vehicles fill the view           -> high-density candidate
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .anomaly import traffic_status
from .config import RulesConfig
from .constants import (
    CAT_CONGESTION,
    CAT_STOPPED,
    CAT_WRONG_WAY,
    SEV_HIGH,
    SEV_MEDIUM,
    SRC_DEMO,
    STATUS_ACK,
    STATUS_NEW,
    STATUS_RESOLVED,
)
from .db import EventDatabase
from .models import AnomalyEvent, TrackedDetection

DEMO_BANNER = "SIMULATED DEMO - scripted scene, NOT real AI detections"
W, H = 960, 540
LANES = (120, 200, 280, 360, 440)


@dataclass
class _Vehicle:
    vid: int
    x: float
    y: float
    vx: float
    w: int
    h: int
    label: str
    color: Tuple[int, int, int]
    stop_x: Optional[float] = None
    despawn_t: Optional[float] = None


class DemoScene:
    def __init__(self, fps: float = 15.0, duration_s: float = 45.0, seed: int = 11):
        self.fps = fps
        self.duration_s = duration_s
        self.rng = random.Random(seed)
        self.frame_idx = 0
        self._vehicles: List[_Vehicle] = []
        self._next_id = 1
        self._next_normal_t = 0.5
        self._lane_toggle = 0
        self._stopper = self._wrong = self._queue = False
        self._bg = self._make_background()

    @property
    def total_frames(self) -> int:
        return int(self.duration_s * self.fps)

    @property
    def done(self) -> bool:
        return self.frame_idx >= self.total_frames

    # ---- scene construction --------------------------------------------------------
    @staticmethod
    def _make_background() -> np.ndarray:
        bg = np.full((H, W, 3), (70, 70, 70), np.uint8)
        for y in LANES:
            cv2.line(bg, (0, y + 40), (W, y + 40), (160, 160, 160), 1, cv2.LINE_AA)
        return bg

    def _spawn(self, x, y, vx, label="car", stop_x=None, despawn_t=None) -> _Vehicle:
        w, h = (100, 46) if label == "truck" else (70, 40)
        color = tuple(int(c) for c in self.rng.choice(
            [(200, 80, 60), (60, 120, 200), (220, 200, 60), (180, 180, 180), (60, 170, 90)]))
        v = _Vehicle(self._next_id, x, y, vx, w, h, label, color, stop_x, despawn_t)
        self._next_id += 1
        self._vehicles.append(v)
        return v

    def _script(self, t: float) -> None:
        if (t < 20.0 or t >= 38.0) and t >= self._next_normal_t:
            lane = LANES[self._lane_toggle % 2]
            self._lane_toggle += 1
            self._spawn(-60, lane, 120 + self.rng.random() * 30, self.rng.choice(["car", "car", "truck"]))
            self._next_normal_t = t + 1.7
        if not self._stopper and t >= 3.0:
            self._stopper = True
            self._spawn(-60, LANES[2], 110, "car", stop_x=420)
        if not self._wrong and t >= 12.0:
            self._wrong = True
            self._spawn(W + 60, LANES[0], -110, "car")
        if not self._queue and t >= 22.0:
            self._queue = True
            k = 0
            for lane in LANES:
                for base in (80, 300, 520):
                    if k < 14:
                        self._spawn(base + (lane % 7) * 3, lane + 0, 20, "car", despawn_t=38.0)
                        k += 1

    # ---- stepping -----------------------------------------------------------------
    def step(self) -> Tuple[np.ndarray, List[TrackedDetection], float]:
        t = self.frame_idx / self.fps
        dt = 1.0 / self.fps
        self._script(t)

        keep: List[_Vehicle] = []
        for v in self._vehicles:
            if v.despawn_t is not None and t >= v.despawn_t:
                continue
            if v.stop_x is not None and v.vx > 0 and v.x >= v.stop_x:
                v.vx = 0.0
            v.x += v.vx * dt
            if -150 <= v.x <= W + 150:
                keep.append(v)
        self._vehicles = keep

        frame = self._bg.copy()
        dets: List[TrackedDetection] = []
        for v in self._vehicles:
            x1, y1, x2, y2 = v.x - v.w / 2, v.y - v.h / 2, v.x + v.w / 2, v.y + v.h / 2
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), v.color, -1)
            cv2.rectangle(frame, (int(x1 + v.w * 0.55), int(y1 + 5)), (int(x2 - 6), int(y2 - 5)), (40, 40, 40), -1)
            if 0 <= v.x <= W:
                j = lambda: self.rng.gauss(0, 0.7)  # noqa: E731  small box jitter, like a real detector
                dets.append(TrackedDetection(
                    bbox=(x1 + j(), y1 + j(), x2 + j(), y2 + j()), confidence=1.0,
                    class_id=-1, label=v.label, track_id=v.vid))
        self.frame_idx += 1
        return frame, dets, t


# ---- seeded history (so the dashboard has something to show before any video is processed) ----
def seed_demo_history(db: EventDatabase, rules: Optional[RulesConfig] = None, hours: int = 72,
                      seed: int = 7, now: Optional[datetime] = None) -> dict:
    """Insert SIMULATED traffic samples and alerts. Every row is tagged SIMULATED_DEMO."""
    rules = rules or RulesConfig()
    rng = random.Random(seed)
    now = now or datetime.now()
    start = now - timedelta(hours=hours)

    samples = []
    t = start
    while t <= now:
        hour = t.hour + t.minute / 60
        base = 4 + 7 * math.exp(-((hour - 8.5) ** 2) / 3.0) + 8 * math.exp(-((hour - 18.0) ** 2) / 4.0)
        count = max(0, int(rng.gauss(base, 1.5)))
        samples.append({"created_at": t, "vehicle_count": count, "traffic_status": traffic_status(count, rules),
                        "data_source": SRC_DEMO, "source_name": "demo-seeded-history"})
        t += timedelta(minutes=10)
    db.add_traffic_samples_bulk(samples)

    weights = [(CAT_STOPPED, 0.45), (CAT_WRONG_WAY, 0.2), (CAT_CONGESTION, 0.35)]
    n_alerts = max(10, hours // 2)
    for _ in range(n_alerts):
        when = start + timedelta(seconds=rng.random() * (now - start).total_seconds())
        cat = rng.choices([c for c, _ in weights], [w for _, w in weights])[0]
        sev = SEV_HIGH if cat == CAT_WRONG_WAY else rng.choice([SEV_MEDIUM, SEV_MEDIUM, SEV_HIGH])
        age_h = (now - when).total_seconds() / 3600
        status = STATUS_RESOLVED if age_h > 24 and rng.random() < 0.9 else (
            STATUS_ACK if rng.random() < 0.4 else STATUS_NEW)
        ev = AnomalyEvent(
            category=cat, severity=sev, video_time_s=round(rng.random() * 600, 1),
            track_id=None if cat == CAT_CONGESTION else rng.randint(1, 400),
            confidence=None if cat == CAT_CONGESTION else round(rng.uniform(0.4, 0.9), 2),
            message=f"SIMULATED DEMO EVENT ({cat.replace('_', ' ')}) - not a real detection.",
            details={"simulated": True}, data_source=SRC_DEMO)
        db.add_alert(ev, source_name="demo-seeded-history", created_at=when, status=status,
                     acknowledged_at=when + timedelta(minutes=3) if status != STATUS_NEW else None,
                     resolved_at=when + timedelta(minutes=20) if status == STATUS_RESOLVED else None)
    return {"samples": len(samples), "alerts": n_alerts}
