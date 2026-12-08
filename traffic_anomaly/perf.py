"""Measured performance statistics. Nothing here is estimated: every number comes from timers."""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

STAGES = ("preprocess_ms", "detect_track_ms", "analysis_ms", "annotate_ms", "storage_ms")


class PerfStats:
    def __init__(self, warmup_frames: int = 5):
        self.warmup = warmup_frames
        self.reset()

    def reset(self) -> None:
        self.frames = 0
        self._totals: List[float] = []
        self._stages: Dict[str, List[float]] = {s: [] for s in STAGES}
        self._t_first: Optional[float] = None
        self._t_last: Optional[float] = None
        self._ema_ms: Optional[float] = None

    def add(self, timings_ms: Dict[str, float]) -> None:
        now = time.perf_counter()
        if self.frames == self.warmup:
            self._t_first = now  # wall clock for end-to-end FPS starts after warm-up
        self._t_last = now
        total = sum(timings_ms.get(s, 0.0) for s in STAGES)
        self._ema_ms = total if self._ema_ms is None else 0.9 * self._ema_ms + 0.1 * total
        if self.frames >= self.warmup:
            self._totals.append(total)
            for s in STAGES:
                self._stages[s].append(timings_ms.get(s, 0.0))
        self.frames += 1

    def live_fps(self) -> float:
        """Smoothed processing FPS (1 / mean per-frame pipeline time). Excludes UI drawing time."""
        return 1000.0 / self._ema_ms if self._ema_ms else 0.0

    def summary(self) -> Dict[str, Optional[float]]:
        n = len(self._totals)
        out: Dict[str, Optional[float]] = {
            "frames_processed": self.frames,
            "warmup_frames_excluded": min(self.warmup, self.frames),
            "frames_measured": n,
        }
        if n == 0:
            out.update({k: None for k in (
                "wall_seconds", "processing_fps", "end_to_end_fps", "mean_total_ms", "median_total_ms",
                "p95_total_ms", "mean_preprocess_ms", "mean_detect_track_ms", "mean_analysis_ms",
                "mean_annotate_ms", "mean_storage_ms")})
            return out
        wall = (self._t_last - self._t_first) if (self._t_first and self._t_last) else None
        arr = np.array(self._totals)
        out.update({
            "wall_seconds": round(wall, 3) if wall else None,
            # frames measured after warm-up, minus the first one which only starts the clock
            "end_to_end_fps": round((n - 1) / wall, 2) if wall and n > 1 else None,
            "processing_fps": round(1000.0 / float(arr.mean()), 2),
            "mean_total_ms": round(float(arr.mean()), 2),
            "median_total_ms": round(float(np.median(arr)), 2),
            "p95_total_ms": round(float(np.percentile(arr, 95)), 2),
        })
        for s in STAGES:
            out["mean_" + s] = round(float(np.mean(self._stages[s])), 2)
        return out
