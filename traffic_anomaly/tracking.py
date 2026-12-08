"""Lightweight greedy centroid tracker.

Used (a) when the config selects tracker="centroid" and (b) in unit tests. The default
tracker for real inference is Ultralytics' built-in ByteTrack (see detector.py). This
class is intentionally simple: no motion model, no re-identification after long gaps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Sequence, Tuple

from .models import TrackedDetection


@dataclass
class _Track:
    track_id: int
    center: Tuple[float, float]
    diag: float
    class_id: int
    missed: int = 0


class CentroidTracker:
    def __init__(self, max_missed_frames: int = 15, max_dist_ratio: float = 1.0):
        self.max_missed = max_missed_frames
        self.max_dist_ratio = max_dist_ratio   # allowed centre jump as a multiple of the box diagonal
        self._tracks: Dict[int, _Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: Sequence[TrackedDetection]) -> List[TrackedDetection]:
        pairs: List[Tuple[float, int, int]] = []
        for di, d in enumerate(detections):
            cx, cy = d.center
            for tid, t in self._tracks.items():
                if t.class_id != d.class_id:
                    continue
                dist = math.hypot(cx - t.center[0], cy - t.center[1])
                ratio = dist / max(t.diag, 1.0)
                if ratio <= self.max_dist_ratio:
                    pairs.append((ratio, di, tid))
        pairs.sort()

        det_to_track: Dict[int, int] = {}
        used_tracks = set()
        for _, di, tid in pairs:
            if di in det_to_track or tid in used_tracks:
                continue
            det_to_track[di] = tid
            used_tracks.add(tid)

        out: List[TrackedDetection] = []
        for di, d in enumerate(detections):
            tid = det_to_track.get(di)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _Track(tid, d.center, math.hypot(d.width, d.height), d.class_id)
            else:
                t = self._tracks[tid]
                t.center = d.center
                t.diag = math.hypot(d.width, d.height)
                t.missed = 0
            out.append(replace(d, track_id=tid))

        for tid in list(self._tracks):
            if tid not in used_tracks and tid not in {o.track_id for o in out}:
                self._tracks[tid].missed += 1
                if self._tracks[tid].missed > self.max_missed:
                    del self._tracks[tid]
        return out
