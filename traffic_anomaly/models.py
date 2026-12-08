"""Plain data containers shared across modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .constants import SRC_REAL


@dataclass(frozen=True)
class TrackedDetection:
    """One detected vehicle in one frame (track_id is None if untracked)."""
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 in processed-frame pixels
    confidence: float
    class_id: int
    label: str
    track_id: Optional[int] = None

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])


@dataclass
class AnomalyEvent:
    """A rule-based anomaly CANDIDATE (requires human review)."""
    category: str
    severity: str
    message: str
    video_time_s: float
    track_id: Optional[int] = None
    confidence: Optional[float] = None   # mean *vehicle detector* confidence, not an incident probability
    details: Dict[str, Any] = field(default_factory=dict)
    data_source: str = SRC_REAL
    alert_id: Optional[int] = None


@dataclass
class FrameResult:
    frame_rgb: Any                       # numpy array (H, W, 3), annotated, RGB
    frame_index: int
    t_s: float
    detections: List[TrackedDetection]
    events: List[AnomalyEvent]
    vehicle_count: int
    traffic_status: str
    fps: float                           # measured processing FPS (EMA); 0.0 for simulated demo
    timings_ms: Dict[str, float]
    flags: Dict[int, List[str]] = field(default_factory=dict)
