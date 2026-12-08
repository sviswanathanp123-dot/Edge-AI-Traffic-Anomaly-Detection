"""Draw boxes, labels, track IDs, HUD text and mode banners on frames (BGR in, BGR out)."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .config import RulesConfig
from .constants import CAT_STOPPED, CAT_WRONG_WAY
from .anomaly import expected_vector
from .models import TrackedDetection

GREEN, RED, AMBER, WHITE, BLACK = (60, 200, 60), (40, 40, 230), (0, 170, 255), (255, 255, 255), (0, 0, 0)
FLAG_TEXT = {CAT_STOPPED: "STOPPED?", CAT_WRONG_WAY: "WRONG-WAY?"}


def _text_box(img: np.ndarray, text: str, org: tuple, color=WHITE, bg=BLACK, scale=0.5) -> None:
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y - h - base), (x + w + 4, y + base), bg, -1)
    cv2.putText(img, text, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw(
    frame: np.ndarray,
    detections: Sequence[TrackedDetection],
    flags: Dict[int, List[str]],
    hud_lines: Sequence[str],
    rules: Optional[RulesConfig] = None,
    banner: Optional[str] = None,
) -> np.ndarray:
    img = frame.copy()
    for d in detections:
        flagged = d.track_id is not None and d.track_id in flags
        color = RED if flagged else GREEN
        x1, y1, x2, y2 = (int(v) for v in d.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{d.label} #{d.track_id}" if d.track_id is not None else d.label
        label += f" {d.confidence:.2f}"
        if flagged:
            label += " " + "/".join(FLAG_TEXT.get(c, c) for c in flags[d.track_id])
        _text_box(img, label, (x1, max(14, y1 - 4)), bg=color, scale=0.45)

    y = 18
    for line in hud_lines:
        _text_box(img, line, (6, y))
        y += 20

    if rules is not None:
        vec = expected_vector(rules)
        if vec is not None:
            cx, cy = img.shape[1] - 50, 40
            tip = (int(cx + vec[0] * 30), int(cy + vec[1] * 30))
            tail = (int(cx - vec[0] * 30), int(cy - vec[1] * 30))
            cv2.arrowedLine(img, tail, tip, AMBER, 3, tipLength=0.35)
            _text_box(img, "expected", (cx - 32, cy + 52), color=AMBER, scale=0.4)

    if banner:
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, h - 26), (w, h), (0, 0, 160), -1)
        cv2.putText(img, banner, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    return img
