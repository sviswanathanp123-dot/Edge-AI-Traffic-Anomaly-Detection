"""Shared test helpers."""
import os
import tempfile
from typing import List

import cv2
import numpy as np

from traffic_anomaly.models import TrackedDetection


def det(tid, cx, cy, w=70, h=40, conf=0.9, label="car"):
    return TrackedDetection((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), conf, 2, label, tid)


def tmpdir() -> str:
    return tempfile.mkdtemp(prefix="tad_test_")


def write_test_video(path: str, frames: int = 80, fps: int = 10, size=(320, 240)) -> bool:
    """Write a tiny synthetic mp4. Returns False if the codec is unavailable on this machine."""
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        return False
    for i in range(frames):
        img = np.full((size[1], size[0], 3), 60, np.uint8)
        cv2.putText(img, str(i), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(img)
    writer.release()
    return os.path.isfile(path) and os.path.getsize(path) > 0


class ScriptedDetector:
    """Test double: returns one stationary tracked vehicle on every frame. NOT an AI model."""
    name = "scripted-test-detector"
    device = "cpu"

    def __init__(self):
        self.calls = 0

    def infer(self, frame) -> List[TrackedDetection]:
        self.calls += 1
        return [det(1, 160, 120, w=60, h=40)]

    def reset(self):
        self.calls = 0
