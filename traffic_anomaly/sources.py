"""Video / camera input: validation, opening with clear errors, and frame iteration."""
from __future__ import annotations

import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np

from .config import SourceConfig
from .constants import PROJECT_ROOT, VIDEO_EXTENSIONS

ALLOWED_URL_SCHEMES = ("rtsp", "rtmp", "http", "https", "udp")


class SourceError(RuntimeError):
    """Raised with a message that is safe to show to the operator."""


@dataclass
class OpenedSource:
    cap: "cv2.VideoCapture"
    label: str
    fps: float
    total_frames: int       # 0 if unknown / live
    is_live: bool
    width: int
    height: int

    def release(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


def _clean_fps(fps: float) -> float:
    return fps if (fps and not math.isnan(fps) and 1.0 <= fps <= 240.0) else 30.0


def validate_video_path(path: Path) -> None:
    if not path.exists():
        raise SourceError(f"Video file not found: {path}")
    if not path.is_file():
        raise SourceError(f"Not a file: {path}")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise SourceError(f"Unsupported video type '{path.suffix}'. Use one of: {', '.join(VIDEO_EXTENSIONS)}.")
    if path.stat().st_size == 0:
        raise SourceError(f"Video file is empty: {path}")


def validate_stream_url(url: str) -> None:
    url = (url or "").strip()
    if not url:
        raise SourceError("Enter a stream URL (e.g. rtsp://user:pass@192.168.1.20:554/stream).")
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES:
        raise SourceError(f"Unsupported URL scheme '{parsed.scheme}'. Allowed: {', '.join(ALLOWED_URL_SCHEMES)}.")
    if not parsed.netloc:
        raise SourceError("The stream URL has no host. Check the address.")


def _mask_url(url: str) -> str:
    return re.sub(r"//[^/@]*@", "//***:***@", url)  # never display camera credentials


def open_source(src: SourceConfig, override_path: Optional[str] = None, root: Path = PROJECT_ROOT) -> OpenedSource:
    """Open the configured source or raise SourceError with an actionable message."""
    if src.type == "video_file":
        raw = override_path or src.video_path
        if not raw or not str(raw).strip():
            raise SourceError("No video selected. Upload an MP4 file or set a video path in Settings.")
        path = Path(raw)
        path = path if path.is_absolute() else root / path
        validate_video_path(path)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise SourceError(f"OpenCV could not open '{path.name}'. The codec may be unsupported; "
                              "try re-encoding to H.264 MP4.")
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise SourceError(f"'{path.name}' opened but no frame could be decoded (corrupt or unsupported codec).")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return OpenedSource(cap, path.name, _clean_fps(cap.get(cv2.CAP_PROP_FPS)),
                            int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), False,
                            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    if src.type == "camera":
        idx = int(src.camera_index)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"Camera index {idx} could not be opened. Check that it is connected, not in use by "
                              "another app (Teams/Zoom/Camera), allowed in Windows Settings > Privacy > Camera, "
                              "or try another index.")
        frame = None
        for _ in range(15):  # some webcams need a few frames to warm up
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.1)
        else:
            cap.release()
            raise SourceError(f"Camera {idx} opened but returned no frames.")
        return OpenedSource(cap, f"camera:{idx}", _clean_fps(cap.get(cv2.CAP_PROP_FPS)), 0, True,
                            int(frame.shape[1]), int(frame.shape[0]))

    if src.type == "stream_url":
        validate_stream_url(src.stream_url)
        url = src.stream_url.strip()
        try:
            params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000]
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
        except (TypeError, AttributeError, cv2.error):
            cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"Could not connect to {_mask_url(url)}. Check the URL, credentials, network "
                              "and that the camera allows this stream type.")
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise SourceError(f"Connected to {_mask_url(url)} but no frames were received.")
        return OpenedSource(cap, _mask_url(url), _clean_fps(cap.get(cv2.CAP_PROP_FPS)), 0, True,
                            int(frame.shape[1]), int(frame.shape[0]))

    raise SourceError(f"Unknown source type '{src.type}'.")


def iter_frames(
    opened: OpenedSource,
    stride: int = 1,
    should_stop: Optional[Callable[[], bool]] = None,
    max_seconds: Optional[float] = None,
    max_read_failures: int = 30,
) -> Iterator[Tuple[np.ndarray, float, int]]:
    """Yield (frame_bgr, video_time_s, frame_index). Skipped frames are only grabbed, not decoded."""
    stride = max(1, int(stride))
    idx, failures = 0, 0
    t0 = time.monotonic()
    while True:
        if should_stop and should_stop():
            return
        if not opened.cap.grab():
            if not opened.is_live:
                return  # end of file
            failures += 1
            if failures >= max_read_failures:
                raise SourceError("Lost connection to the live source (no frames received).")
            time.sleep(0.05)
            continue
        failures = 0
        t = (time.monotonic() - t0) if opened.is_live else idx / opened.fps
        if max_seconds is not None and t > max_seconds:
            return
        if idx % stride == 0:
            ok, frame = opened.cap.retrieve()
            if ok and frame is not None:
                yield frame, t, idx
        idx += 1


def save_upload(data: bytes, filename: str, upload_dir: Path, max_mb: int) -> Path:
    """Validate and store an uploaded video; returns the saved path."""
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name) or "upload.mp4"
    if Path(name).suffix.lower() not in VIDEO_EXTENSIONS:
        raise SourceError(f"Unsupported file type. Use one of: {', '.join(VIDEO_EXTENSIONS)}.")
    if len(data) == 0:
        raise SourceError("The uploaded file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise SourceError(f"File is larger than the {max_mb} MB limit (change it in Settings).")
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / name
    target.write_bytes(data)
    return target
