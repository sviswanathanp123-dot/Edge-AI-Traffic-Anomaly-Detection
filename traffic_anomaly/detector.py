"""YOLOv8 vehicle detection + tracking (Ultralytics), with graceful failure modes.

The Ultralytics package is imported lazily so the rest of the application (rules, database,
demo mode, tests) works without it. Weights are never downloaded implicitly: if the file is
missing, ModelNotFoundError explains how to get it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

from .config import AppConfig, ModelConfig
from .constants import PROJECT_ROOT, VEHICLE_CLASSES
from .models import TrackedDetection
from .tracking import CentroidTracker


class ModelNotFoundError(RuntimeError):
    pass


class DetectorUnavailableError(RuntimeError):
    pass


class Detector(Protocol):
    name: str
    device: str

    def infer(self, frame_bgr: np.ndarray) -> List[TrackedDetection]: ...
    def reset(self) -> None: ...


def check_model_status(cfg: AppConfig, root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Cheap check (no model load) used by the UI to show readiness."""
    weights = cfg.resolve(cfg.model.weights_path, root)
    try:
        import ultralytics  # noqa: F401
        has_ultra = True
        ultra_version = getattr(ultralytics, "__version__", "unknown")
    except Exception:
        has_ultra, ultra_version = False, None
    return {
        "weights_path": str(weights),
        "weights_found": weights.is_file(),
        "ultralytics_installed": has_ultra,
        "ultralytics_version": ultra_version,
        "ready": weights.is_file() and has_ultra,
    }


class YoloDetector:
    """YOLOv8n (or any Ultralytics-compatible weights/ONNX file) with ByteTrack or centroid tracking."""

    def __init__(self, cfg: ModelConfig, root: Path = PROJECT_ROOT):
        self.cfg = cfg
        weights = Path(cfg.weights_path)
        weights = weights if weights.is_absolute() else root / weights
        if not weights.is_file():
            raise ModelNotFoundError(
                f"Model weights not found: {weights}\n"
                "Run `python scripts/download_model.py` (needs internet once) or place yolov8n.pt in the "
                "models/ folder. You can use Demo mode meanwhile - it needs no weights."
            )
        try:
            from ultralytics import YOLO
        except Exception as exc:  # ImportError, or a broken torch install
            raise DetectorUnavailableError(
                "The 'ultralytics' package could not be imported "
                f"({type(exc).__name__}: {exc}). Run `pip install -r requirements.txt`."
            ) from exc
        try:
            self._model = YOLO(str(weights), task="detect")
        except Exception as exc:
            raise DetectorUnavailableError(f"Failed to load model '{weights.name}': {exc}") from exc
        self.weights = weights
        self.name = f"{weights.stem} + {cfg.tracker}"
        self.device = cfg.device
        self._centroid = CentroidTracker()

    def reset(self) -> None:
        """Forget tracker state (call before each new video)."""
        self._centroid.reset()
        try:
            self._model.predictor = None  # forces Ultralytics to rebuild its ByteTrack instance
        except Exception:
            pass

    def infer(self, frame_bgr: np.ndarray) -> List[TrackedDetection]:
        c = self.cfg
        common = dict(conf=c.confidence, iou=c.iou, imgsz=c.image_size, device=c.device,
                      classes=list(VEHICLE_CLASSES), verbose=False)
        if c.tracker == "bytetrack":
            results = self._model.track(frame_bgr, persist=True, tracker="bytetrack.yaml", **common)
        else:
            results = self._model.predict(frame_bgr, **common)
        dets = self._parse(results)
        return dets if c.tracker == "bytetrack" else self._centroid.update(dets)

    @staticmethod
    def _parse(results: Any) -> List[TrackedDetection]:
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        ids: List[Optional[int]] = (
            [int(i) for i in boxes.id.cpu().numpy()] if getattr(boxes, "id", None) is not None else [None] * len(cls)
        )
        out = []
        for b, cf, k, tid in zip(xyxy, conf, cls, ids):
            out.append(TrackedDetection(
                bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])), confidence=float(cf),
                class_id=int(k), label=VEHICLE_CLASSES.get(int(k), str(k)), track_id=tid))
        return out
