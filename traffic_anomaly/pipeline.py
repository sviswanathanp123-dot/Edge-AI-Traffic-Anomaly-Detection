"""Pipeline: frame -> preprocess -> detect/track -> motion & density rules -> store -> annotate.

Two runners share the same TrafficPipeline:
  * VideoRunner - real video/camera frames + a real detector (data_source = REAL_AI)
  * DemoRunner  - the scripted simulated scene          (data_source = SIMULATED_DEMO)
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Set

import cv2
import numpy as np

from . import annotate
from .anomaly import AnomalyEngine, traffic_status
from .config import AppConfig
from .constants import PROJECT_ROOT, REVIEW_NOTICE, SRC_DEMO, SRC_REAL
from .db import EventDatabase
from .demo import DEMO_BANNER, DemoScene
from .detector import Detector
from .models import AnomalyEvent, FrameResult, TrackedDetection
from .mqtt_client import MqttPublisher
from .perf import PerfStats
from .sources import OpenedSource, iter_frames, open_source


class TrafficPipeline:
    def __init__(
        self,
        cfg: AppConfig,
        db: EventDatabase,
        detector: Optional[Detector],
        data_source: str,
        source_name: str,
        mqtt: Optional[MqttPublisher] = None,
        resize: bool = True,
        wall_clock: Optional[Callable[[float], datetime]] = None,
        root: Path = PROJECT_ROOT,
    ):
        self.cfg, self.db, self.detector = cfg, db, detector
        self.data_source, self.source_name = data_source, source_name
        self.mqtt, self.resize, self.root = mqtt, resize, root
        self._wall_clock = wall_clock or (lambda t: datetime.now())
        self.engine = AnomalyEngine(cfg.rules)
        self.perf = PerfStats()
        self._unique_ids: Set[int] = set()
        self._last_sample_t: Optional[float] = None
        self.events_emitted: List[AnomalyEvent] = []
        self.last_track_snapshot: List[Dict[str, Any]] = []

    # ---- stages -----------------------------------------------------------------
    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        max_w = self.cfg.model.max_frame_width
        if self.resize and frame.shape[1] > max_w:
            scale = max_w / frame.shape[1]
            return cv2.resize(frame, (max_w, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        return frame

    def _save_snapshot(self, img: np.ndarray, ev: AnomalyEvent) -> Optional[str]:
        try:
            d = self.cfg.resolve(self.cfg.storage.snapshot_dir, self.root)
            d.mkdir(parents=True, exist_ok=True)
            name = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{ev.category}.jpg"
            path = d / name
            return str(path) if cv2.imwrite(str(path), img) else None
        except OSError:
            return None

    # ---- main entry ---------------------------------------------------------------
    def process_frame(self, frame_bgr: np.ndarray, t_s: float, frame_index: int = 0,
                      detections: Optional[List[TrackedDetection]] = None) -> FrameResult:
        tm: Dict[str, float] = {}
        c = time.perf_counter

        t0 = c()
        frame = self._preprocess(frame_bgr)
        tm["preprocess_ms"] = (c() - t0) * 1000

        t0 = c()
        if detections is None:
            if self.detector is None:
                raise RuntimeError("No detector available for real processing.")
            dets = self.detector.infer(frame)
        else:
            dets = detections  # simulated detections (demo mode)
        tm["detect_track_ms"] = (c() - t0) * 1000

        t0 = c()
        events = self.engine.update(dets, t_s, frame.shape[1])
        count = len(dets)
        status = traffic_status(count, self.cfg.rules)
        self._unique_ids.update(d.track_id for d in dets if d.track_id is not None)
        flags = self.engine.active_flags()
        self.last_track_snapshot = self.engine.snapshot(t_s)
        tm["analysis_ms"] = (c() - t0) * 1000

        t0 = c()
        simulated = self.data_source == SRC_DEMO
        hud = [f"Vehicles: {count} | Traffic: {status}"]
        if simulated:
            hud.insert(0, "MODE: SIMULATED DEMO (no AI inference)")
        else:
            hud.insert(0, f"{getattr(self.detector, 'name', 'detector')} | {getattr(self.detector, 'device', 'cpu')}")
            hud.append(f"Processing FPS (measured): {self.perf.live_fps():.1f}")
        hud.append(f"t={t_s:6.1f}s  candidates need human review")
        annotated = annotate.draw(frame, dets, flags, hud, self.cfg.rules, DEMO_BANNER if simulated else None)
        tm["annotate_ms"] = (c() - t0) * 1000

        t0 = c()
        for ev in events:
            ev.data_source = self.data_source
            snap = self._save_snapshot(annotated, ev) if self.cfg.storage.save_snapshots else None
            ev.alert_id = self.db.add_alert(ev, source_name=self.source_name, snapshot_path=snap,
                                            created_at=self._wall_clock(t_s))
            self.events_emitted.append(ev)
            if self.mqtt is not None:
                self.mqtt.publish_event({
                    "event_id": ev.alert_id, "category": ev.category, "severity": ev.severity,
                    "track_id": ev.track_id, "video_time_s": ev.video_time_s, "message": ev.message,
                    "data_source": self.data_source, "source_name": self.source_name,
                    "requires_human_review": True,
                })
        if self._last_sample_t is None or t_s < self._last_sample_t or \
                t_s - self._last_sample_t >= self.cfg.storage.sample_interval_s:
            self._last_sample_t = t_s
            self.db.add_traffic_sample(count, status, self.data_source, self.source_name,
                                       video_time_s=round(t_s, 2), unique_vehicles=len(self._unique_ids),
                                       created_at=self._wall_clock(t_s))
        tm["storage_ms"] = (c() - t0) * 1000

        self.perf.add(tm)
        return FrameResult(
            frame_rgb=cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), frame_index=frame_index, t_s=t_s,
            detections=dets, events=events, vehicle_count=count, traffic_status=status,
            fps=0.0 if simulated else self.perf.live_fps(), timings_ms=tm, flags=flags)

    def finalize(self, notes: str = "") -> Dict[str, Any]:
        """Persist MEASURED performance for real runs. Simulated runs are not stored as performance."""
        summary = self.perf.summary()
        if self.data_source == SRC_REAL and summary.get("frames_measured"):
            self.db.add_perf_run(summary, SRC_REAL, self.source_name,
                                 model_name=getattr(self.detector, "name", ""),
                                 device=getattr(self.detector, "device", ""), notes=notes)
        return summary


class VideoRunner:
    """Real input + real detector. Construction validates the source, so errors surface immediately."""

    def __init__(self, cfg: AppConfig, db: EventDatabase, detector: Detector,
                 override_path: Optional[str] = None, max_seconds: Optional[float] = None,
                 root: Path = PROJECT_ROOT):
        self.cfg, self.max_seconds = cfg, max_seconds
        self.opened: OpenedSource = open_source(cfg.source, override_path, root)
        detector.reset()
        mqtt = MqttPublisher(cfg.mqtt, root) if cfg.mqtt.enabled else None
        self.mqtt = mqtt
        self.pipeline = TrafficPipeline(cfg, db, detector, SRC_REAL, self.opened.label, mqtt, root=root)
        self.stopped_early = True

    @property
    def total_frames(self) -> int:
        return self.opened.total_frames

    def frames(self, should_stop: Optional[Callable[[], bool]] = None) -> Iterator[FrameResult]:
        for frame, t, idx in iter_frames(self.opened, self.cfg.model.frame_stride, should_stop, self.max_seconds):
            yield self.pipeline.process_frame(frame, t, idx)
        self.stopped_early = False

    def close(self) -> Dict[str, Any]:
        self.opened.release()
        if self.mqtt:
            self.mqtt.close()
        return self.pipeline.finalize("stopped early" if self.stopped_early else "completed")


class DemoRunner:
    """Scripted simulated scene. Never touches a model or camera."""

    def __init__(self, cfg: AppConfig, db: EventDatabase, fps: float = 15.0, duration_s: float = 45.0,
                 root: Path = PROJECT_ROOT):
        self.cfg = cfg
        self.scene = DemoScene(fps=fps, duration_s=duration_s)
        start = datetime.now()
        # Stamp rows with a simulated clock so charts spread over the scene's duration.
        self.pipeline = TrafficPipeline(cfg, db, None, SRC_DEMO, "demo-scripted-scene", None, resize=False,
                                        wall_clock=lambda t: start + timedelta(seconds=t), root=root)

    @property
    def total_frames(self) -> int:
        return self.scene.total_frames

    def frames(self, should_stop: Optional[Callable[[], bool]] = None) -> Iterator[FrameResult]:
        while not self.scene.done:
            if should_stop and should_stop():
                return
            frame, dets, t = self.scene.step()
            yield self.pipeline.process_frame(frame, t, self.scene.frame_idx, detections=dets)

    def close(self) -> Dict[str, Any]:
        return self.pipeline.finalize()
