"""Typed configuration with JSON persistence and validation."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .constants import DEFAULT_CONFIG_PATH, PROJECT_ROOT, USER_CONFIG_PATH

DIRECTIONS = ("left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top", "custom", "any")
SOURCE_TYPES = ("video_file", "camera", "stream_url")
TRACKERS = ("bytetrack", "centroid")
IMAGE_SIZES = (320, 416, 480, 640, 800, 960, 1280)


@dataclass
class SourceConfig:
    type: str = "video_file"       # video_file | camera | stream_url
    video_path: str = ""
    camera_index: int = 0
    stream_url: str = ""


@dataclass
class ModelConfig:
    weights_path: str = "models/yolov8n.pt"   # may also point to an exported .onnx file
    confidence: float = 0.35
    iou: float = 0.5
    image_size: int = 640
    device: str = "cpu"
    tracker: str = "bytetrack"                # bytetrack | centroid
    max_frame_width: int = 960                # frames are down-scaled to this width before inference
    frame_stride: int = 1                     # process every Nth frame (1 = every frame)


@dataclass
class RulesConfig:
    # Stopped vehicle
    stopped_enabled: bool = True
    stationary_seconds: float = 5.0
    stationary_move_ratio: float = 0.25       # max wander (fraction of vehicle size) to count as stationary
    # Wrong-way movement
    wrong_way_enabled: bool = True
    expected_direction: str = "left_to_right" # see DIRECTIONS; "any" disables the rule (two-way road)
    custom_angle_deg: float = 0.0             # image coordinates: 0 = right, 90 = down
    wrong_way_angle_deg: float = 120.0        # deviation from expected direction that counts as wrong-way
    wrong_way_window_s: float = 2.0
    wrong_way_min_displacement_ratio: float = 0.08  # fraction of frame width moved inside the window
    wrong_way_sustained_s: float = 1.0
    # Congestion / density
    congestion_enabled: bool = True
    density_threshold: int = 12               # vehicles in frame
    congestion_sustained_s: float = 8.0
    moderate_density_ratio: float = 0.5
    # General
    cooldown_s: float = 30.0                  # duplicate-alert suppression window
    track_timeout_s: float = 1.5


@dataclass
class StorageConfig:
    db_path: str = "data/traffic.db"
    save_snapshots: bool = True
    snapshot_dir: str = "data/snapshots"
    upload_dir: str = "data/uploads"
    sample_interval_s: float = 1.0
    max_upload_mb: int = 500


@dataclass
class MqttConfig:
    enabled: bool = False
    host: str = "localhost"
    port: int = 1883
    topic: str = "traffic/edge/events"
    client_id: str = "edge-ai-traffic-01"
    simulate_if_unavailable: bool = True      # write to a local outbox file if no broker is reachable
    outbox_path: str = "data/mqtt_outbox.jsonl"


@dataclass
class AppConfig:
    source: SourceConfig = field(default_factory=SourceConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    mqtt: MqttConfig = field(default_factory=MqttConfig)

    # ---- helpers -----------------------------------------------------------
    def resolve(self, relative: str, root: Path = PROJECT_ROOT) -> Path:
        p = Path(relative)
        return p if p.is_absolute() else (root / p)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def copy(self) -> "AppConfig":
        return copy.deepcopy(self)

    def validate(self) -> List[str]:
        """Return a list of human-readable problems (empty list = valid)."""
        e: List[str] = []
        s, m, r, st, q = self.source, self.model, self.rules, self.storage, self.mqtt

        if s.type not in SOURCE_TYPES:
            e.append(f"Source type must be one of {SOURCE_TYPES}.")
        if s.camera_index < 0 or s.camera_index > 20:
            e.append("Camera index must be between 0 and 20.")

        if not (0.05 <= m.confidence <= 0.95):
            e.append("Detection confidence must be between 0.05 and 0.95.")
        if not (0.1 <= m.iou <= 0.95):
            e.append("IoU threshold must be between 0.1 and 0.95.")
        if m.image_size < 160 or m.image_size > 1920 or m.image_size % 32 != 0:
            e.append("Image size must be a multiple of 32 between 160 and 1920.")
        if m.tracker not in TRACKERS:
            e.append(f"Tracker must be one of {TRACKERS}.")
        if not m.device.strip():
            e.append("Device must not be empty (use 'cpu' on a normal laptop).")
        if not m.weights_path.strip():
            e.append("Model weights path must not be empty.")
        if not (320 <= m.max_frame_width <= 3840):
            e.append("Max frame width must be between 320 and 3840.")
        if not (1 <= m.frame_stride <= 30):
            e.append("Frame stride must be between 1 and 30.")

        if not (1.0 <= r.stationary_seconds <= 600.0):
            e.append("Stationary duration must be between 1 and 600 seconds.")
        if not (0.02 <= r.stationary_move_ratio <= 1.0):
            e.append("Stationary movement ratio must be between 0.02 and 1.0.")
        if r.expected_direction not in DIRECTIONS:
            e.append(f"Expected direction must be one of {DIRECTIONS}.")
        if not (0.0 <= r.custom_angle_deg < 360.0):
            e.append("Custom angle must be in [0, 360).")
        if not (30.0 <= r.wrong_way_angle_deg <= 180.0):
            e.append("Wrong-way angle threshold must be between 30 and 180 degrees.")
        if not (0.5 <= r.wrong_way_window_s <= 30.0):
            e.append("Wrong-way window must be between 0.5 and 30 seconds.")
        if not (0.01 <= r.wrong_way_min_displacement_ratio <= 0.8):
            e.append("Wrong-way minimum displacement ratio must be between 0.01 and 0.8.")
        if not (0.0 <= r.wrong_way_sustained_s <= 30.0):
            e.append("Wrong-way sustained time must be between 0 and 30 seconds.")
        if not (2 <= r.density_threshold <= 500):
            e.append("Density threshold must be between 2 and 500 vehicles.")
        if not (0.0 <= r.congestion_sustained_s <= 600.0):
            e.append("Congestion sustained time must be between 0 and 600 seconds.")
        if not (0.05 <= r.moderate_density_ratio < 1.0):
            e.append("Moderate-density ratio must be in [0.05, 1.0).")
        if not (0.0 <= r.cooldown_s <= 3600.0):
            e.append("Alert cooldown must be between 0 and 3600 seconds.")
        if not (0.2 <= r.track_timeout_s <= 30.0):
            e.append("Track timeout must be between 0.2 and 30 seconds.")

        if not st.db_path.strip():
            e.append("Database path must not be empty.")
        if st.sample_interval_s < 0.2:
            e.append("Traffic sample interval must be at least 0.2 seconds.")
        if not (1 <= st.max_upload_mb <= 5000):
            e.append("Max upload size must be between 1 and 5000 MB.")

        if not (1 <= q.port <= 65535):
            e.append("MQTT port must be between 1 and 65535.")
        if q.enabled and not q.host.strip():
            e.append("MQTT host must not be empty when MQTT is enabled.")
        if q.enabled and not q.topic.strip():
            e.append("MQTT topic must not be empty when MQTT is enabled.")
        return e


# ---- (de)serialisation ------------------------------------------------------
def _merge(target: Any, data: Dict[str, Any]) -> None:
    """Overlay `data` onto a dataclass instance, coercing types and ignoring unknown keys."""
    for f in fields(target):
        if f.name not in data:
            continue
        current = getattr(target, f.name)
        value = data[f.name]
        if is_dataclass(current):
            if isinstance(value, dict):
                _merge(current, value)
            continue
        try:
            if isinstance(current, bool):
                if isinstance(value, bool):
                    setattr(target, f.name, value)
            elif isinstance(current, int):
                setattr(target, f.name, int(value))
            elif isinstance(current, float):
                setattr(target, f.name, float(value))
            else:
                setattr(target, f.name, str(value))
        except (TypeError, ValueError):
            continue  # keep default when the stored value is unusable


def config_from_dict(data: Dict[str, Any]) -> AppConfig:
    cfg = AppConfig()
    _merge(cfg, data)
    return cfg


def load_config(user_path: Optional[Path] = None, default_path: Optional[Path] = None) -> AppConfig:
    """Defaults in code -> config/default_config.json -> config/config.json (user overrides)."""
    cfg = AppConfig()
    for p in (default_path or DEFAULT_CONFIG_PATH, user_path or USER_CONFIG_PATH):
        try:
            if Path(p).is_file():
                _merge(cfg, json.loads(Path(p).read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue  # a corrupt file must never stop the app from starting
    return cfg


def save_config(cfg: AppConfig, path: Optional[Path] = None) -> Path:
    problems = cfg.validate()
    if problems:
        raise ValueError("Invalid configuration: " + "; ".join(problems))
    target = Path(path or USER_CONFIG_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    return target
