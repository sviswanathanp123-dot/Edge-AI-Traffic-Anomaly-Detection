"""Shared constants: paths, category names, severities, data-source labels."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default_config.json"
USER_CONFIG_PATH = CONFIG_DIR / "config.json"

# --- Where did a row of data come from? Never mix these up in the UI. -------
SRC_REAL = "REAL_AI"            # produced by real video + real YOLO inference
SRC_DEMO = "SIMULATED_DEMO"     # produced by the scripted demo scene / seeded demo history
DATA_SOURCES = (SRC_REAL, SRC_DEMO)
DATA_SOURCE_LABELS = {SRC_REAL: "Real AI inference", SRC_DEMO: "Simulated demo"}

# --- Anomaly categories (all are *candidates* needing human review) ---------
CAT_STOPPED = "stopped_vehicle"
CAT_WRONG_WAY = "wrong_way"
CAT_CONGESTION = "congestion"
CATEGORIES = (CAT_STOPPED, CAT_WRONG_WAY, CAT_CONGESTION)
CATEGORY_LABELS = {
    CAT_STOPPED: "Stopped vehicle (candidate)",
    CAT_WRONG_WAY: "Wrong-way movement (candidate)",
    CAT_CONGESTION: "High traffic density (candidate)",
}

SEV_LOW, SEV_MEDIUM, SEV_HIGH = "Low", "Medium", "High"
SEVERITIES = (SEV_LOW, SEV_MEDIUM, SEV_HIGH)

STATUS_NEW, STATUS_ACK, STATUS_RESOLVED = "New", "Acknowledged", "Resolved"
ALERT_STATUSES = (STATUS_NEW, STATUS_ACK, STATUS_RESOLVED)

TRAFFIC_FREE, TRAFFIC_MODERATE, TRAFFIC_HEAVY = "Free-flowing", "Moderate", "Heavy"

# COCO class ids used as "vehicles" for YOLOv8 models trained on COCO.
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

REVIEW_NOTICE = (
    "All events are rule-based CANDIDATES produced from detections and tracks. "
    "They require human review and are not confirmed incidents."
)
