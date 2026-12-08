"""Measure real pipeline performance on a video file and store it (Analytics > Measured performance).

    python scripts/benchmark.py --video path\\to\\traffic.mp4 --max-seconds 30
Every figure printed is a timer measurement from THIS machine. Nothing is estimated.
"""
import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from traffic_anomaly.config import load_config  # noqa: E402
from traffic_anomaly.db import EventDatabase  # noqa: E402
from traffic_anomaly.detector import DetectorUnavailableError, ModelNotFoundError, YoloDetector  # noqa: E402
from traffic_anomaly.pipeline import VideoRunner  # noqa: E402
from traffic_anomaly.sources import SourceError  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--max-seconds", type=float, default=None, help="video seconds to process")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    a = ap.parse_args()

    cfg = load_config()
    if a.weights:
        cfg.model.weights_path = a.weights
    if a.imgsz:
        cfg.model.image_size = a.imgsz
    db = EventDatabase(cfg.resolve(cfg.storage.db_path))
    try:
        detector = YoloDetector(cfg.model)
        runner = VideoRunner(cfg, db, detector, override_path=a.video, max_seconds=a.max_seconds)
    except (ModelNotFoundError, DetectorUnavailableError, SourceError) as exc:
        sys.exit(str(exc))
    for _ in runner.frames():
        pass
    summary = runner.close()
    summary.update({"machine": platform.processor() or platform.machine(), "os": platform.platform(),
                    "python": platform.python_version(), "model": detector.name, "device": detector.device,
                    "image_size": cfg.model.image_size, "video": Path(a.video).name,
                    "measured_at": datetime.now().isoformat(timespec="seconds")})
    out = ROOT / "data" / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Saved:", path)
