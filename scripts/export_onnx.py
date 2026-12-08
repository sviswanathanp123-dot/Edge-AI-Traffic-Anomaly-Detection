"""Optional: export YOLOv8n to ONNX (can be loaded by Ultralytics via onnxruntime on CPU).

    pip install onnx onnxruntime
    python scripts/export_onnx.py --imgsz 640
Then set Settings > Weights path to models/yolov8n.onnx. Speed-up is NOT assumed: benchmark both formats
with scripts/benchmark.py on your own machine and compare the measured numbers.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "yolov8n.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    if not Path(a.weights).is_file():
        sys.exit(f"Weights not found: {a.weights} (run scripts/download_model.py first)")
    from ultralytics import YOLO
    print("Exported:", YOLO(a.weights).export(format="onnx", imgsz=a.imgsz))
