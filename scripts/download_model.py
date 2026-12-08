"""Download YOLOv8n weights into models/ (needs internet once). Not run automatically by the app."""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "models" / "yolov8n.pt"


def main() -> int:
    if TARGET.exists():
        print(f"Already present: {TARGET}")
        return 0
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed. Run: pip install -r requirements.txt")
        return 1
    TARGET.parent.mkdir(exist_ok=True)
    cwd = os.getcwd()
    try:
        os.chdir(TARGET.parent)          # Ultralytics downloads into the current directory
        YOLO("yolov8n.pt")
    except Exception as exc:
        print(f"Download failed: {exc}\nDownload yolov8n.pt manually and place it in {TARGET.parent}")
        return 1
    finally:
        os.chdir(cwd)
    if not TARGET.exists():  # some versions store it in a settings directory instead
        for cand in (Path.home() / ".config" / "Ultralytics" / "yolov8n.pt", Path("yolov8n.pt")):
            if cand.exists():
                shutil.copy(cand, TARGET)
    print("OK:" if TARGET.exists() else "Could not locate downloaded file; place it manually:", TARGET)
    return 0 if TARGET.exists() else 1


if __name__ == "__main__":
    sys.exit(main())
