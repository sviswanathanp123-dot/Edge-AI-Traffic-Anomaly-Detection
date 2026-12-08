# Edge-AI Traffic Anomaly Detection

B.Tech AI & Data Science mini project. Analyses traffic video **locally**, detects and tracks vehicles with
YOLOv8n + ByteTrack, applies interpretable rules and stores event metadata in SQLite. A Streamlit app provides the
dashboard, live monitoring, alert workflow, analytics and settings.

> **Important:** every event is a rule-based **candidate that needs human review**. **Collision detection is NOT
> implemented.** No accuracy, FPS or latency figures are bundled; measure them yourself
> ([docs/PERFORMANCE_MEASUREMENT.md](docs/PERFORMANCE_MEASUREMENT.md)).

## Real vs simulated vs measured

| Label | Meaning | Where it appears |
|---|---|---|
| `REAL_AI` | Real video frames + real YOLOv8 inference | Live Monitoring > Real video processing |
| `SIMULATED_DEMO` | Scripted synthetic scene or seeded history. **Not AI.** | Demo mode, "Seed simulated history" |
| Measured | Timer values recorded by the app (`perf_runs`) | Analytics > Measured performance |

Every row in the database carries its `data_source`; the sidebar filter and badges keep the two apart.

## Features
* **Dashboard** - vehicle count, active alerts, traffic status, recent events, trend charts.
* **Live Monitoring** - upload MP4 / video path / webcam / RTSP-HTTP URL; boxes, labels, track IDs, measured FPS; Demo mode.
* **Anomaly Detection** - stopped vehicle, wrong-way movement, sustained high density; current rule thresholds, per-track motion table.
* **Alert Management** - filter, acknowledge / resolve / re-open, operator notes, snapshot viewer, **CSV export**.
* **Analytics** - category / severity / status distributions, event trend, traffic trend, measured performance.
* **Settings** - confidence, IoU, image size, device, tracker, stationary duration, density threshold, expected direction,
  source, storage, optional MQTT. Validated and saved to `config/config.json`.
* **Reliability** - input validation, clear camera/stream errors, duplicate-alert cooldown, automatic DB creation,
  graceful handling of missing weights, simulated demo that needs no model.

## Install on Windows (VS Code)

Requirements: Windows 10/11, **Python 3.10-3.12** from python.org (tick "Add to PATH"), VS Code with the Python extension.

```powershell
# 1. Open the project folder in VS Code:  File > Open Folder > edge_ai_traffic_anomaly
# 2. Open a terminal: Terminal > New Terminal (PowerShell)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
py -3.11 -m venv .venv          # use `py -3.12` or `py -3.10` if that is what you have
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt          # large download (PyTorch); needs internet once
python scripts\download_model.py         # downloads yolov8n.pt into models\ (internet once)
python -m unittest discover -s tests -t . -v
streamlit run app.py
```

Or run `.\scripts\setup_windows.ps1` to do steps 2-5 automatically. In VS Code choose the interpreter
`.venv\Scripts\python.exe` (Ctrl+Shift+P > "Python: Select Interpreter"). Press F5 to launch with the debugger.

The app opens at http://localhost:8501.

**No model or internet yet?** Skip the download: Demo mode works immediately and the unit tests need only
`numpy`, `pandas`, `opencv-python`.

## Usage

1. **Demo (no AI)**: Dashboard > *Demo data tools* > *Seed simulated history*; Live Monitoring > *Demo mode* > Start.
2. **Real video**: Live Monitoring > *Real video processing* > upload an MP4 > Start. Use your own traffic clip, or one whose
   licence allows it; the repository ships none. Fixed, elevated camera angles work best.
3. **Review alerts**: Alert Management > select rows > Acknowledge / Resolve > Export filtered CSV.
4. **Tune**: Settings. Set *Expected lane direction* for your camera view (image coordinates; `any` disables wrong-way).
5. **Measure**: `python scripts\benchmark.py --video your.mp4 --max-seconds 30`.

## How the rules work (all thresholds configurable)

| Rule | Candidate is raised when |
|---|---|
| Stopped vehicle | A track stays within `stationary_move_ratio` x its own size for `stationary_seconds` of video time |
| Wrong-way | Over `wrong_way_window_s`, the track moves at least `min_displacement_ratio` of frame width at an angle >= `wrong_way_angle_deg` from the expected direction, sustained `wrong_way_sustained_s` |
| High density | Vehicles in view >= `density_threshold` for `congestion_sustained_s` |
| Duplicates | Same category + track suppressed for `cooldown_s` (congestion: one global key) |

Severity: wrong-way = High; stopped = Medium (High after 2x the duration); density = Medium (High at 1.5x threshold).
Traffic status (Free-flowing / Moderate / Heavy) is derived from the vehicle count only.

## Edge computing notes
* Everything runs locally on CPU (`device = cpu`). Video never leaves the machine.
* MQTT is optional (Settings). Only event metadata is published. With MQTT enabled but no broker, events go to
  `data/mqtt_outbox.jsonl` marked `"transmitted": false` (local simulation).
* **ONNX (optional, untested here):** `pip install onnx onnxruntime`, `python scripts\export_onnx.py`, then set the weights path
  to `models/yolov8n.onnx`. Benchmark both and compare measured numbers. Other accelerators (OpenVINO, TensorRT, Jetson, Raspberry Pi)
  would need their own export and testing; not included.
* Lower CPU load: smaller *inference image size*, *process every Nth frame*, smaller *max frame width*.

## Project layout
```
app.py                       Streamlit entry point
traffic_anomaly/
  config.py constants.py models.py        configuration and shared types
  sources.py                              video / camera / URL validation and frame iteration
  detector.py tracking.py                 YOLOv8 + ByteTrack (Ultralytics), centroid fallback
  anomaly.py                              rule engine, cooldown, traffic status
  pipeline.py                             pipeline + VideoRunner / DemoRunner
  demo.py                                 SIMULATED scene and seeded history
  db.py analytics.py perf.py mqtt_client.py annotate.py
  ui/                                     Streamlit pages
config/default_config.json   scripts/   docs/   tests/   models/   data/
```
Architecture diagrams: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Review walkthrough: [docs/REVIEW_DEMO_SCRIPT.md](docs/REVIEW_DEMO_SCRIPT.md).

## Tests
```powershell
python -m unittest discover -s tests -t . -v
```
Covers config validation, SQLite operations and CSV export, tracker, all three rules plus cooldown, demo determinism, the
video pipeline (with a scripted stand-in detector, not an AI model), input validation, MQTT fallback, analytics and a
UI smoke test using a fake Streamlit.

## Known limitations
* Rules operate in image coordinates; no camera calibration (speed is px/s). Direction must be set per camera view.
* Stopped vehicles in a queue can raise stopped-vehicle candidates; review manually or tune thresholds.
* Track-ID switches or lost tracks can delay or duplicate candidates. Unique-vehicle counts can over-count.
* Detection quality depends on lighting, angle and resolution. YOLOv8n trades accuracy for speed.
* Accuracy is not evaluated by the app (needs labelled data).
* Developed and tested in a sandbox without Streamlit, Ultralytics, PyTorch or a camera: real YOLO inference, the Streamlit
  UI in a browser, webcam/RTSP and ONNX export have **not** been run by the author. Report any error you meet.
