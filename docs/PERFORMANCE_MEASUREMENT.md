# How to measure performance honestly

This project contains **no pre-filled accuracy, FPS or latency numbers**. Measure them on your own hardware.

## Speed (FPS and latency)
1. Install and download the model (`scripts/setup_windows.ps1`).
2. Pick a representative video (same resolution you will deploy with).
3. Run:
   ```powershell
   python scripts\benchmark.py --video path\to\traffic.mp4 --max-seconds 30
   ```
4. Read the printed JSON, or open **Analytics > Measured performance** (the run is stored in SQLite).

| Field | Meaning |
|---|---|
| `processing_fps` | 1000 / mean per-frame pipeline time (preprocess + detect/track + rules + annotate + storage). Excludes video decoding and UI. |
| `end_to_end_fps` | Processed frames per wall-clock second, including decoding. |
| `mean/median/p95_total_ms` | Per-frame latency statistics. |
| `mean_*_ms` | Per-stage breakdown (find the bottleneck). |

The first 5 frames are excluded as warm-up. Report the machine (CPU model, RAM), OS, Python version, image size and
video resolution together with the numbers (`benchmark.py` records most of this). Repeat 3 times and report the range.

Comparing options (e.g. `--imgsz 640` vs `--imgsz 320`, `.pt` vs `.onnx`, `frame_stride` 1 vs 2): run the benchmark for each
and compare the measured numbers. Do not assume a speed-up.

## Detection / anomaly accuracy
Not computed by the app: it needs ground truth.
1. Choose test videos and manually label, with timestamps, every real stopped vehicle / wrong-way event.
2. Run the app, export events to CSV (Alert Management).
3. Match events to labels within a tolerance (e.g. +-3 s). Count true positives, false positives, false negatives.
4. Report precision = TP/(TP+FP) and recall = TP/(TP+FN), plus the number and type of videos, and the settings used.
5. State limits: small test set, camera angle, lighting, tuned thresholds.

Collision detection is not implemented, so no collision accuracy can be reported.
