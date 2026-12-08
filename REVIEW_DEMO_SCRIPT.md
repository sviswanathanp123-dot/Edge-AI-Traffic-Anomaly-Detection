# Project review: demonstration script (about 10 minutes)

**Before the review:** run `scripts\setup_windows.ps1`, test with one real traffic clip, and run `python scripts\benchmark.py`
on it so you have *your own* measured numbers. Keep `data\traffic.db` backed up.

1. **Problem and scope (1 min).** Local traffic video analysis on a laptop; detects *candidates* for stopped vehicle, wrong-way
   movement and sustained high density. State up front: collision detection is not implemented.
2. **Start the app (30 s).** `streamlit run app.py`. Show the sidebar "Model: ready".
3. **Demo mode (2 min).** Dashboard > Demo data tools > *Seed simulated history*. Point out the amber "SIMULATED" warning and
   the Source column. Live Monitoring > *Demo mode* > Start: three candidates appear (stopped ~12 s, wrong-way ~15 s,
   density ~30 s of video time). Explain the red banner: boxes are scripted, not AI.
4. **Real video (3 min).** Live Monitoring > *Real video processing* > upload your MP4 > Start. Show boxes, class labels, track IDs
   and the measured processing FPS. Explain ByteTrack IDs.
5. **Rules and settings (1 min).** Settings: change expected direction / stationary duration / density threshold, save, rerun.
   Explain the cooldown (duplicate suppression).
6. **Alert workflow (1 min).** Alert Management: filter, open an event (snapshot), acknowledge, resolve, export CSV.
7. **Analytics and measured results (1 min).** Show Measured performance from `benchmark.py` and say what is *not* measured (accuracy).

## Likely questions - honest answers
* *Why not YOLO collision detection?* Needs labelled collision data and validation; not claimed.
* *Is the FPS real?* Yes, timer-measured on this machine; stored per run. Demo mode shows no FPS.
* *Why a false alarm on a queue?* Stopped vehicles in congestion look stationary; tune `stationary_seconds` or review manually.
* *Camera angle?* Rules use image coordinates; set the expected direction per camera. No calibration, so speed is px/s not km/h.
* *Edge hardware?* Runs on CPU; ONNX export script provided; Raspberry Pi / Jetson not tested here.
