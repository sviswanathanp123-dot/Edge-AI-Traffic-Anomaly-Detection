# Architecture

![Pipeline](architecture_pipeline.svg)

## Components

```mermaid
flowchart LR
    subgraph Input
      V[Video file / MP4 upload]:::in
      C[Webcam / RTSP stream]:::in
      D[Demo scene - SIMULATED]:::sim
    end
    subgraph Edge["Local processing (this laptop)"]
      S[sources.py<br/>validate + open + frames]
      P[pipeline.py<br/>TrafficPipeline]
      Y[detector.py<br/>YOLOv8n + ByteTrack]
      T[tracking.py<br/>centroid fallback]
      A[anomaly.py<br/>AnomalyEngine rules]
      N[annotate.py]
      DB[(SQLite<br/>alerts, traffic_samples, perf_runs)]
      M[mqtt_client.py<br/>optional / local outbox]
    end
    subgraph UI["Streamlit UI (traffic_anomaly/ui)"]
      DA[Dashboard]
      LM[Live Monitoring]
      AD[Anomaly Detection]
      AM[Alert Management]
      AN[Analytics]
      ST[Settings]
    end
    V --> S
    C --> S
    S --> P
    D -->|simulated detections| P
    P --> Y
    Y -.-> T
    P --> A
    P --> N
    P --> DB
    P --> M
    DB --> DA & AD & AM & AN
    N --> LM
    ST --> CFG[(config/config.json)]
    CFG --> P
    classDef sim fill:#ffe8c2,stroke:#8a4b00
    classDef in fill:#e1ecfb,stroke:#1d4e89
```

## Sequence for one frame

```mermaid
sequenceDiagram
    participant R as Runner
    participant P as TrafficPipeline
    participant D as Detector
    participant E as AnomalyEngine
    participant DB as SQLite
    R->>P: frame, video_time
    P->>P: preprocess (resize)
    P->>D: infer(frame)
    D-->>P: boxes + track IDs
    P->>E: update(detections, t)
    E-->>P: events (after cooldown check)
    P->>P: annotate frame
    P->>DB: add_alert / add_traffic_sample
    P-->>R: FrameResult (annotated RGB frame)
```

## Database (SQLite, `data/traffic.db`)

```mermaid
erDiagram
    alerts {
      int id PK
      text created_at
      real video_time_s
      text category
      text severity
      text status
      int track_id
      real confidence
      text message
      text details_json
      text data_source "REAL_AI or SIMULATED_DEMO"
      text source_name
      text snapshot_path
      text acknowledged_at
      text resolved_at
      text operator_note
    }
    traffic_samples {
      int id PK
      text created_at
      real video_time_s
      int vehicle_count
      int unique_vehicles
      text traffic_status
      text data_source
      text source_name
    }
    perf_runs {
      int id PK
      text created_at
      text data_source
      text model_name
      int frames_processed
      real processing_fps
      real end_to_end_fps
      real mean_total_ms
      real p95_total_ms
    }
```

## Design decisions

* **Rules use video time**, not wall-clock time, so results do not depend on how fast the laptop runs.
* **Provenance is stored per row** (`data_source`). The UI can filter and label real vs simulated data.
* **Cooldown / duplicate suppression** lives in `AnomalyEngine` (per category + track ID).
* **Lazy `ultralytics` import** keeps rules, database, demo and tests usable without PyTorch.
* **Confidence column** is the mean *vehicle detector* confidence, not the probability that an incident happened.
