"""Optional MQTT event publisher with a local-outbox simulation mode.

Only event METADATA is sent (never video frames). If MQTT is disabled nothing happens. If it is
enabled but no broker is reachable (or paho-mqtt is not installed) and `simulate_if_unavailable`
is true, events are appended to a local JSONL outbox with "transmitted": false - they are clearly
NOT sent over a network.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from .config import MqttConfig
from .constants import PROJECT_ROOT

STATUS_DISABLED, STATUS_SENT, STATUS_SIMULATED, STATUS_FAILED = "disabled", "sent", "simulated_local", "failed"


class MqttPublisher:
    def __init__(self, cfg: MqttConfig, root: Path = PROJECT_ROOT):
        self.cfg = cfg
        self.outbox = Path(cfg.outbox_path) if Path(cfg.outbox_path).is_absolute() else root / cfg.outbox_path
        self._client: Any = None
        self._connect_failed = False
        self.last_error: Optional[str] = None
        self.sent = self.simulated = self.failed = 0

    def _connect(self) -> bool:
        if self._client is not None:
            return True
        if self._connect_failed:
            return False
        try:
            import paho.mqtt.client as mqtt
        except Exception as exc:
            self.last_error = f"paho-mqtt not installed ({exc})"
            self._connect_failed = True
            return False
        try:
            try:
                client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=self.cfg.client_id)  # paho 2.x
            except AttributeError:
                client = mqtt.Client(client_id=self.cfg.client_id)                                    # paho 1.x
            client.connect(self.cfg.host, self.cfg.port, keepalive=30)
            client.loop_start()
            self._client = client
            return True
        except Exception as exc:
            self.last_error = f"Cannot reach MQTT broker {self.cfg.host}:{self.cfg.port} ({exc})"
            self._connect_failed = True
            return False

    def publish_event(self, payload: Dict[str, Any]) -> str:
        if not self.cfg.enabled:
            return STATUS_DISABLED
        payload = {**payload, "device_id": self.cfg.client_id}
        body = json.dumps(payload, default=str)
        if self._connect():
            try:
                info = self._client.publish(self.cfg.topic, body, qos=1)
                info.wait_for_publish(timeout=2)
                self.sent += 1
                return STATUS_SENT
            except Exception as exc:
                self.last_error = f"Publish failed: {exc}"
        if self.cfg.simulate_if_unavailable:
            try:
                self.outbox.parent.mkdir(parents=True, exist_ok=True)
                with self.outbox.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"queued_at": datetime.now().isoformat(timespec="seconds"),
                                        "topic": self.cfg.topic, "transmitted": False,
                                        "payload": payload}) + "\n")
                self.simulated += 1
                return STATUS_SIMULATED
            except OSError as exc:
                self.last_error = f"Outbox write failed: {exc}"
        self.failed += 1
        return STATUS_FAILED

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            except Exception:
                pass
            self._client = None
