import json
import os
import unittest
from datetime import datetime, timedelta

from tests.helpers import tmpdir
from traffic_anomaly import analytics
from traffic_anomaly.config import MqttConfig
from traffic_anomaly.config import RulesConfig
from traffic_anomaly.constants import *
from traffic_anomaly.db import EventDatabase
from traffic_anomaly.demo import seed_demo_history
from traffic_anomaly.mqtt_client import MqttPublisher
from traffic_anomaly.perf import PerfStats


class MqttTests(unittest.TestCase):
    def test_disabled_does_nothing(self):
        p = MqttPublisher(MqttConfig(enabled=False))
        self.assertEqual(p.publish_event({"a": 1}), "disabled")

    def test_unreachable_broker_falls_back_to_labelled_local_outbox(self):
        out = os.path.join(tmpdir(), "outbox.jsonl")
        p = MqttPublisher(MqttConfig(enabled=True, host="127.0.0.1", port=1, outbox_path=out))
        self.assertEqual(p.publish_event({"category": "wrong_way"}), "simulated_local")
        with open(out, encoding="utf-8") as f:
            line = json.loads(f.read().strip())
        self.assertFalse(line["transmitted"])
        self.assertEqual(line["payload"]["category"], "wrong_way")

    def test_no_fallback_means_failed(self):
        p = MqttPublisher(MqttConfig(enabled=True, host="127.0.0.1", port=1, simulate_if_unavailable=False))
        self.assertEqual(p.publish_event({}), "failed")


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.db = EventDatabase(os.path.join(tmpdir(), "a.db"))
        seed_demo_history(self.db, RulesConfig(), hours=48, now=datetime.now())

    def test_empty_frames_are_safe(self):
        e = EventDatabase(os.path.join(tmpdir(), "e.db"))
        a, s = e.list_alerts(), e.list_traffic_samples()
        k = analytics.kpi_summary(a, s)
        self.assertEqual(k["active_alerts"], 0)
        self.assertIsNone(k["vehicle_count"])
        for f in (analytics.category_distribution, analytics.severity_distribution, analytics.alerts_timeline):
            self.assertTrue(f(a).empty)
        self.assertTrue(analytics.vehicle_trend(s).empty)

    def test_kpis_and_distributions(self):
        a, s = self.db.list_alerts(), self.db.list_traffic_samples()
        k = analytics.kpi_summary(a, s)
        self.assertEqual(k["total_alerts"], len(a))
        self.assertEqual(k["active_alerts"], int(a["status"].isin([STATUS_NEW, STATUS_ACK]).sum()))
        self.assertEqual(int(analytics.category_distribution(a)["count"].sum()), len(a))
        self.assertFalse(analytics.vehicle_trend(s).empty)
        self.assertEqual(len(analytics.hourly_profile(s)), 24)


class PerfTests(unittest.TestCase):
    def test_summary_excludes_warmup_and_reports_none_when_empty(self):
        p = PerfStats(warmup_frames=2)
        self.assertIsNone(p.summary()["processing_fps"])
        for _ in range(12):
            p.add({"preprocess_ms": 1, "detect_track_ms": 20, "analysis_ms": 1, "annotate_ms": 2, "storage_ms": 1})
        s = p.summary()
        self.assertEqual(s["frames_processed"], 12)
        self.assertEqual(s["frames_measured"], 10)
        self.assertAlmostEqual(s["mean_total_ms"], 25.0)
        self.assertAlmostEqual(s["processing_fps"], 40.0)


if __name__ == "__main__":
    unittest.main()
