import os
import unittest

from tests.helpers import tmpdir
from traffic_anomaly.constants import *
from traffic_anomaly.db import EventDatabase, alerts_to_csv_bytes, export_alerts_csv
from traffic_anomaly.models import AnomalyEvent


def ev(cat=CAT_STOPPED, sev=SEV_MEDIUM, src=SRC_REAL, tid=1):
    return AnomalyEvent(cat, sev, f"test {cat}", 1.5, tid, 0.8, {"k": 1}, src)


class DbTests(unittest.TestCase):
    def setUp(self):
        self.db = EventDatabase(os.path.join(tmpdir(), "sub", "t.db"))

    def test_initialize_idempotent_and_tables(self):
        self.db.initialize()
        self.assertEqual(self.db.table_names(), ["alerts", "perf_runs", "traffic_samples"])

    def test_add_filter_and_status_flow(self):
        a = self.db.add_alert(ev(), "vid.mp4")
        b = self.db.add_alert(ev(CAT_WRONG_WAY, SEV_HIGH), "vid.mp4")
        self.db.add_alert(ev(CAT_CONGESTION, src=SRC_DEMO), "demo")
        self.assertEqual(len(self.db.list_alerts()), 3)
        self.assertEqual(len(self.db.list_alerts(categories=[CAT_WRONG_WAY])), 1)
        self.assertEqual(len(self.db.list_alerts(data_sources=[SRC_DEMO])), 1)
        self.assertEqual(len(self.db.list_alerts(categories=[])), 0)
        self.assertEqual(len(self.db.list_alerts(search="wrong")), 1)
        self.assertEqual(self.db.count_active(), 3)
        self.assertEqual(self.db.update_status([a], STATUS_ACK, "looking"), 1)
        self.assertEqual(self.db.get_alert(a)["status"], STATUS_ACK)
        self.assertIsNotNone(self.db.get_alert(a)["acknowledged_at"])
        self.db.update_status([a, b], STATUS_RESOLVED)
        self.assertEqual(self.db.get_alert(b)["status"], STATUS_RESOLVED)
        self.assertIsNotNone(self.db.get_alert(b)["resolved_at"])
        self.assertEqual(self.db.count_active(), 1)
        self.assertEqual(self.db.get_alert(a)["operator_note"], "looking")

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            self.db.update_status([1], "Bogus")
        with self.assertRaises(ValueError):
            self.db.add_alert(ev(src="MADE_UP"))

    def test_csv_export(self):
        self.db.add_alert(ev(), "x")
        df = self.db.list_alerts()
        data = alerts_to_csv_bytes(df)
        self.assertIn(b"category", data)
        p = export_alerts_csv(df, os.path.join(tmpdir(), "out.csv"))
        self.assertTrue(p.exists())

    def test_clear_demo_data_only_removes_demo(self):
        self.db.add_alert(ev(src=SRC_REAL), "real")
        self.db.add_alert(ev(src=SRC_DEMO), "demo")
        self.db.add_traffic_sample(3, TRAFFIC_FREE, SRC_DEMO)
        self.db.add_traffic_sample(4, TRAFFIC_FREE, SRC_REAL)
        removed = self.db.clear_demo_data()
        self.assertEqual(removed["alerts"], 1)
        self.assertEqual(len(self.db.list_alerts()), 1)
        self.assertEqual(len(self.db.list_traffic_samples()), 1)

    def test_perf_run_roundtrip(self):
        self.db.add_perf_run({"frames_processed": 10, "processing_fps": 12.5}, SRC_REAL, "v.mp4", "m", "cpu")
        df = self.db.list_perf_runs()
        self.assertEqual(float(df.iloc[0]["processing_fps"]), 12.5)


if __name__ == "__main__":
    unittest.main()
