import os
import unittest
from datetime import datetime

from tests.helpers import tmpdir
from traffic_anomaly.config import AppConfig
from traffic_anomaly.constants import *
from traffic_anomaly.db import EventDatabase
from traffic_anomaly.demo import DemoScene, seed_demo_history
from traffic_anomaly.pipeline import DemoRunner


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.db = EventDatabase(os.path.join(tmpdir(), "d.db"))
        self.cfg = AppConfig()
        self.cfg.storage.save_snapshots = False

    def test_scene_is_deterministic(self):
        a, b = DemoScene(), DemoScene()
        for _ in range(100):
            _, da, _ = a.step()
            _, db_, _ = b.step()
            self.assertEqual([d.bbox for d in da], [d.bbox for d in db_])

    def test_demo_triggers_all_three_rules_and_is_labelled_simulated(self):
        runner = DemoRunner(self.cfg, self.db)
        frames = sum(1 for _ in runner.frames())
        summary = runner.close()
        self.assertEqual(frames, runner.total_frames)
        df = self.db.list_alerts()
        self.assertEqual(set(df["category"]), set(CATEGORIES))
        self.assertEqual(set(df["data_source"]), {SRC_DEMO})
        self.assertEqual(len(self.db.list_perf_runs()), 0)      # simulated runs never stored as performance
        self.assertIn("frames_processed", summary)

    def test_seed_and_clear(self):
        info = seed_demo_history(self.db, hours=24, now=datetime(2026, 1, 2, 12, 0))
        self.assertGreater(info["samples"], 100)
        self.assertEqual(set(self.db.list_alerts()["data_source"]), {SRC_DEMO})
        self.db.clear_demo_data()
        self.assertTrue(self.db.list_alerts().empty)


if __name__ == "__main__":
    unittest.main()
