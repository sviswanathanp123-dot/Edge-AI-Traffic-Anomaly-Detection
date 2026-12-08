import unittest

from tests.helpers import det
from traffic_anomaly.anomaly import AnomalyEngine, expected_vector, traffic_status
from traffic_anomaly.config import RulesConfig
from traffic_anomaly.constants import *

FW = 960


def run(engine, frames, fps=10.0):
    events = []
    for i, dets in enumerate(frames):
        events += engine.update(dets, i / fps, FW)
    return events


class AnomalyTests(unittest.TestCase):
    def test_normal_motion_no_events(self):
        e = AnomalyEngine(RulesConfig())
        frames = [[det(1, 50 + i * 12, 200)] for i in range(120)]   # 120 px/s left->right
        self.assertEqual(run(e, frames), [])

    def test_stopped_vehicle_detected_after_duration(self):
        r = RulesConfig(stationary_seconds=3.0)
        e = AnomalyEngine(r)
        frames = [[det(7, 400, 200)] for _ in range(60)]            # 6 s still
        ev = run(e, frames)
        self.assertEqual([x.category for x in ev], [CAT_STOPPED])
        self.assertEqual(ev[0].track_id, 7)
        self.assertGreaterEqual(ev[0].video_time_s, 3.0 * 0.8)

    def test_stopped_not_raised_too_early(self):
        e = AnomalyEngine(RulesConfig(stationary_seconds=5.0))
        self.assertEqual(run(e, [[det(7, 400, 200)] for _ in range(30)]), [])  # only 3 s

    def test_stopped_rule_can_be_disabled(self):
        e = AnomalyEngine(RulesConfig(stationary_seconds=2.0, stopped_enabled=False))
        self.assertEqual(run(e, [[det(7, 400, 200)] for _ in range(60)]), [])

    def test_wrong_way_detected(self):
        e = AnomalyEngine(RulesConfig(expected_direction="left_to_right"))
        frames = [[det(3, 900 - i * 11, 150)] for i in range(60)]   # right->left
        ev = run(e, frames)
        self.assertTrue(ev and ev[0].category == CAT_WRONG_WAY and ev[0].severity == SEV_HIGH)

    def test_correct_direction_not_flagged(self):
        e = AnomalyEngine(RulesConfig(expected_direction="left_to_right"))
        self.assertEqual(run(e, [[det(3, 50 + i * 11, 150)] for i in range(60)]), [])

    def test_any_direction_disables_wrong_way(self):
        e = AnomalyEngine(RulesConfig(expected_direction="any"))
        self.assertEqual(run(e, [[det(3, 900 - i * 11, 150)] for i in range(60)]), [])

    def test_vertical_and_custom_direction(self):
        e = AnomalyEngine(RulesConfig(expected_direction="top_to_bottom"))
        ev = run(e, [[det(4, 300, 500 - i * 8)] for i in range(60)])   # moving up
        self.assertTrue(any(x.category == CAT_WRONG_WAY for x in ev))
        v = expected_vector(RulesConfig(expected_direction="custom", custom_angle_deg=90))
        self.assertAlmostEqual(v[1], 1.0, places=6)

    def test_small_jitter_not_wrong_way(self):
        e = AnomalyEngine(RulesConfig(expected_direction="left_to_right"))
        frames = [[det(5, 400 - (i % 3), 200)] for i in range(60)]
        self.assertFalse(any(x.category == CAT_WRONG_WAY for x in run(e, frames)))

    def test_congestion_requires_sustained_density(self):
        r = RulesConfig(density_threshold=5, congestion_sustained_s=2.0)
        e = AnomalyEngine(r)
        crowd = [det(i, 50 + i * 80, 200 + (i % 2) * 50) for i in range(1, 7)]
        self.assertEqual(run(e, [crowd] * 10), [])                 # 1 s only
        e2 = AnomalyEngine(r)
        ev = run(e2, [crowd] * 40)
        self.assertEqual([x.category for x in ev], [CAT_CONGESTION])

    def test_duplicate_suppression_and_realert_after_cooldown(self):
        r = RulesConfig(stationary_seconds=2.0, cooldown_s=10.0)
        e = AnomalyEngine(r)
        ev = run(e, [[det(9, 400, 200)] for _ in range(200)])      # 20 s still, 10 fps
        self.assertEqual(len(ev), 2)                               # first alert, then one after cooldown
        self.assertGreater(e.suppressed_count, 10)
        self.assertGreaterEqual(ev[1].video_time_s - ev[0].video_time_s, 10.0)

    def test_track_timeout_clears_state(self):
        e = AnomalyEngine(RulesConfig(stationary_seconds=2.0, track_timeout_s=1.0))
        run(e, [[det(2, 400, 200)] for _ in range(10)])
        e.update([], 50.0, FW)
        self.assertEqual(e.snapshot(50.0), [])

    def test_untracked_detections_ignored_by_motion_rules_but_counted(self):
        e = AnomalyEngine(RulesConfig(density_threshold=3, congestion_sustained_s=0.5))
        dets = [det(None, 100 + i * 90, 100) for i in range(4)]
        ev = run(e, [dets] * 20)
        self.assertEqual([x.category for x in ev], [CAT_CONGESTION])

    def test_traffic_status_levels(self):
        r = RulesConfig(density_threshold=10, moderate_density_ratio=0.5)
        self.assertEqual(traffic_status(2, r), TRAFFIC_FREE)
        self.assertEqual(traffic_status(5, r), TRAFFIC_MODERATE)
        self.assertEqual(traffic_status(10, r), TRAFFIC_HEAVY)


if __name__ == "__main__":
    unittest.main()
