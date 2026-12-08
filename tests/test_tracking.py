import unittest

from tests.helpers import det
from traffic_anomaly.tracking import CentroidTracker


class TrackingTests(unittest.TestCase):
    def test_ids_persist_for_moving_vehicles(self):
        t = CentroidTracker()
        ids = []
        for i in range(10):
            out = t.update([det(None, 100 + i * 10, 100), det(None, 500 - i * 10, 300)])
            ids.append([o.track_id for o in out])
        self.assertTrue(all(x == ids[0] for x in ids))
        self.assertNotEqual(ids[0][0], ids[0][1])

    def test_new_vehicle_gets_new_id_and_lost_track_expires(self):
        t = CentroidTracker(max_missed_frames=2)
        a = t.update([det(None, 100, 100)])[0].track_id
        for _ in range(5):
            t.update([])
        b = t.update([det(None, 100, 100)])[0].track_id
        self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
