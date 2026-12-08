import os
import unittest

import cv2

from tests.helpers import ScriptedDetector, tmpdir, write_test_video
from traffic_anomaly.config import AppConfig
from traffic_anomaly.constants import *
from traffic_anomaly.db import EventDatabase
from traffic_anomaly.detector import ModelNotFoundError, YoloDetector, check_model_status
from traffic_anomaly.pipeline import VideoRunner
from traffic_anomaly.sources import SourceError, open_source, save_upload, validate_stream_url


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.dir = tmpdir()
        self.video = os.path.join(self.dir, "t.mp4")
        self.has_video = write_test_video(self.video, frames=80, fps=10)
        self.db = EventDatabase(os.path.join(self.dir, "p.db"))
        self.cfg = AppConfig()
        self.cfg.storage.snapshot_dir = os.path.join(self.dir, "snaps")
        self.cfg.rules.stationary_seconds = 3.0
        self.cfg.source.type = "video_file"

    def test_end_to_end_with_scripted_detector(self):
        if not self.has_video:
            self.skipTest("mp4v codec unavailable")
        det = ScriptedDetector()
        runner = VideoRunner(self.cfg, self.db, det, override_path=self.video)
        n = sum(1 for _ in runner.frames())
        summary = runner.close()
        self.assertEqual(n, 80)
        self.assertEqual(det.calls, 80)
        alerts = self.db.list_alerts()
        self.assertEqual(list(alerts["category"]), [CAT_STOPPED])
        self.assertTrue(os.path.isfile(alerts.iloc[0]["snapshot_path"]))   # snapshot saved
        self.assertGreaterEqual(len(self.db.list_traffic_samples()), 7)    # ~1 sample / video second
        self.assertEqual(summary["frames_processed"], 80)
        self.assertEqual(len(self.db.list_perf_runs()), 1)                 # measured run stored

    def test_frame_stride(self):
        if not self.has_video:
            self.skipTest("mp4v codec unavailable")
        self.cfg.model.frame_stride = 4
        det = ScriptedDetector()
        runner = VideoRunner(self.cfg, self.db, det, override_path=self.video)
        n = sum(1 for _ in runner.frames())
        runner.close()
        self.assertEqual(n, 20)

    def test_large_frames_are_downscaled(self):
        if not self.has_video:
            self.skipTest("mp4v codec unavailable")
        self.cfg.model.max_frame_width = 320
        big = os.path.join(self.dir, "big.mp4")
        if not write_test_video(big, frames=5, size=(640, 480)):
            self.skipTest("codec")
        runner = VideoRunner(self.cfg, self.db, ScriptedDetector(), override_path=big)
        res = next(runner.frames())
        self.assertEqual(res.frame_rgb.shape[1], 320)
        runner.close()

    def test_missing_video_and_bad_inputs(self):
        with self.assertRaises(SourceError):
            open_source(self.cfg.source, override_path=os.path.join(self.dir, "nope.mp4"))
        with self.assertRaises(SourceError):
            open_source(self.cfg.source, override_path="")
        bad = os.path.join(self.dir, "bad.mp4")
        with open(bad, "wb") as f:
            f.write(b"not a video")
        with self.assertRaises(SourceError):
            open_source(self.cfg.source, override_path=bad)
        txt = os.path.join(self.dir, "a.txt")
        open(txt, "w").close()
        with self.assertRaises(SourceError):
            open_source(self.cfg.source, override_path=txt)

    def test_stream_url_validation(self):
        for bad in ("", "ftp://x/y", "rtsp://"):
            with self.assertRaises(SourceError):
                validate_stream_url(bad)
        validate_stream_url("rtsp://user:pw@192.168.1.5:554/stream")

    def test_save_upload_validation(self):
        d = __import__("pathlib").Path(self.dir)
        with self.assertRaises(SourceError):
            save_upload(b"x", "evil.exe", d, 10)
        with self.assertRaises(SourceError):
            save_upload(b"", "a.mp4", d, 10)
        with self.assertRaises(SourceError):
            save_upload(b"x" * (2 * 1024 * 1024), "a.mp4", d, 1)
        p = save_upload(b"abc", "../../my clip.mp4", d, 10)
        self.assertEqual(p.parent, d)            # path traversal neutralised
        self.assertEqual(p.name, "my_clip.mp4")

    def test_missing_weights_is_graceful(self):
        self.cfg.model.weights_path = os.path.join(self.dir, "missing.pt")
        with self.assertRaises(ModelNotFoundError) as cm:
            YoloDetector(self.cfg.model)
        self.assertIn("download_model.py", str(cm.exception))
        status = check_model_status(self.cfg)
        self.assertFalse(status["weights_found"])
        self.assertFalse(status["ready"])

    def test_unreachable_camera_gives_clear_error(self):
        self.cfg.source.type = "camera"
        self.cfg.source.camera_index = 9
        with self.assertRaises(SourceError) as cm:
            open_source(self.cfg.source)
        self.assertIn("Camera", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
