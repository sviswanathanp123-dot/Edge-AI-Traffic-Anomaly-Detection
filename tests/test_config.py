import json
import os
import unittest

from tests.helpers import tmpdir
from traffic_anomaly.config import AppConfig, load_config, save_config


class ConfigTests(unittest.TestCase):
    def test_defaults_are_valid(self):
        self.assertEqual(AppConfig().validate(), [])

    def test_validation_catches_bad_values(self):
        cfg = AppConfig()
        cfg.model.confidence = 1.5
        cfg.model.image_size = 650          # not a multiple of 32
        cfg.rules.expected_direction = "sideways"
        cfg.mqtt.port = 0
        problems = cfg.validate()
        self.assertGreaterEqual(len(problems), 4)

    def test_roundtrip_and_overlay(self):
        d = tmpdir()
        path = os.path.join(d, "config.json")
        cfg = AppConfig()
        cfg.rules.density_threshold = 20
        cfg.model.tracker = "centroid"
        save_config(cfg, path)
        loaded = load_config(user_path=path, default_path=os.path.join(d, "missing.json"))
        self.assertEqual(loaded.rules.density_threshold, 20)
        self.assertEqual(loaded.model.tracker, "centroid")

    def test_corrupt_file_does_not_crash(self):
        d = tmpdir()
        path = os.path.join(d, "config.json")
        with open(path, "w") as f:
            f.write("{not json")
        self.assertEqual(load_config(user_path=path).rules.density_threshold, AppConfig().rules.density_threshold)

    def test_bad_types_fall_back_to_defaults(self):
        d = tmpdir()
        path = os.path.join(d, "config.json")
        with open(path, "w") as f:
            json.dump({"model": {"confidence": "abc"}, "rules": {"stopped_enabled": "yes"}}, f)
        cfg = load_config(user_path=path)
        self.assertEqual(cfg.model.confidence, AppConfig().model.confidence)
        self.assertTrue(cfg.rules.stopped_enabled)

    def test_save_refuses_invalid(self):
        cfg = AppConfig()
        cfg.model.confidence = 0.0
        with self.assertRaises(ValueError):
            save_config(cfg, os.path.join(tmpdir(), "c.json"))


if __name__ == "__main__":
    unittest.main()
