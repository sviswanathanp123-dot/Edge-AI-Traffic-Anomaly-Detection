"""Run every page's render() against a fake Streamlit (and a stub Plotly if it is not installed)."""
import importlib
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import cv2  # noqa: F401  (import heavy libs BEFORE patching sys.modules)
import numpy  # noqa: F401
import pandas  # noqa: F401

import traffic_anomaly.analytics, traffic_anomaly.config, traffic_anomaly.db, traffic_anomaly.demo  # noqa: F401,E401
import traffic_anomaly.detector, traffic_anomaly.pipeline, traffic_anomaly.sources  # noqa: F401,E401
from tests import fake_streamlit
from tests.helpers import tmpdir

UI_MODULES = ["compat", "styles", "charts", "dashboard", "live", "anomaly_page", "alerts_page",
              "analytics_page", "settings_page"]


class UiSmokeTests(unittest.TestCase):
    def _load(self, clicked=()):
        fake = fake_streamlit.build(clicked)
        mods = {"streamlit": fake}
        try:
            import plotly  # noqa: F401
        except ImportError:
            for n in ("plotly", "plotly.express", "plotly.graph_objects"):
                mods[n] = MagicMock()
        for k in [k for k in sys.modules if k.startswith("traffic_anomaly.ui")]:
            del sys.modules[k]
        patcher = patch.dict(sys.modules, mods)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(lambda: [sys.modules.pop(k) for k in list(sys.modules) if k.startswith("traffic_anomaly.ui")])
        loaded = {n: importlib.import_module(f"traffic_anomaly.ui.{n}") for n in UI_MODULES}
        from traffic_anomaly.config import AppConfig
        cfg = AppConfig()
        cfg.storage.db_path = os.path.join(tmpdir(), "ui.db")
        cfg.storage.snapshot_dir = os.path.join(tmpdir(), "snaps")
        fake.session_state["cfg"] = cfg
        return fake, loaded

    def test_all_pages_render_on_empty_database(self):
        _, ui = self._load()
        for name in ("dashboard", "live", "anomaly_page", "alerts_page", "analytics_page", "settings_page"):
            ui[name].render()

    def test_pages_render_after_seeding_and_demo_run(self):
        fake, ui = self._load(clicked=("Seed simulated history (72 h)",))
        ui["dashboard"].render()
        # run the simulated demo through the Live page
        fake.button = lambda label, *a, **k: label == "Start"
        fake.radio = lambda label, options, index=0, **k: ("Demo mode (SIMULATED, no AI)" if label == "Mode"
                                                          else list(options)[index])
        ui["live"].render()
        fake.button = lambda *a, **k: False
        for name in ("dashboard", "anomaly_page", "alerts_page", "analytics_page"):
            ui[name].render()
        self.assertTrue(ui["compat"].get_db().list_alerts().shape[0] >= 3)


if __name__ == "__main__":
    unittest.main()
