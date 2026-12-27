"""Smoke test: build_app returns Tabs with four tabs (Train, E-SINDy, Test, Predict)."""
import unittest

from bokeh.models import Tabs

import SINDy_rebuild


class TestSmoke(unittest.TestCase):
    def test_build_app_returns_four_tabs(self):
        app = SINDy_rebuild.build_app()
        self.assertIsInstance(app, Tabs)
        self.assertEqual(len(app.tabs), 4)


if __name__ == "__main__":
    unittest.main()
