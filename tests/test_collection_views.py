"""Check view-to-application wiring without opening physical devices."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import tkinter as tk
except ImportError:
    tk = None

from config.settings import default_config, write_json


@unittest.skipIf(tk is None, "Tkinter is unavailable")
class CollectionViewTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"No display for Tk: {exc}")
        self.root.withdraw()
        self.directory = tempfile.TemporaryDirectory()
        self.config_path = Path(self.directory.name) / "config/collection.json"
        write_json(self.config_path, default_config())
        from collection.ui.app import CollectionApp
        with patch("serial.tools.list_ports.comports", return_value=[]):
            self.app = CollectionApp(self.root, self.config_path, demo=True)

    def tearDown(self):
        for callback in self.root.tk.call("after", "info"):
            self.root.after_cancel(callback)
        self.root.destroy()
        self.directory.cleanup()

    def test_settings_callback_updates_demo_without_writing_file(self):
        original = self.config_path.read_bytes()
        self.app.settings.fields["gateway.port"][0].set("COM99")
        self.app.settings.save_button.invoke()
        self.assertEqual(self.app.config["gateway"]["port"], "COM99")
        self.assertEqual(self.config_path.read_bytes(), original)

    def test_single_camera_ui_skips_calibration_and_forwards_laptop_options(self):
        self.app.demo = False
        self.app.dashboard.single_camera.set(True)
        self.app.dashboard.required_nodes.set("2")
        self.app.ports = {self.app.config["gateway"]["port"]: "test gateway"}
        with patch("collection.ui.app.validate_calibration") as calibration, \
             patch.object(self.app, "refresh_ports"), \
             patch.object(self.app.controller, "start") as start:
            self.app.request("record")
        calibration.assert_not_called()
        self.assertTrue(start.call_args.kwargs["single_camera"])
        self.assertEqual(start.call_args.kwargs["required_nodes"], 2)

    def test_calibration_finish_control_tracks_required_pair_count(self):
        dashboard = self.app.dashboard
        minimum = self.app.config["calibration"]["min_views"]
        payload = {"phase": "calibration_capture", "saved_pairs": minimum - 1, "common_corners": 24}
        self.app.update_progress(payload)
        self.assertEqual(dashboard.calibrate_button.cget("state"), "disabled")
        payload["saved_pairs"] = minimum
        self.app.update_progress(payload)
        self.assertEqual(dashboard.calibrate_button.cget("state"), "normal")
        dashboard.calibrate_button.invoke()
        self.assertTrue(self.app.controller.finish_event.is_set())
        self.assertEqual(dashboard.calibrate_button.cget("state"), "disabled")
        self.assertTrue(hasattr(dashboard, "stop_button"))


if __name__ == "__main__":
    unittest.main()
