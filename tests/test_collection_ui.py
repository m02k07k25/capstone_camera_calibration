"""Exercise UI device ownership, calibration completion and cancellation without hardware."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from camera.calibration.capture import run_capture_pair
from camera.calibration.cli import build_parser
from collection.calibrate import calibrate
from collection.ui.controller import CollectionController
from config.settings import default_config
from tests.fakes import FakeCapture


class UIWorkflowTests(unittest.TestCase):
    def test_preview_error_releases_both_cameras(self):
        captures = [FakeCapture(), FakeCapture()]
        captures[1].retrieve = lambda: (False, None)
        controller = CollectionController()
        config = default_config()
        config["cameras"].update(width=64, height=48)
        with patch("collection.preview.open_camera", side_effect=[(c, "fake") for c in captures]):
            controller.start("preview", config, Path("config/collection.json"))
            controller.worker.join(3)
        self.assertFalse(controller.busy)
        result = controller.events.get_nowait()
        self.assertEqual(result["status"], "failed")
        self.assertTrue(all(not c.active for c in captures))

    def test_calibration_finish_button_saves_pairs_without_opencv_window(self):
        captures = [FakeCapture(), FakeCapture()]
        finish = threading.Event()
        updates = []
        observation = {"corners": np.float32([[[x, y]] for y in (10, 20) for x in (10, 20, 30, 40)]),
                       "ids": np.int32([[0], [1], [2], [3], [6], [7], [8], [9]]), "count": 8,
                       "marker_corners": [], "marker_ids": None}
        began = time.monotonic()

        def progress(value):
            updates.append(value)
            if value["saved_pairs"]:
                finish.set()
            elif time.monotonic() - began > 2:
                raise AssertionError("Calibration capture did not save a stable pair")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = build_parser().parse_args(["capture-pair", "--width", "64", "--height", "48",
                                             "--output-a", str(root / "a"), "--output-b", str(root / "b"),
                                             "--stable-seconds", "0.001"])
            with patch("camera.calibration.capture.open_camera", side_effect=[(c, "fake") for c in captures]), \
                 patch("camera.calibration.capture.detect_charuco", return_value=observation), \
                 patch("camera.calibration.capture.cv2.namedWindow") as native_window, \
                 redirect_stdout(io.StringIO()):
                result = run_capture_pair(args, preview=False, on_progress=progress, finish_event=finish)
            self.assertEqual(result, 0)
            native_window.assert_not_called()
            self.assertGreater(len(list((root / "a").glob("*.png"))), 0)
            self.assertEqual(len(list((root / "a").glob("*.png"))), len(list((root / "b").glob("*.png"))))
            self.assertTrue(all(not c.active for c in captures))

    def test_cancel_preserves_active_calibration(self):
        stop = threading.Event()
        stop.set()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            active = root / "outputs/collection_calibration/active.json"
            active.parent.mkdir(parents=True)
            active.write_text("previous calibration", encoding="utf-8")
            with self.assertRaises(InterruptedError):
                calibrate(default_config(), root / "config/collection.json", stop_event=stop, preview=False)
            self.assertEqual(active.read_text(encoding="utf-8"), "previous calibration")

    def test_demo_stop_never_opens_devices_or_records_files(self):
        controller = CollectionController(demo=True)
        with patch("collection.ui.controller.preview_cameras") as camera, patch("collection.ui.controller.record") as recorder:
            controller.start("record", default_config(), Path("config/collection.json"), duration=60)
            self.assertTrue(controller.busy)
            with self.assertRaises(RuntimeError):
                controller.start("preview", default_config(), Path("config/collection.json"))
            controller.stop()
            controller.worker.join(2)
            camera.assert_not_called()
            recorder.assert_not_called()
        self.assertFalse(controller.busy)
        result = controller.events.get_nowait()
        self.assertIsNone(result["session"])
        self.assertEqual(result["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
