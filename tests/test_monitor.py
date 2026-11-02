"""Monitor recovery does not require connected USB devices or a desktop."""

import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from collection.monitor import MonitorCamera, dshow_device_names
from config.settings import default_config


class MonitorRecoveryTests(unittest.TestCase):
    def test_device_names_preserve_virtual_camera_index(self):
        output = '\n'.join(f'[dshow] "{name}" (video)' for name in (
            "Integrated Camera", "Virtual Camera", "USB Camera", "USB CAMERA"))
        output += '\n[dshow] "Microphone" (audio)'
        with patch("collection.monitor.shutil.which", return_value="ffmpeg"), \
                patch("collection.monitor.subprocess.run", return_value=Mock(stderr=output)):
            self.assertEqual(dshow_device_names(), {
                0: "Integrated Camera", 1: "Virtual Camera", 2: "USB Camera", 3: "USB CAMERA"})

    def test_camera_recovers_after_failed_reads_and_releases_both_handles(self):
        stopping = threading.Event()
        camera = MonitorCamera("a", default_config()["cameras"], stopping)
        disconnected, recovered = Mock(), Mock()
        disconnected.read.return_value = (False, None)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        def receive_frame():
            stopping.set()
            return True, frame

        recovered.read.side_effect = receive_frame
        with patch("collection.monitor.open_camera", side_effect=[
                (disconnected, "dshow"), (recovered, "dshow")]) as open_device, \
                patch("collection.monitor.configure_capture"), \
                patch.object(stopping, "wait", return_value=False):
            camera.run()

        latest, count, last_ns, error = camera.snapshot()
        self.assertIs(latest, frame)
        self.assertEqual(count, 1)
        self.assertGreater(last_ns, 0)
        self.assertEqual(error, "")
        self.assertEqual(open_device.call_count, 2)
        disconnected.release.assert_called_once()
        recovered.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
