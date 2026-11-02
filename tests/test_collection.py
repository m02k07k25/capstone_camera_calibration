"""Hardware-free timing, calibration, overload and end-to-end recording checks."""

from __future__ import annotations

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from collection.calibrate import calibrate, validate_calibration
from config.settings import default_config, load_config, write_json
from collection.process import pair_frames, VideoReader
from collection.protocol import ClockModel, LineFramer, parse_data, parse_health
from collection.record import record
from tests.fakes import FakeCapture, FakeSerial


class ProtocolTests(unittest.TestCase):
    def test_serial_timeout_does_not_end_a_line(self):
        framer = LineFramer()
        self.assertEqual(framer.feed(b"DATA,1,2"), [])
        self.assertEqual(framer.feed(b",3\r"), [])
        self.assertEqual(framer.feed(b"\nhello\nnext"), ["DATA,1,2,3", "hello"])
        self.assertEqual(framer.feed(b" line\n"), ["next line"])

    def test_oversized_line_recovers_at_next_newline(self):
        framer = LineFramer(10)
        self.assertEqual(framer.feed(b"a" * 20), [])
        self.assertEqual(framer.feed(b"\nOK\n"), ["OK"])
        self.assertEqual(framer.oversized, 1)

    def test_raw_csv_validation_and_unsigned_wrap(self):
        line = "DATA,8,4294967295,10,20,4294967295,-1,-32768,32767,0,1,2,3"
        self.assertEqual(parse_data(line)["gyro_x"], -32768)
        for invalid in (line.replace("DATA,8", "DATA,9"), line.replace("-32768", "-32769"), line + ",4"):
            with self.assertRaises(ValueError):
                parse_data(invalid)

    def test_firmware_health_with_console_color(self):
        kind, health = parse_health("\x1b[0;32mI (100) ESPNOW_GATEWAY: NODE_HEALTH,node=8,samples=1200,overflow_packets=2,tick_us=25.01,link=online\x1b[0m")
        self.assertEqual(kind, "NODE_HEALTH")
        self.assertEqual(health["overflow_packets"], 2)
        self.assertEqual(health["link"], "online")

    def test_clock_offset_drift_and_high_latency_outlier(self):
        clock = ClockModel(100_000_000)
        scale, offset = 1.0001, 800_000_000_000
        for index in range(8):
            g1 = 1_000_000 + index * 3_000_000
            g2 = g1 + 100
            clock.add(round(g1 * 1000 * scale) + offset - 100_000, g1, g2,
                      round(g2 * 1000 * scale) + offset + 100_000)
        stamp = 24_000_000
        self.assertLess(abs(clock.estimate.to_host(stamp) - (round(stamp * 1000 * scale) + offset)), 3)
        # Asymmetric buffered response should not displace the low-RTT fit.
        clock.add(round(25_000_000_000 * scale) + offset - 100_000,
                  25_000_000, 25_000_100,
                  round(25_000_100_000 * scale) + offset + 25_000_000)
        self.assertLess(abs(clock.estimate.to_host(stamp) - (round(stamp * 1000 * scale) + offset)), 3)
        with self.assertRaises(ValueError):
            clock.add(1000, 20, 10, 2000)

    def test_pairing_does_not_reuse_frames_or_bridge_large_gaps(self):
        a = [{"grab_end_ns": n} for n in (100, 200, 300, 1000)]
        b = [{"grab_end_ns": n} for n in (110, 190, 400)]
        pairs = list(pair_frames(a, b, 20))
        self.assertEqual([(x["grab_end_ns"], y["grab_end_ns"]) for x, y in pairs], [(100, 110), (200, 190)])


class CalibrationTests(unittest.TestCase):
    def test_charuco_intrinsics_stereo_and_manifest_guard(self):
        from camera.calibration.charuco import create_charuco_board
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = default_config()
            config["cameras"].update(width=960, height=540)
            config["calibration"]["min_views"] = 8
            config_path = root / "config" / "collection.json"
            write_json(config_path, config)
            config = load_config(config_path)
            board, _ = create_charuco_board(**{
                "columns": 7, "rows": 5, "square_size": 35.0,
                "marker_size": 24.5, "dictionary_name": "DICT_5X5_100"})
            image = board.generateImage((1400, 1000))
            plane = np.float32([[0, 0, 0], [245, 0, 0], [245, 175, 0], [0, 175, 0]])
            pixels = np.float32([[0, 0], [1399, 0], [1399, 999], [0, 999]])
            intrinsic = np.array([[800., 0, 480], [0, 800., 270], [0, 0, 1]])
            rng = np.random.default_rng(24)
            for name in ("a", "b"):
                (root / "images" / f"camera_{name}").mkdir(parents=True)
            for index in range(14):
                rotation = rng.uniform(-0.4, 0.4, 3)
                translation = np.array([-100 + rng.uniform(-35, 35), -85 + rng.uniform(-20, 20), rng.uniform(650, 850)])
                for name, baseline in (("a", 0), ("b", 110)):
                    projected, _ = cv2.projectPoints(plane, rotation, translation - [baseline, 0, 0], intrinsic, np.zeros(5))
                    homography = cv2.getPerspectiveTransform(pixels, projected.astype(np.float32).reshape(4, 2))
                    warped = cv2.warpPerspective(image, homography, (960, 540), borderValue=255)
                    cv2.imwrite(str(root / "images" / f"camera_{name}" / f"view_{index:03d}.png"), warped)
            with redirect_stdout(io.StringIO()):
                calibrate(config, config_path, root / "images")
            manifest, files = validate_calibration(config, config_path)
            result = json.loads(files["stereo.json"].read_text(encoding="utf-8"))
            self.assertAlmostEqual(result["baseline_mm"], 110, delta=3)
            self.assertLess(result["rms_stereo_error"], 1.0)
            self.assertEqual(manifest["board"], config["board"])
            config["cameras"]["a"], config["cameras"]["b"] = 1, 0
            with self.assertRaisesRegex(ValueError, "순서"):
                validate_calibration(config, config_path)
            config["cameras"].update(a=0, b=1)
            files["stereo.npz"].write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "해시"):
                validate_calibration(config, config_path)






class RecordingTests(unittest.TestCase):
    def run_fake(self, root, missing_node=False, slow_writer=False, fake_node_count=8, **record_options):
        config = default_config()
        config["cameras"].update(width=64, height=48, queue_frames=1 if slow_writer else 16)
        config["gateway"].update(sync_interval_seconds=0.025, warmup_timeout_seconds=0.4, stale_seconds=1)
        real_writer = cv2.VideoWriter

        class SlowWriter:
            def __init__(self, *args):
                self.writer = real_writer(*args)

            def isOpened(self):
                return self.writer.isOpened()

            def write(self, frame):
                time.sleep(0.03)
                self.writer.write(frame)

            def release(self):
                self.writer.release()

        with patch("collection.record.validate_calibration", return_value=({}, {})), \
             patch("collection.record.open_camera", side_effect=lambda *args: (FakeCapture(), "fake")), \
             patch("collection.record.open_serial", side_effect=lambda *_: FakeSerial(missing_node, fake_node_count)), \
             patch("collection.record.cv2.VideoWriter", SlowWriter if slow_writer else real_writer), \
             redirect_stdout(io.StringIO()):
            return record(config, root / "config" / "collection.json", duration=record_options.pop("duration", 0.16),
                          preview=False, **record_options)

    def test_ui_stop_finalizes_videos_and_reports_progress(self):
        stop = threading.Event()
        updates = []

        def progress(update):
            updates.append(update)
            if update["phase"] == "recording" and all(s["written"] > 0 for s in update["cameras"].values()):
                stop.set()

        with tempfile.TemporaryDirectory() as directory:
            session = self.run_fake(Path(directory), duration=3, stop_event=stop, on_progress=progress)
            metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
            self.assertTrue(stop.is_set())
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["stop_reason"], "user")
            self.assertLess(metadata["record_elapsed_seconds"], 2)
            self.assertTrue(any(update["phase"] == "warmup" for update in updates))
            for name in ("a", "b"):
                self.assertGreater(metadata["cameras"][name]["written"], 0)
                self.assertEqual(metadata["cameras"][name]["written"], metadata["cameras"][name]["record_captured"])

    def test_ui_cancel_warmup_does_not_claim_recording_completed(self):
        stop = threading.Event()

        def progress(update):
            if update["phase"] == "warmup":
                stop.set()

        with tempfile.TemporaryDirectory() as directory:
            session = self.run_fake(Path(directory), missing_node=True, stop_event=stop, on_progress=progress)
            metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "cancelled")
            self.assertIsNone(metadata["start_monotonic_ns"])
            self.assertTrue(all(s["written"] == 0 for s in metadata["cameras"].values()))

    def test_eight_nodes_two_videos_and_frame_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            session = self.run_fake(Path(directory))
            metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(len(metadata["gateway"]["nodes"]), 8)
            self.assertTrue(all(n["record_samples"] > 0 for n in metadata["gateway"]["nodes"].values()))
            for name in ("a", "b"):
                with (session / f"camera_{name}_frames.csv").open() as source:
                    rows = list(csv.DictReader(source))
                self.assertGreater(len(rows), 0)
                reader = VideoReader(session / f"camera_{name}.avi")
                count = 0
                while reader.capture.read()[0]:
                    count += 1
                reader.capture.release()
                self.assertEqual(count, len(rows))
                self.assertTrue(all(int(row["grab_start_ns"]) >= metadata["start_monotonic_ns"] for row in rows))
            with (session / "imu_raw.csv").open() as source:
                rows = [row for row in csv.DictReader(source) if row["phase"] == "record"]
            self.assertEqual({int(row["node_id"]) for row in rows}, set(range(1, 9)))
            self.assertTrue(all(row["sample_time_valid"] == "1" for row in rows))

    def test_single_camera_two_nodes_without_stereo_calibration(self):
        updates = []
        with tempfile.TemporaryDirectory() as directory:
            session = self.run_fake(Path(directory), single_camera=True,
                                    required_nodes=2, fake_node_count=2, duration=0.4,
                                    on_progress=updates.append)
            metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["camera_mode"], "single")
            self.assertEqual(metadata["camera_names"], ["a"])
            self.assertEqual(metadata["required_node_count"], 2)
            self.assertEqual(metadata["active_node_ids_at_start"], [1, 2])
            self.assertTrue((session / "camera_a.avi").is_file())
            self.assertTrue((session / "camera_a_frames.csv").is_file())
            self.assertFalse((session / "camera_b.avi").exists())
            self.assertFalse((session / "calibration").exists())
            recording = next(update for update in updates if update["phase"] == "recording")
            self.assertEqual(recording["required_nodes"], 2)
            self.assertEqual(set(recording["cameras"]), {"a"})
            with (session / "imu_raw.csv").open(encoding="utf-8") as source:
                rows = [row for row in csv.DictReader(source) if row["phase"] == "record"]
            self.assertEqual({int(row["node_id"]) for row in rows}, {1, 2})
            self.assertTrue(all(row["sample_time_valid"] == "1" for row in rows))

    def test_missing_node_prevents_recording_and_keeps_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "시간 초과"):
                self.run_fake(root, missing_node=True)
            metadata = json.loads(next((root / "data/sessions").glob("*/session.json")).read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "failed")
            self.assertIsNone(metadata["start_monotonic_ns"])

    def test_slow_disk_stops_with_explicit_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "큐"):
                self.run_fake(root, slow_writer=True)
            metadata = json.loads(next((root / "data/sessions").glob("*/session.json")).read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "failed")
            self.assertGreater(sum(c["queue_overflows"] for c in metadata["cameras"].values()), 0)


if __name__ == "__main__":
    unittest.main()
