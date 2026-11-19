"""Validate configuration edits, CLI routing and session summaries without Tk."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from collection.cli import main
from collection.ui.forms import apply_fields, field_values, recording_options
from collection.ui.presentation import session_rows
from config.settings import DEFAULT_CONFIG_PATH, default_config


class SettingsFormTests(unittest.TestCase):
    def test_edits_preserve_unexposed_settings_and_do_not_mutate_source(self):
        config = default_config()
        config["cameras"]["queue_frames"] = 32
        original = copy.deepcopy(config)
        values = field_values(config)
        values.update({"gateway.port": " COM9 ", "nodes.1.mount": " left_upper_arm "})
        updated = apply_fields(config, values)
        self.assertEqual(config, original)
        self.assertEqual(updated["cameras"]["queue_frames"], 32)
        self.assertEqual(updated["gateway"]["port"], "COM9")
        self.assertEqual(updated["nodes"]["1"]["mount"], "left_upper_arm")
        self.assertIsNone(updated["nodes"]["2"]["mount"])

    def test_invalid_edits_cannot_change_active_config(self):
        config = default_config()
        original = copy.deepcopy(config)
        for key, value in (("cameras.fps", "nan"), ("cameras.b", "0"),
                           ("board.marker_size", "35"), ("cameras.width", "abc")):
            with self.subTest(key=key):
                values = field_values(config)
                values[key] = value
                with self.assertRaises(ValueError):
                    apply_fields(config, values)
                self.assertEqual(config, original)

    def test_recording_inputs_require_identifiers_and_positive_finite_duration(self):
        for duration in ("0", "-1", "nan", "inf", "abc", ""):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                recording_options("P01", "rest", duration)
        with self.assertRaises(ValueError):
            recording_options(" ", "rest", "60")
        options = recording_options(" P01 ", " rest ", "unused", unlimited=True)
        self.assertEqual(options, {"subject_id": "P01", "action": "rest", "duration": None})


class SessionCatalogTests(unittest.TestCase):
    def test_catalog_skips_corrupt_files_and_keeps_quality_information(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / "session_001" / "session.json"
            valid.parent.mkdir()
            metadata = {
                "created_utc": "2026-10-31T01:00:00+00:00", "status": "complete_with_gaps",
                "subject_id": "P01", "action": "rest", "record_elapsed_seconds": 60.1,
                "cameras": {"a": {"written_rate_hz": 17.2}, "b": {"written_rate_hz": 25.9}},
                "errors": [], "quality_flags": ["IMU packet gaps"],
            }
            valid.write_text(json.dumps(metadata), encoding="utf-8")
            corrupt = root / "session_002" / "session.json"
            corrupt.parent.mkdir()
            corrupt.write_text("{unfinished", encoding="utf-8")
            rows = list(session_rows(root))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0], valid)
            self.assertEqual(rows[0][1]["quality_flags"], ["IMU packet gaps"])
            self.assertEqual(rows[0][2][-2:], ("60.1s", "17.2 / 25.9"))


class CollectionCLITests(unittest.TestCase):
    def test_laptop_record_options_reach_recorder(self):
        with patch("collection.cli.load_config", return_value=default_config()), \
             patch("collection.record.record") as record:
            self.assertEqual(main(["record", "--single-camera", "--required-nodes", "2"]), 0)
        self.assertTrue(record.call_args.kwargs["single_camera"])
        self.assertEqual(record.call_args.kwargs["required_nodes"], 2)

    def test_monitor_command_survives_cli_move(self):
        with patch("collection.cli.load_config", return_value=default_config()), \
             patch("collection.monitor.monitor") as monitor:
            self.assertEqual(main(["monitor", "--single-camera", "--required-nodes", "2",
                                   "--port", "COM10"]), 0)
        self.assertEqual(monitor.call_args.args[0]["gateway"]["port"], "COM10")
        self.assertEqual(monitor.call_args.args[2:], (True, 2, 640, 480))

    def test_no_arguments_launches_ui_and_custom_demo_settings_are_forwarded(self):
        with patch("collection.ui.launch") as launch:
            self.assertEqual(main([]), 0)
            launch.assert_called_once_with(DEFAULT_CONFIG_PATH, demo=False)
        with patch("collection.ui.launch") as launch:
            self.assertEqual(main(["ui", "--config", "custom.json", "--demo"]), 0)
            launch.assert_called_once_with(Path("custom.json"), demo=True)

    def test_record_cli_keeps_port_override_and_capture_options(self):
        with patch("collection.cli.load_config", return_value=default_config()), \
             patch("collection.record.record") as record:
            result = main(["record", "--port", "COM9", "--duration", "5", "--no-preview",
                           "--subject-id", "P02", "--action", "rest"])
        self.assertEqual(result, 0)
        self.assertEqual(record.call_args.args[0]["gateway"]["port"], "COM9")
        self.assertEqual(record.call_args.kwargs,
                         {"duration": 5.0, "preview": False, "subject_id": "P02", "action": "rest",
                          "single_camera": False, "required_nodes": 8, "imu_only": False})

    def test_cli_and_controller_import_without_gui_or_pose_dependencies(self):
        code = (
            "import sys; import collection.cli; import collection.ui.controller; "
            "assert 'tkinter' not in sys.modules; assert 'torch' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[1], timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
