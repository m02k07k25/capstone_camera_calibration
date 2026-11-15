"""Coordinate background operations and hand progress/results to the UI thread."""

import copy
import json
from pathlib import Path
import queue
import threading

from ..calibrate import calibrate
from ..preview import preview_devices
from ..record import record
from .demo import run_demo


class CollectionController:
    def __init__(self, *, demo=False):
        self.demo = demo
        self.events = queue.Queue()
        self.stop_event = threading.Event()
        self.finish_event = threading.Event()
        self.worker = None
        self.operation = None
        self.session = None
        self._lock = threading.Lock()
        self._latest = None
        self._version = 0

    @property
    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def latest(self):
        with self._lock:
            return self._version, self._latest

    def _publish(self, value):
        if value.get("session"):
            self.session = Path(value["session"])
        with self._lock:
            self._latest = value
            self._version += 1

    def start(self, operation, config, config_path, **options):
        if self.busy:
            raise RuntimeError("현재 작업을 종료한 뒤 다시 시작하세요.")
        if operation not in ("preview", "record", "calibrate"):
            raise ValueError(f"지원하지 않는 작업: {operation}")
        self.operation, self.session = operation, None
        self.stop_event.clear()
        self.finish_event.clear()
        self._publish({"phase": "opening"})
        self.worker = threading.Thread(target=self._run,
                                       args=(operation, copy.deepcopy(config), Path(config_path), options),
                                       name="collection_ui_worker", daemon=False)
        self.worker.start()

    def stop(self):
        self.stop_event.set()

    def finish_calibration(self):
        self.finish_event.set()

    def _run(self, operation, config, config_path, options):
        result = {"operation": operation, "status": "complete", "demo": self.demo}
        try:
            if self.demo:
                run_demo(operation, options, self.stop_event, self.finish_event, self._publish)
                phase = (self.latest()[1] or {}).get("phase")
                cancelled = operation == "calibrate" or (operation == "record" and phase != "recording")
                if self.stop_event.is_set() and cancelled:
                    result["status"] = "cancelled"
            elif operation == "preview":
                preview_devices(config, config_path, self.stop_event, self._publish,
                                single_camera=options.get("single_camera", False),
                                required_nodes=options.get("required_nodes", 8))
            elif operation == "calibrate":
                calibrate(config, config_path, preview=False, stop_event=self.stop_event,
                          finish_event=self.finish_event, on_progress=self._publish)
            else:
                self.session = record(config, config_path, preview=False, stop_event=self.stop_event,
                                      on_progress=self._publish, **options)
                metadata = json.loads((self.session / "session.json").read_text(encoding="utf-8"))
                result.update(status=metadata["status"], metadata=metadata)
        except InterruptedError as exc:
            result.update(status="cancelled", message=str(exc))
        except Exception as exc:
            result.update(status="failed", message=str(exc))
        finally:
            result["session"] = str(self.session) if self.session else None
            self.events.put(result)
