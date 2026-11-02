"""Receive-only dual-camera preview with no recording or UI dependencies."""

import queue
import threading
import time

from camera.calibration.camera_io import configure_capture, open_camera


def preview_cameras(config, stop_event, on_progress, *, single_camera=False):
    captures, threads = [], []
    lock, failed = threading.Lock(), queue.Queue()
    names = ("a",) if single_camera else ("a", "b")
    frames, counts = [None] * len(names), [0] * len(names)

    def acquire(index, capture):
        try:
            while not stop_event.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError(f"카메라 {'AB'[index]} 프레임을 읽지 못했습니다.")
                if frame.shape[:2] != (config["height"], config["width"]):
                    raise ValueError("실제 카메라 해상도가 설정과 다릅니다.")
                with lock:
                    frames[index] = frame
                    counts[index] += 1
        except Exception as exc:
            failed.put(exc)
            stop_event.set()
        finally:
            capture.release()

    try:
        for name in names:
            if stop_event.is_set():
                return
            capture, _ = open_camera(config[name], config["backend"])
            captures.append(capture)
            size = configure_capture(capture, config["width"], config["height"], config["fps"])
            if size != (config["width"], config["height"]):
                raise ValueError(f"카메라 {name.upper()} 실제 해상도 {size}가 설정과 다릅니다.")
        for index, capture in enumerate(captures):
            thread = threading.Thread(target=acquire, args=(index, capture), daemon=True)
            thread.start()
            threads.append(thread)
        began = time.monotonic()
        while not stop_event.wait(0.2):
            with lock:
                payload = {"phase": "preview", "frames": list(frames),
                           "cameras": {name: {"observed": counts[i], "written": 0}
                                       for i, name in enumerate(names)}}
            if time.monotonic() - began > 10 and any(f is None for f in payload["frames"]):
                raise RuntimeError("10초 안에 카메라 프레임을 받지 못했습니다.")
            on_progress(payload)
    finally:
        stop_event.set()
        for thread in threads:
            thread.join(timeout=5)
        for capture in captures:
            capture.release()
    if not failed.empty():
        raise failed.get()
