"""Camera and IMU preview with diagnostic logs, without video recording."""

import queue
import threading
import time

from camera.calibration.camera_io import configure_capture, open_camera


def preview_cameras(config, stop_event, on_progress, *, single_camera=False, allow_missing=False):
    captures, threads, camera_errors = {}, [], {}
    lock, failed = threading.Lock(), queue.Queue()
    names = ("a",) if single_camera else ("a", "b")
    frames, counts = [None] * len(names), [0] * len(names)

    def camera_failed(index, exc):
        if allow_missing:
            with lock:
                frames[index] = None
                camera_errors[names[index]] = str(exc) or type(exc).__name__
        else:
            failed.put(exc)
            stop_event.set()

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
            camera_failed(index, exc)
        finally:
            capture.release()

    try:
        for index, name in enumerate(names):
            if stop_event.is_set():
                return
            try:
                capture, _ = open_camera(config[name], config["backend"])
                captures[index] = capture
                size = configure_capture(capture, config["width"], config["height"], config["fps"])
                if size != (config["width"], config["height"]):
                    raise ValueError(f"카메라 {name.upper()} 실제 해상도 {size}가 설정과 다릅니다.")
            except Exception as exc:
                if not allow_missing:
                    raise
                camera_failed(index, exc)
        for index, capture in captures.items():
            if names[index] in camera_errors:
                continue
            thread = threading.Thread(target=acquire, args=(index, capture), daemon=True)
            thread.start()
            threads.append(thread)
        began = time.monotonic()
        while not stop_event.wait(0.2):
            with lock:
                payload = {"phase": "preview", "frames": list(frames),
                           "cameras": {name: {"observed": counts[i], "written": 0}
                                       for i, name in enumerate(names)}}
                if allow_missing:
                    payload["camera_errors"] = dict(camera_errors)
            if not allow_missing and time.monotonic() - began > 10 and any(f is None for f in payload["frames"]):
                raise RuntimeError("10초 안에 카메라 프레임을 받지 못했습니다.")
            on_progress(payload)
    finally:
        stop_event.set()
        for thread in threads:
            thread.join(timeout=5)
        for capture in captures.values():
            capture.release()
        if any(thread.is_alive() for thread in threads):
            raise RuntimeError("카메라 미리보기 종료 지연: 장치 해제 전 다시 시작할 수 없습니다.")
    if not failed.empty():
        raise failed.get()


def preview_devices(config, config_path, stop_event, on_progress, *, single_camera=False,
                    required_nodes=8, allow_missing_cameras=False):
    """Preview cameras and IMU readiness; diagnostic logs only, no video session.

    A missing/busy gateway remains visible as an error without hiding the camera
    preview. Separate stop events allow camera checks even when serial fails.
    """
    from .calibrate import unique_directory
    from .record import GatewayRecorder, ready_nodes
    from config.settings import resolve_path

    logs = unique_directory(resolve_path(config_path, config["output_directory"]).parent / "monitor", "preview")
    gateway_stop, errors = threading.Event(), queue.Queue()
    gateway = GatewayRecorder(config["gateway"], logs, threading.Event(), gateway_stop, errors)
    gateway_error = ""
    previous_time, previous_counts = time.monotonic(), {}
    rates = {}

    def progress(payload):
        nonlocal gateway_error, previous_time, previous_counts, rates
        while not errors.empty():
            gateway_error = errors.get_nowait()
        snapshot = gateway.snapshot()
        current = time.monotonic()
        if current - previous_time >= 1:
            counts = {key: value["samples"] for key, value in snapshot["nodes"].items()}
            rates = {key: max(0, count - previous_counts.get(key, 0)) / (current - previous_time)
                     for key, count in counts.items()}
            previous_counts, previous_time = counts, current
        on_progress(dict(payload, gateway=snapshot, gateway_error=gateway_error,
                         ready_nodes=ready_nodes(snapshot, time.perf_counter_ns(), config["gateway"]["stale_seconds"]),
                         required_nodes=required_nodes, node_rates=rates, diagnostic_directory=str(logs)))

    gateway.start()
    try:
        preview_cameras(config["cameras"], stop_event, progress, single_camera=single_camera,
                        allow_missing=allow_missing_cameras)
    finally:
        gateway_stop.set()
        gateway.join(timeout=5)
        if gateway.is_alive():
            raise RuntimeError("IMU 미리보기 종료 지연: 포트 해제 전 다시 시작할 수 없습니다.")
