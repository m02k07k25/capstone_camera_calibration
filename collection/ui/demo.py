"""Synthetic UI data. Never opens devices or creates recording files."""

import time

import cv2
import numpy as np


def run_demo(operation, options, stop_event, finish_event, on_progress):
    began = time.monotonic()
    while not stop_event.wait(0.2):
        elapsed = time.monotonic() - began
        frames = [demo_frame(elapsed, index) for index in range(2)]
        if operation == "preview":
            phase = "preview"
        elif operation == "calibrate":
            phase = "calibration_capture"
        else:
            phase = "warmup" if elapsed < 3 else "recording"
        ready = list(range(1, min(8, int(elapsed * 3)) + 1)) if operation == "record" else []
        cameras = {
            name: {
                "observed": int(elapsed * rate),
                "written": int(max(0, elapsed - 3) * rate) if operation == "record" else 0,
            }
            for name, rate in (("a", 29.8), ("b", 29.6))
        }
        nodes = {
            str(i): {
                "samples": int(elapsed * 50), "record_samples": int(max(0, elapsed - 3) * 50),
                "packet_gaps": 0, "record_packet_gaps": 0,
            }
            for i in range(1, 9)
        }
        on_progress({
            "phase": phase, "frames": frames, "elapsed": max(0, elapsed - 3),
            "warmup_elapsed": elapsed, "ready_nodes": ready,
            "saved_pairs": int(elapsed * 3), "common_corners": 24,
            "stable_elapsed": min(elapsed, 1), "cameras": cameras,
            "gateway": {
                "clock": {"points": max(0, int(elapsed))} if operation == "record" else None,
                "nodes": nodes,
            },
        })
        if operation == "calibrate" and finish_event.is_set():
            return
        if operation == "record" and options.get("duration") and elapsed - 3 >= options["duration"]:
            return

def demo_frame(elapsed, index):
    """Clearly labelled synthetic footage; never written into a real session."""
    frame = np.full((360, 640, 3), (34, 28, 22), dtype=np.uint8)
    for x in range(0, 640, 40):
        cv2.line(frame, (x, 0), (x, 360), (49, 42, 35), 1)
    for y in range(0, 360, 40):
        cv2.line(frame, (0, y), (640, y), (49, 42, 35), 1)
    cx = 320 + int(25 * np.sin(elapsed)) + (index * 30 - 15)
    arm = int(30 * np.sin(elapsed * 1.4))
    points = [(cx, 95), (cx, 135), (cx - 48, 145), (cx - 85, 190 + arm),
              (cx + 48, 145), (cx + 85, 190 - arm), (cx, 225), (cx - 40, 300), (cx + 40, 300)]
    for a, b in ((0, 1), (1, 2), (2, 3), (1, 4), (4, 5), (1, 6), (6, 7), (6, 8)):
        cv2.line(frame, points[a], points[b], (173, 205, 106), 3, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 5, (218, 238, 173), -1, cv2.LINE_AA)
    cv2.putText(frame, "DEMO / NO CAMERA / NOT SAVED", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 190, 175), 1, cv2.LINE_AA)
    return frame
