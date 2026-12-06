"""Live camera and gateway diagnostics without calibration or video recording."""

from __future__ import annotations

import base64
import copy
import queue
import re
import shutil
import subprocess
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2

from camera.calibration.camera_io import configure_capture, open_camera, resize_preview
from config.settings import resolve_path, write_json
from .calibrate import unique_directory
from .record import GatewayRecorder, ready_nodes


_CAMERA_OPEN_LOCK = threading.Lock()


def dshow_device_names():
    """Keep DirectShow enumeration order, including integrated/virtual devices."""
    executable = shutil.which("ffmpeg")
    if not executable:
        return {}
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True, encoding="utf-8", errors="replace", timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    names = re.findall(r'"([^"\r\n]+)" \(video\)', result.stderr)
    return dict(enumerate(names))


class MonitorCamera(threading.Thread):
    def __init__(self, name, config, stopping):
        super().__init__(name=f"monitor_camera_{name}", daemon=True)
        self.camera_name, self.config, self.stopping = name, config, stopping
        self.lock = threading.Lock()
        self.capture = None
        self.frame = None
        self.count = 0
        self.last_ns = 0
        self.error = ""

    def run(self):
        while not self.stopping.is_set():
            try:
                with _CAMERA_OPEN_LOCK:
                    if self.stopping.is_set():
                        break
                    self.capture, _ = open_camera(self.config[self.camera_name], self.config["backend"])
                    self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    self.capture.set(cv2.CAP_PROP_FPS, self.config["fps"])
                    configure_capture(self.capture, self.config["width"], self.config["height"])
                failed_reads = 0
                while not self.stopping.is_set():
                    ok, frame = self.capture.read()
                    if not ok or frame is None:
                        failed_reads += 1
                        if failed_reads >= 3:
                            raise RuntimeError("프레임 수신 중단 · 자동 재연결 중")
                        self.stopping.wait(0.05)
                        continue
                    failed_reads = 0
                    with self.lock:
                        self.frame = frame
                        self.count += 1
                        self.last_ns = time.perf_counter_ns()
                        self.error = ""
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)
                    self.frame = None
            finally:
                if self.capture is not None:
                    self.capture.release()
                    self.capture = None
            if not self.stopping.is_set():
                self.stopping.wait(2)

    def snapshot(self):
        with self.lock:
            return self.frame, self.count, self.last_ns, self.error


def monitor(config, config_path, single_camera=False, required_nodes=2, width=640, height=480):
    config = copy.deepcopy(config)
    config["cameras"].update(width=width, height=height)
    device_names = dshow_device_names() if config["cameras"]["backend"] == "dshow" else {}
    root = tk.Tk()
    root.title("카메라 · IMU 실시간 장치 확인")
    root.geometry(f"{min(1200, root.winfo_screenwidth() - 60)}x{min(780, root.winfo_screenheight() - 100)}")
    stopping, recording, errors = threading.Event(), threading.Event(), queue.Queue()
    cameras = [MonitorCamera(name, config["cameras"], stopping)
               for name in (("a",) if single_camera else ("a", "b"))]
    gateway = None
    try:
        logs = unique_directory(resolve_path(config_path, config["output_directory"]).parent / "monitor", "monitor")
        gateway = GatewayRecorder(config["gateway"], logs, recording, stopping, errors)
        body = ttk.Frame(root, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="실시간 장치 확인 · 영상 녹화 중 아님",
                  font=("Malgun Gothic", 15, "bold")).pack(anchor="w")
        summary = tk.StringVar(value="장치를 여는 중입니다…")
        ttk.Label(body, textvariable=summary, padding=(0, 8)).pack(anchor="w")
        camera_area = ttk.Frame(body)
        camera_area.pack(fill="both", expand=True)
        camera_area.rowconfigure(0, weight=1)
        image_width = min(560, max(240, (root.winfo_screenwidth() - 100) // len(cameras)))
        image_height = min(340, max(180, root.winfo_screenheight() // 3))
        panels = []
        for column, camera in enumerate(cameras):
            panel = ttk.Frame(camera_area, padding=5)
            panel.grid(row=0, column=column, sticky="nsew")
            camera_area.columnconfigure(column, weight=1, uniform="camera")
            caption = tk.StringVar(value=f"카메라 {camera.camera_name.upper()} 연결 중…")
            ttk.Label(panel, textvariable=caption, wraplength=image_width).pack(anchor="w", pady=(0, 4))
            holder = tk.Frame(panel, width=image_width, height=image_height, bg="#15191f")
            holder.pack(fill="both", expand=True)
            holder.pack_propagate(False)
            label = tk.Label(holder, text="영상 대기 중", fg="white", bg="#15191f")
            label.pack(fill="both", expand=True)
            panels.append((caption, label))
        columns = ("id", "receive", "sync", "rate", "samples", "gaps")
        table = ttk.Treeview(body, columns=columns, show="headings", height=8)
        for key, title in zip(columns, ("노드 ID", "수신 상태", "시각 동기화", "수신 샘플/초", "누적 샘플", "누락 패킷")):
            table.heading(key, text=title)
            table.column(key, width=130, anchor="center")
        table.tag_configure("ready", foreground="#087443")
        table.tag_configure("waiting", foreground="#956000")
        for node_id in range(1, 9):
            table.insert("", "end", iid=str(node_id), values=(node_id, "대기", "대기", "0.0", 0, 0))
        table.pack(fill="x", pady=12)
        ttk.Label(body, text="노드가 2대여도 ID가 같으면 한 행에 표시됩니다. 서로 다른 ID로 설정해야 합니다.").pack(anchor="w")
        message = tk.StringVar(value=f"진단 로그: {logs}")
        ttk.Label(body, textvariable=message, wraplength=1000).pack(anchor="w", pady=6)

        def close():
            stopping.set()
            root.destroy()

        ttk.Button(body, text="종료", command=close).pack(anchor="e")
        root.protocol("WM_DELETE_WINDOW", close)
        root.bind("<Escape>", lambda event: close())
        last_rate_time = time.monotonic()
        last_counts = {}
        rates = {}
        photos = [None] * len(cameras)

        def refresh():
            nonlocal last_rate_time, last_counts
            now = time.perf_counter_ns()
            snapshot = gateway.snapshot()
            active = ready_nodes(snapshot, now, config["gateway"]["stale_seconds"])
            counts = {f"node_{key}": value["samples"] for key, value in snapshot["nodes"].items()}
            frames = [camera.snapshot() for camera in cameras]
            counts.update({f"camera_{i}": frame[1] for i, frame in enumerate(frames)})
            current = time.monotonic()
            elapsed = current - last_rate_time
            update_status = elapsed >= 1
            if update_status:
                rates.update({key: (value - last_counts.get(key, 0)) / elapsed for key, value in counts.items()})
                last_counts, last_rate_time = counts, current
            responses = snapshot["counters"].get("sync_accepted", 0)
            ids = ", ".join(map(str, active)) or "없음"
            summary.set(f"{config['gateway']['port']}  |  게이트웨이 동기화 응답 {responses}회"
                        f"  |  유효 노드 {len(active)}/{required_nodes}  (ID: {ids})")
            for i, (camera, state, panel) in enumerate(zip(cameras, frames, panels)):
                frame, count, last_ns, error = state
                caption, label = panel
                stale = last_ns > 0 and now - last_ns > 3_000_000_000
                status = error or ("영상 지연" if stale else "연결 중" if frame is None else "정상")
                size = "" if frame is None else f"{frame.shape[1]}×{frame.shape[0]}"
                index = camera.config[camera.camera_name]
                device = device_names.get(index, "장치 이름 확인 불가")
                caption.set(f"카메라 {camera.camera_name.upper()} · {device} · 인덱스 {index}"
                            f" · {size} · {rates.get(f'camera_{i}', 0):.1f} fps · {status}")
                if frame is not None:
                    image = resize_preview(frame, max(1, label.winfo_width() - 4),
                                           max(1, label.winfo_height() - 4))
                    ok, png = cv2.imencode(".png", image)
                    if ok:
                        photos[i] = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
                        label.configure(image=photos[i], text="")
                else:
                    photos[i] = None
                    label.configure(image="", text=f"카메라 {camera.camera_name.upper()}\n{error or '연결 중…'}",
                                    fg="#f5c86a", wraplength=image_width - 20)
            for key, node in snapshot["nodes"].items():
                receiving = node["last_receive_ns"] > 0 and now - node["last_receive_ns"] < config["gateway"]["stale_seconds"] * 1e9
                valid = int(key) in active
                table.item(key, values=(key, "수신 중" if receiving else "미수신",
                                        "유효" if valid else "준비 중" if receiving else "대기",
                                        f"{rates.get(f'node_{key}', 0):.1f}", node["samples"], node["packet_gaps"]),
                           tags=("ready" if valid else "waiting",))
            while not errors.empty():
                message.set(f"장치 오류: {errors.get_nowait()}")
            if update_status:
                write_json(logs / "status.json", {
                    "ui_updated_monotonic_ns": now,
                    "port": config["gateway"]["port"],
                    "required_nodes": required_nodes,
                    "active_node_ids": active,
                    "gateway": snapshot,
                    "cameras": {camera.camera_name: {
                        "device_index": camera.config[camera.camera_name],
                        "device_name": device_names.get(camera.config[camera.camera_name]),
                        "observed": state[1], "last_receive_ns": state[2], "error": state[3],
                        "resolution": list(state[0].shape[1::-1]) if state[0] is not None else None,
                        "preview_rendered": photos[i] is not None,
                        "fps": rates.get(f"camera_{i}", 0),
                    } for i, (camera, state) in enumerate(zip(cameras, frames))},
                    "message": message.get(),
                })
            root.after(100, refresh)

        for camera in cameras:
            camera.start()
        gateway.start()
        root.after(100, refresh)
        print(f"실시간 확인 UI 시작. 진단 로그: {logs}", flush=True)
        root.mainloop()
    finally:
        stopping.set()
        for camera in cameras:
            if camera.ident is not None:
                camera.join(timeout=2)
        if gateway is not None and gateway.ident is not None:
            gateway.join(timeout=3)
        try:
            root.destroy()
        except tk.TclError:
            pass
