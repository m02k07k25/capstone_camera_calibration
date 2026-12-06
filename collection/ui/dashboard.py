"""Camera previews, live metrics and collection controls."""

from collections import deque
from datetime import datetime
import time
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from .forms import recording_options
from .presentation import RESULT_LABELS
from .theme import BG, WHITE, INK, MUTED, TEAL, PALE, AMBER, FONT, button, card, label


class DashboardView(tk.Frame):
    def __init__(self, parent, *, on_request, on_stop, on_finish, demo=False):
        super().__init__(parent, bg=BG)
        self.root = self.winfo_toplevel()
        self.on_request, self.on_stop, self.on_finish = on_request, on_stop, on_finish
        self.demo, self.active_duration = demo, None
        self.frames, self.photos = [None, None], [None, None]
        self.rates = [deque(maxlen=24), deque(maxlen=24)]
        self.rate_values = [None, None]
        self._build()

    def _build(self):
        outer = self
        viewport = tk.Canvas(outer, bg=BG, bd=0, highlightthickness=0)
        scroll = ttk.Scrollbar(outer, orient="vertical", command=viewport.yview)
        scroll.pack(side="right", fill="y")
        viewport.pack(side="left", fill="both", expand=True)
        viewport.configure(yscrollcommand=scroll.set)
        page = tk.Frame(viewport, bg=BG)
        window = viewport.create_window(0, 0, window=page, anchor="nw")
        viewport.bind("<Configure>", lambda event: viewport.itemconfigure(window, width=event.width, height=max(750, event.height)))
        page.bind("<Configure>", lambda event: viewport.configure(scrollregion=viewport.bbox("all")))
        self.scroll_canvas = viewport
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)
        metricrow = tk.Frame(page, bg=BG)
        metricrow.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        self.metrics = {}
        for index, (key, title, initial) in enumerate((("calibration", "보정 상태", "확인 중"), ("fps", "실제 카메라 FPS", "— / —"), ("imu", "동기화 IMU", "0 / 8"), ("disk", "저장 공간", "—"))):
            metricrow.columnconfigure(index, weight=1, uniform="metrics")
            box = card(metricrow, padx=17, pady=12)
            box.grid(row=0, column=index, sticky="nsew", padx=(0 if index == 0 else 10, 0))
            label(box, title, color=MUTED, size=9).pack(anchor="w")
            value = label(box, initial, size=19, bold=True)
            value.pack(anchor="w", pady=(5, 0))
            self.metrics[key] = value
        work = tk.Frame(page, bg=BG)
        work.grid(row=1, column=0, sticky="nsew")
        work.columnconfigure(0, weight=1)
        work.columnconfigure(1, minsize=305)
        work.rowconfigure(0, weight=1)
        left = tk.Frame(work, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        previews = card(left, padx=16, pady=14)
        previews.grid(row=0, column=0, sticky="nsew", pady=(0, 14))
        previews.columnconfigure(0, weight=1)
        previews.rowconfigure(1, weight=1)
        previewhead = tk.Frame(previews, bg=WHITE)
        previewhead.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        label(previewhead, "카메라 미리보기", size=12, bold=True).pack(side="left")
        self.preview_button = button(previewhead, "카메라 확인", lambda: self.on_request("preview"))
        self.preview_button.pack(side="right")
        self.calibrate_button = button(previewhead, "카메라 보정 시작", lambda: self.on_request("calibrate"))
        self.calibrate_button.pack(side="right", padx=(0, 8))
        cameras = tk.Frame(previews, bg=WHITE)
        cameras.grid(row=1, column=0, sticky="nsew")
        cameras.rowconfigure(1, weight=1)
        self.canvases, self.camera_headers, self.camera_details = [], [], []
        for index, name in enumerate(("A", "B")):
            cameras.columnconfigure(index, weight=1, uniform="cams")
            header = label(cameras, f"CAMERA {name}", color=MUTED, size=9, bold=True, anchor="w")
            header.grid(row=0, column=index, sticky="ew", padx=(0 if index == 0 else 10, 0), pady=(0, 7))
            self.camera_headers.append(header)
            canvas = tk.Canvas(cameras, bg="#152331", height=198, width=280, bd=0, highlightthickness=0)
            canvas.grid(row=1, column=index, sticky="nsew", padx=(0 if index == 0 else 10, 0))
            canvas.bind("<Configure>", lambda event, i=index: self.draw_camera(i))
            self.canvases.append(canvas)
            detail = label(cameras, "연결 대기", size=9, color=MUTED, anchor="w")
            detail.grid(row=2, column=index, sticky="ew", padx=(0 if index == 0 else 10, 0), pady=(8, 0))
            self.camera_details.append(detail)
        nodes = card(left, padx=16, pady=14)
        nodes.grid(row=1, column=0, sticky="ew")
        nodehead = tk.Frame(nodes, bg=WHITE)
        nodehead.pack(fill="x")
        label(nodehead, "IMU 노드", size=12, bold=True).pack(side="left")
        self.sync_label = label(nodehead, "카메라 확인 시 IMU 연결 · 시각도 확인", color=MUTED, size=9)
        self.sync_label.pack(side="right")
        noderow = tk.Frame(nodes, bg=WHITE)
        noderow.pack(fill="x", pady=(12, 0))
        self.node_labels = []
        for i in range(8):
            noderow.columnconfigure(i, weight=1, uniform="nodes")
            node = label(noderow, f"{i + 1:02}\n대기", size=9, bg="#F1F4F7", color=MUTED, pady=9)
            node.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 5, 0))
            self.node_labels.append(node)
        control = card(work, padx=18, pady=14)
        control.grid(row=0, column=1, sticky="nsew")
        label(control, "새 수집 세션", size=13, bold=True).pack(anchor="w")
        tk.Frame(control, bg=WHITE, height=12).pack()
        self.subject = tk.StringVar(value="P01")
        self.action = tk.StringVar(value="shoulder_flexion")
        self.duration = tk.StringVar(value="60")
        self.unlimited = tk.BooleanVar(value=False)
        self.single_camera = tk.BooleanVar(value=False)
        self.required_nodes = tk.StringVar(value="8")
        self.session_controls = []
        for text, var, values in (("참가자 ID", self.subject, None), ("동작 이름", self.action, ("shoulder_flexion", "shoulder_abduction", "elbow_flexion", "rest")), ("수집 시간 (초)", self.duration, ("30", "60", "120", "300"))):
            label(control, text, size=9, color=MUTED).pack(anchor="w", pady=(0, 3))
            widget = ttk.Combobox(control, textvariable=var, values=values, width=24) if values else ttk.Entry(control, textvariable=var, width=26)
            widget.pack(fill="x", pady=(0, 8))
            self.session_controls.append(widget)
        check = ttk.Checkbutton(control, text="중지할 때까지 계속 수집", variable=self.unlimited)
        check.pack(anchor="w", pady=(0, 8))
        self.session_controls.append(check)
        single = ttk.Checkbutton(control, text="단일 카메라 수집 (보정 없이)", variable=self.single_camera)
        single.pack(anchor="w", pady=(0, 8))
        self.session_controls.append(single)
        label(control, "필요 IMU 노드 수 (1~8)", size=9, color=MUTED).pack(anchor="w")
        nodes = ttk.Combobox(control, textvariable=self.required_nodes, values=tuple(range(1, 9)), width=24)
        nodes.pack(fill="x", pady=(3, 8))
        self.session_controls.append(nodes)
        self.timer = label(control, "00:00", size=27, bold=True)
        self.timer.pack(anchor="w")
        self.progress = ttk.Progressbar(control, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(5, 10))
        self.hint = label(control, "선택한 카메라와 필요한 IMU의 동기화가\n준비되면 수집을 자동 시작합니다.", color=MUTED, size=9,
                          wraplength=268, justify="left", anchor="w")
        self.hint.pack(fill="x", pady=(0, 9))
        self.start_button = button(control, "●   수집 시작", lambda: self.on_request("record"), primary=True)
        self.start_button.pack(fill="x", pady=(0, 8))
        self.stop_button = button(control, "■   중지 · 파일 마무리", self.on_stop, danger=True)
        self.stop_button.pack(fill="x")
        activity = card(page, padx=15, pady=10)
        activity.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        label(activity, "활동 로그", size=9, bold=True, color=MUTED).pack(anchor="w", pady=(0, 5))
        self.log_widget = tk.Text(activity, height=3, bg=WHITE, fg=MUTED, font=(FONT, 9), bd=0,
                                  wrap="word", state="disabled", cursor="arrow")
        self.log_widget.pack(fill="x")

    def log(self, text):
        self.log_widget.configure(state="normal")
        self.log_widget.insert("end", f"{datetime.now().strftime('%H:%M:%S')}   {text}\n")
        if int(self.log_widget.index("end-1c").split(".")[0]) > 300:
            self.log_widget.delete("1.0", "100.0")
        self.log_widget.see("end")
        self.log_widget.configure(state="disabled")

    def draw_camera(self, index):
        canvas = self.canvases[index]
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 10 or height < 10:
            return
        canvas.delete("all")
        frame = self.frames[index]
        if frame is None:
            x, y = width / 2, height / 2 - 12
            canvas.create_rectangle(x - 24, y - 15, x + 24, y + 15, outline="#627A8E", width=2)
            canvas.create_oval(x - 8, y - 8, x + 8, y + 8, outline="#627A8E", width=2)
            canvas.create_text(x, y + 42, text="카메라 연결 대기", fill="#8299AB", font=(FONT, 10))
            return
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image.thumbnail((width, height), Image.Resampling.BILINEAR)
        self.photos[index] = ImageTk.PhotoImage(image, master=self.root)
        canvas.create_image(width / 2, height / 2, image=self.photos[index])

    def update_progress(self, payload, config):
        phase = payload["phase"]
        for index, frame in enumerate(payload.get("frames", [])):
            if frame is not None:
                self.frames[index] = frame
                self.draw_camera(index)
        now = time.monotonic()
        for index, name in enumerate(("a", "b")):
            stats = payload.get("cameras", {}).get(name)
            if stats is None:
                continue
            samples = self.rates[index]
            samples.append((now, stats["observed"]))
            while len(samples) > 2 and now - samples[0][0] > 2.5:
                samples.popleft()
            if len(samples) > 1 and now > samples[0][0]:
                self.rate_values[index] = max(0, (stats["observed"] - samples[0][1]) / (now - samples[0][0]))
            rate = self.rate_values[index]
            text = "측정 중" if rate is None else f"{rate:.1f} fps"
            self.camera_details[index].configure(text=f"{text}  ·  저장 {stats.get('written', 0):,}프레임",
                                                  fg=AMBER if rate is not None and rate < config["cameras"]["fps"] * 0.9 else MUTED)
        self.metrics["fps"].configure(text=" / ".join("—" if rate is None else f"{rate:.1f}" for rate in self.rate_values))
        ready = payload.get("ready_nodes", [])
        required = payload.get("required_nodes", 8)
        self.metrics["imu"].configure(text=f"{len(ready)} / {required}", fg=TEAL if len(ready) >= required else INK)
        nodes = payload.get("gateway", {}).get("nodes", {})
        stamp = time.perf_counter_ns()
        for index, node in enumerate(self.node_labels):
            stats = nodes.get(str(index + 1), {})
            gaps = stats.get("packet_gaps" if phase == "preview" else "record_packet_gaps", 0)
            connected = index + 1 in ready
            last = stats.get("last_receive_ns", 0)
            receiving = last > 0 and stamp - last < config["gateway"]["stale_seconds"] * 1e9
            state = '동기화' if connected else '동기화 중' if receiving else '수신 끊김' if last else '대기'
            rate = payload.get("node_rates", {}).get(str(index + 1))
            detail = f"\n{rate:.1f} Hz" if rate is not None else ""
            if gaps:
                detail += f"\n누락 {gaps} pkt"
            node.configure(text=f"{index + 1:02}\n{state}{detail}",
                           bg="#FFF2DC" if gaps else PALE if connected else "#F1F4F7",
                           fg=AMBER if gaps else TEAL if connected else MUTED)
        clock = payload.get("gateway", {}).get("clock")
        gateway_error = payload.get("gateway_error")
        self.sync_label.configure(text=gateway_error or (f"PC 시각 동기화 · 관측 {clock['points']}회" if clock else "IMU 연결 · 시각 동기화 대기"),
                                  fg=AMBER if gateway_error else MUTED)
        elapsed = payload.get("elapsed", 0)
        self.timer.configure(text=f"{int(elapsed) // 60:02}:{int(elapsed) % 60:02}")
        if phase == "preview":
            self.hint.configure(text=gateway_error or f"카메라 · IMU 확인 중\n동기화 {len(ready)} / {required} · 영상 저장 없음")
        elif phase == "warmup":
            self.hint.configure(text=f"동기화된 IMU {len(ready)} / {required}\n준비 {payload.get('warmup_elapsed', 0):.0f}초 / 제한 {config['gateway']['warmup_timeout_seconds']:g}초")
        elif phase == "recording":
            self.hint.configure(text="원본 영상과 IMU를 기록하고 있습니다." + ("\n데모 · 실제 파일은 저장하지 않습니다." if self.demo else ""))
            if payload.get("imu_loss_seconds", 0) > 0:
                self.hint.configure(text=f"IMU 일시 누락 · 기록 계속 중\n{payload['imu_loss_seconds']:.1f}초 / 허용 {payload['loss_grace_seconds']:g}초")
            if self.active_duration:
                self.progress["value"] = min(100, elapsed / self.active_duration * 100)
        elif phase == "calibration_capture":
            saved, minimum = payload["saved_pairs"], config["calibration"]["min_views"]
            self.timer.configure(text=f"{saved:02} / {minimum:02}")
            self.progress["value"] = min(100, saved / minimum * 100)
            self.hint.configure(text=f"저장 {saved}쌍 · 공통 코너 {payload['common_corners']}개\n20~30쌍 이상, 다양한 자세를 권장합니다.")
            self.calibrate_button.configure(text="촬영 완료 · 보정 계산", command=self.on_finish,
                                            state="normal" if saved >= minimum else "disabled")
        elif phase == "calibrating":
            self.timer.configure(text="계산 중")
            self.hint.configure(text="카메라 내부값과 스테레오 보정값을 계산하고 있습니다.")
            self.calibrate_button.configure(state="disabled")

    def recording_options(self):
        options = recording_options(self.subject.get(), self.action.get(), self.duration.get(), self.unlimited.get())
        from collection.cli import node_count
        options.update(single_camera=self.single_camera.get(), required_nodes=node_count(self.required_nodes.get()))
        return options

    def reset(self, operation, duration=None):
        self.active_duration = duration
        self.rates = [deque(maxlen=24), deque(maxlen=24)]
        self.rate_values = [None, None]
        self.frames = [None, None]
        for index in range(2):
            self.draw_camera(index)
        self.timer.configure(text='00:00')
        self.progress['value'] = 0
        self.hint.configure(text='장치에 연결하고 있습니다.')
        if operation == 'calibrate':
            self.calibrate_button.configure(state='disabled')

    def set_busy(self, busy, operation, stopping):
        can_preview = busy and operation == 'preview' and not stopping
        self.preview_button.configure(text='미리보기 종료' if can_preview else '카메라 확인',
                                      state='normal' if not busy or can_preview else 'disabled')
        self.start_button.configure(state='normal' if not busy or can_preview else 'disabled',
                                    text='미리보기 종료 후 수집' if can_preview else '●   수집 시작')
        self.stop_button.configure(state='normal' if busy and not stopping else 'disabled')
        for widget in self.session_controls:
            widget.configure(state='disabled' if busy else 'normal')
        if not busy:
            self.calibrate_button.configure(text='카메라 보정 시작', command=lambda: self.on_request('calibrate'), state='normal')
        elif operation != 'calibrate':
            self.calibrate_button.configure(state='normal' if can_preview else 'disabled')

    def show_result(self, result, last_snapshot, stopping):
        metadata = result.get('metadata', {})
        self.hint.configure(text='세션 기록에서 저장 결과를 확인하세요.' if result.get('session') else '다음 작업을 시작할 수 있습니다.')
        if result['operation'] == 'record':
            elapsed = metadata.get('record_elapsed_seconds', (last_snapshot or {}).get('elapsed', 0))
            if self.demo and not stopping and self.active_duration:
                elapsed = max(elapsed, self.active_duration)
            self.timer.configure(text=f'{int(elapsed) // 60:02}:{int(elapsed) % 60:02}')
            if self.active_duration:
                self.progress['value'] = min(100, elapsed / self.active_duration * 100)
        elif result['operation'] == 'calibrate':
            self.timer.configure(text=RESULT_LABELS.get(result['status'], result['status']))
        for index, detail in enumerate(self.camera_details):
            stats = metadata.get('cameras', {}).get('ab'[index], {})
            rate = stats.get('written_rate_hz')
            text = f"{rate:.1f} fps · {stats['written']:,}프레임 · 종료" if rate is not None else '최근 프레임 · 연결 종료'
            detail.configure(text=text, fg=MUTED)
        if metadata.get('cameras'):
            stats = (metadata['cameras'].get(name, {}) for name in ('a', 'b'))
            rates = (f"{s['written_rate_hz']:.1f}" if s.get('written_rate_hz') is not None else '—' for s in stats)
            self.metrics['fps'].configure(text=' / '.join(rates))
        for index, node in enumerate(self.node_labels):
            node.configure(text=f'{index + 1:02}\n대기', bg='#F1F4F7', fg=MUTED)
        self.metrics['imu'].configure(text='0 / 8', fg=INK)
        self.sync_label.configure(text='수집 준비 시 연결 · 시각 확인')

    def show_overview(self, config, free_gb, calibration_rms):
        for index, name in enumerate(('a', 'b')):
            self.camera_headers[index].configure(text=f"CAMERA {name.upper()}   /   장치 {config['cameras'][name]}")
        disk = self.metrics['disk']
        if free_gb is None:
            disk.configure(text='확인 필요', fg=AMBER)
        else:
            disk.configure(text=f'{free_gb:.1f} GB', fg=AMBER if free_gb < 10 else INK)
        self.metrics['calibration'].configure(text='보정 필요' if calibration_rms is None else f'{calibration_rms:.2f} px',
                                               fg=AMBER if calibration_rms is None else TEAL)
