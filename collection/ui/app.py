"""Application coordinator: navigation, settings persistence and operation lifecycle."""

from datetime import datetime
import json
import os
from pathlib import Path
import queue
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox

from config.settings import load_config, resolve_path, write_json
from ..calibrate import make_board, validate_calibration
from .controller import CollectionController
from .dashboard import DashboardView
from .history import HistoryView
from .presentation import PHASE_LABELS, RESULT_LABELS, result_message, session_rows
from .settings import SettingsView
from .theme import AMBER, BG, FONT, INK, MUTED, NAVY, PALE, RED, TEAL, WHITE, configure_styles, label


class CollectionApp:
    def __init__(self, root, config_path, *, demo=False):
        self.root, self.config_path = root, Path(config_path).resolve()
        self.config = load_config(self.config_path)
        self.controller = CollectionController(demo=demo)
        self.demo, self.closing, self.pending = demo, False, None
        self.last_version, self.last_phase = -1, None
        self.current_page = "dashboard"
        self.ports = {}
        root.title("MOTION LAB · 데이터 수집" + (" · DEMO" if demo else ""))
        root.configure(bg=BG)
        root.tk.call("tk", "scaling", 1.333)
        root.geometry(f"{min(1440, root.winfo_screenwidth() - 70)}x{min(920, root.winfo_screenheight() - 90)}")
        root.minsize(1120, 740)
        root.option_add("*Font", (FONT, 10))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<MouseWheel>", self.scroll_page)
        configure_styles(root)
        self._layout()
        self.settings.fill(self.config, self.config_path)
        self.refresh_ports()
        self.refresh_overview()
        self.refresh_history()
        self.log("데모 모드입니다. 실제 장치를 열거나 데이터를 저장하지 않습니다." if demo else
                 "장치 설정과 보정을 확인한 뒤 수집을 시작하세요.")
        root.after(120, self.poll)

    def _layout(self):
        sidebar = tk.Frame(self.root, bg=NAVY, width=184)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        label(sidebar, "M /", size=27, color="#8BD1BA", bold=True).pack(anchor="w", padx=24, pady=(30, 0))
        label(sidebar, "MOTION LAB", size=12, color=WHITE, bold=True).pack(anchor="w", padx=24, pady=(5, 0))
        label(sidebar, "CAPTURE WORKSPACE", size=8, color="#859CAC").pack(anchor="w", padx=24, pady=(5, 38))
        self.nav = {}
        for key, title in (("dashboard", "01   데이터 수집"), ("settings", "02   장치 · 보정 설정"), ("history", "03   세션 기록")):
            item = tk.Button(sidebar, text=title, anchor="w", command=lambda k=key: self.show_page(k),
                             font=(FONT, 10, "bold"), bg=NAVY, fg="#AABAC7", bd=0, padx=20, pady=15,
                             activebackground="#203C4D", activeforeground=WHITE, cursor="hand2")
            item.pack(fill="x", padx=10, pady=3)
            self.nav[key] = item
        bottom = tk.Frame(sidebar, bg=NAVY)
        bottom.pack(side="bottom", fill="x", padx=24, pady=24)
        label(bottom, "LOCAL COLLECTION", size=8, color="#8BD1BA", bold=True).pack(anchor="w")
        label(bottom, "카메라 2대 + IMU 8대\n원본 데이터 · 시각 기록", size=9, color="#91A5B6", justify="left").pack(anchor="w", pady=(8, 0))
        main = tk.Frame(self.root, bg=BG, padx=26, pady=22)
        main.pack(fill="both", expand=True)
        head = tk.Frame(main, bg=BG)
        head.pack(fill="x", pady=(0, 14))
        titlebox = tk.Frame(head, bg=BG)
        titlebox.pack(side="left")
        self.page_title = label(titlebox, "데이터 수집", size=23, bold=True)
        self.page_title.pack(anchor="w")
        self.page_subtitle = label(titlebox, "장치를 확인하고, 하나의 세션으로 기록하세요.", color=MUTED)
        self.page_subtitle.pack(anchor="w", pady=(5, 0))
        self.status_badge = label(head, "●  데모 모드" if self.demo else "●  대기", color=TEAL, bold=True, bg=PALE, padx=16, pady=9)
        self.status_badge.pack(side="right", padx=(12, 0))
        self.clock_label = label(head, "", color=MUTED, size=9)
        self.clock_label.pack(side="right")
        self.banner = label(main, "", bg="#EAF0F5", color=MUTED, anchor="w", padx=14, pady=9, wraplength=960, justify="left")
        self.banner.pack(fill="x", pady=(0, 14))
        self.content = tk.Frame(main, bg=BG)
        self.content.pack(fill="both", expand=True)
        self.content.rowconfigure(0, weight=1)
        self.content.columnconfigure(0, weight=1)
        self.dashboard = DashboardView(self.content, on_request=self.request, on_stop=self.stop,
                                       on_finish=self.finish_calibration, demo=self.demo)
        self.settings = SettingsView(self.content, on_save=self.save_settings, on_load=self.load_settings,
                                     on_ports=self.refresh_ports, on_board=self.open_board)
        self.history = HistoryView(self.content, on_refresh=self.refresh_history, on_open=self.open_path)
        self.pages = {"dashboard": self.dashboard, "settings": self.settings, "history": self.history}
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")
        footer = tk.Frame(main, bg=BG)
        footer.pack(fill="x", pady=(12, 0))
        self.path_label = label(footer, "", size=9, color=MUTED, anchor="w")
        self.path_label.pack(side="left", fill="x", expand=True)
        tk.Button(footer, text="저장 폴더 열기 ↗", command=self.open_output, bd=0,
                  bg=BG, fg=TEAL, cursor="hand2", font=(FONT, 9, "bold")).pack(side="right")
        self.show_page("dashboard")

    def show_page(self, key):
        self.current_page = key
        for name, page in self.pages.items():
            if name == key:
                page.grid()
            else:
                page.grid_remove()
            self.nav[name].configure(bg="#254253" if name == key else NAVY,
                                     fg=WHITE if name == key else "#AABAC7")
        titles = {
            "dashboard": ("데이터 수집", "장치를 확인하고, 하나의 세션으로 기록하세요."),
            "settings": ("장치 · 보정 설정", "촬영 환경에 맞춰 설정하고 저장하세요."),
            "history": ("세션 기록", "원본 영상, IMU와 수집 품질을 함께 확인하세요."),
        }
        self.page_title.configure(text=titles[key][0])
        self.page_subtitle.configure(text=titles[key][1])

    def scroll_page(self, event):
        canvas = getattr(self.pages[self.current_page], "scroll_canvas", None)
        if canvas is not None:
            canvas.yview_scroll(-int(event.delta / 120), "units")

    def notice(self, text, *, error=False):
        self.banner.configure(text=text, bg="#FBECEC" if error else "#EAF0F5", fg=RED if error else INK)

    def log(self, text):
        self.dashboard.log(text)

    def refresh_ports(self):
        try:
            from serial.tools import list_ports
            self.ports = {port.device: port.description for port in list_ports.comports()}
            self.settings.show_ports(self.ports)
        except Exception as exc:
            self.ports = {}
            self.settings.show_ports(self.ports, error=str(exc))

    def save_settings(self):
        if self.controller.busy:
            return
        try:
            updated = self.settings.edited_config(self.config)
            if not self.demo:
                write_json(self.config_path, updated)
            self.config = updated
            self.refresh_overview()
            self.refresh_history()
            message = ("데모 설정을 적용했습니다. 파일은 변경하지 않습니다." if self.demo else
                       "설정을 저장했습니다. 카메라 번호 · 해상도 · 보드가 바뀌면 보정을 다시 진행하세요.")
            self.log(message)
            self.notice(message)
        except Exception as exc:
            self.notice(str(exc), error=True)

    def load_settings(self):
        if self.controller.busy:
            return
        path = filedialog.askopenfilename(parent=self.root, title="수집 설정 파일 선택", filetypes=[("JSON 설정", "*.json")])
        if not path:
            return
        try:
            config = load_config(Path(path))
            self.config, self.config_path = config, Path(path).resolve()
            self.settings.fill(self.config, self.config_path)
            self.refresh_ports()
            self.refresh_overview()
            self.refresh_history()
            self.notice("설정 파일을 불러왔습니다.")
        except Exception as exc:
            self.notice(str(exc), error=True)

    def refresh_overview(self):
        output = resolve_path(self.config_path, self.config["output_directory"])
        self.path_label.configure(text=f"저장 위치   {output}")
        ancestor = output
        while not ancestor.exists() and ancestor.parent != ancestor:
            ancestor = ancestor.parent
        try:
            free_gb = shutil.disk_usage(ancestor).free / 1024 ** 3
        except OSError:
            free_gb = None
        try:
            _, paths = validate_calibration(self.config, self.config_path)
            stereo = json.loads(paths["stereo.json"].read_text(encoding="utf-8"))
            calibration_rms = stereo["rms_stereo_error"]
        except Exception:
            calibration_rms = None
        self.dashboard.show_overview(self.config, free_gb, calibration_rms)
        if self.demo:
            self.notice("데모 모드 · 가상 영상과 센서 상태를 표시합니다. 실제 장치 연결과 파일 저장은 하지 않습니다.")
        elif calibration_rms is None:
            self.notice("카메라 보정이 필요합니다. 보드 촬영을 마친 뒤 수집을 시작하세요.")
        elif self.config["gateway"]["port"] not in self.ports:
            self.notice(f"보정은 준비되었습니다. 게이트웨이 {self.config['gateway']['port']} 연결을 확인하세요.")
        else:
            self.notice("카메라 확인으로 구도를 확인하세요. 카메라 위치 · 초점이 보정 당시와 같아야 합니다.")

    def request(self, operation):
        if self.closing:
            return
        if self.controller.busy:
            if self.controller.operation == "preview":
                if operation != "preview":
                    self.pending = operation
                self.stop()
            return
        try:
            options = self.dashboard.recording_options() if operation == "record" else {}
            if operation == "preview":
                options["single_camera"] = self.dashboard.single_camera.get()
                from collection.cli import node_count
                options["required_nodes"] = node_count(self.dashboard.required_nodes.get())
            if operation == "record" and not self.demo:
                if not options.get("single_camera"):
                    validate_calibration(self.config, self.config_path)
                self.refresh_ports()
                if self.config["gateway"]["port"] not in self.ports:
                    raise ValueError(f"게이트웨이 {self.config['gateway']['port']}을 찾지 못했습니다. 장치 설정에서 포트를 확인하세요.")
            self.dashboard.reset(operation, options.get("duration"))
            self.last_phase = None
            self.show_page("dashboard")
            self.controller.start(operation, self.config, self.config_path, **options)
            messages = {
                "preview": "카메라와 IMU를 확인합니다. 시각 동기화에는 최소 약 15초가 걸릴 수 있습니다.",
                "calibrate": "보드를 양쪽 카메라에 보여 주세요. 자세를 다양하게 바꾸고 잠시 멈추세요.",
                "record": "장치를 연결하고 시각 동기화를 준비합니다. 준비가 완료되면 자동으로 수집합니다.",
            }
            self.notice(messages[operation])
            self.log(messages[operation])
            self.status_badge.configure(text="●  연결 중", fg=AMBER, bg="#FFF2DC")
        except Exception as exc:
            self.notice(str(exc), error=True)
            self.log(str(exc))

    def stop(self):
        if self.controller.busy:
            self.controller.stop()
            self.status_badge.configure(text="●  마무리 중", fg=AMBER, bg="#FFF2DC")
            self.notice("작업을 종료하고 파일을 마무리하고 있습니다. 잠시 기다려 주세요.")
            self.log("종료 요청 · 파일 마무리 중")

    def finish_calibration(self):
        self.controller.finish_calibration()
        self.dashboard.calibrate_button.configure(state="disabled")
        self.notice("촬영을 마치고 보정값을 계산합니다. 기준을 통과하면 활성 보정을 갱신합니다.")

    def update_progress(self, payload):
        if self.controller.stop_event.is_set():
            return
        phase = payload["phase"]
        if phase != self.last_phase:
            title = PHASE_LABELS.get(phase, phase)
            self.status_badge.configure(text=f"●  {title}" + (" · DEMO" if self.demo else ""), fg=TEAL, bg=PALE)
            self.log(title)
            self.last_phase = phase
        self.dashboard.update_progress(payload, self.config)

    def poll(self):
        self.clock_label.configure(text=datetime.now().strftime("%Y.%m.%d  %H:%M"))
        version, payload = self.controller.latest()
        if version != self.last_version and payload:
            self.last_version = version
            self.update_progress(payload)
        try:
            while True:
                self.handle_result(self.controller.events.get_nowait())
        except queue.Empty:
            pass
        busy = self.controller.busy
        self.dashboard.set_busy(busy, self.controller.operation, self.controller.stop_event.is_set())
        self.settings.set_busy(busy)
        if not busy and self.pending and not self.closing:
            pending, self.pending = self.pending, None
            self.request(pending)
        if self.closing and not busy:
            self.root.destroy()
            return
        self.root.after(120, self.poll)

    def handle_result(self, result):
        status = result["status"]
        failed = status == "failed"
        self.refresh_ports()
        self.refresh_overview()
        self.refresh_history()
        title = RESULT_LABELS.get(status, status)
        self.status_badge.configure(text=f"●  {title}" + (" · DEMO" if self.demo else ""),
                                    fg=RED if failed else AMBER if status == "complete_with_gaps" else TEAL,
                                    bg="#FBECEC" if failed else PALE)
        message = result_message(result, demo=self.demo)
        self.notice(message, error=failed)
        self.log(message)
        self.dashboard.show_result(result, self.controller.latest()[1], self.controller.stop_event.is_set())
        if failed:
            self.pending = None

    def refresh_history(self):
        root = resolve_path(self.config_path, self.config["output_directory"])
        self.history.display(session_rows(root))

    def open_path(self, path):
        try:
            os.startfile(str(path))
        except OSError as exc:
            self.notice(f"파일을 열지 못했습니다: {exc}", error=True)

    def open_output(self):
        path = resolve_path(self.config_path, self.config["output_directory"])
        if path.is_dir():
            self.open_path(path)
        else:
            self.notice("아직 수집 폴더가 없습니다. 첫 수집을 시작하면 생성합니다.")

    def open_board(self):
        if self.demo:
            self.notice("데모에서는 파일을 생성하지 않습니다. 실제 모드에서 보드를 생성하세요.")
            return
        try:
            self.open_path(make_board(self.config, self.config_path))
        except Exception as exc:
            self.notice(str(exc), error=True)

    def close(self):
        self.closing, self.pending = True, None
        if self.controller.busy:
            self.stop()
            self.notice("파일 마무리 후 창을 닫습니다. 저장 중에는 프로그램을 강제 종료하지 마세요.")
        else:
            self.root.destroy()


def launch(config_path, *, demo=False):
    root = tk.Tk()
    try:
        CollectionApp(root, config_path, demo=demo)
    except Exception as exc:
        messagebox.showerror("수집 화면 시작 실패", str(exc), parent=root)
        root.destroy()
        raise
    root.mainloop()
