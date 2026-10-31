"""Settings form. Reading/saving files is handled by CollectionApp."""

import tkinter as tk
from tkinter import ttk

from .forms import FIELD_GROUPS, apply_fields, field_values
from .theme import BG, WHITE, MUTED, button, card, label


class SettingsView(tk.Frame):
    def __init__(self, parent, *, on_save, on_load, on_ports, on_board):
        super().__init__(parent, bg=BG)
        self.on_save, self.on_load = on_save, on_load
        self.on_ports, self.on_board = on_ports, on_board
        self.fields, self.settings_controls = {}, []
        self._build()

    def _build(self):
        page = self
        tools = tk.Frame(page, bg=BG)
        tools.pack(fill="x", pady=(0, 12))
        self.config_name = label(tools, "", color=MUTED, size=9)
        self.config_name.pack(side="left")
        self.load_button = button(tools, "설정 파일 열기", self.on_load)
        self.load_button.pack(side="right", padx=(8, 0))
        self.save_button = button(tools, "설정 저장", self.on_save, primary=True)
        self.save_button.pack(side="right")
        canvas = tk.Canvas(page, bg=BG, bd=0, highlightthickness=0)
        scroll = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scroll.set)
        form = tk.Frame(canvas, bg=BG)
        window = canvas.create_window(0, 0, window=form, anchor="nw")
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        form.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        self.scroll_canvas = canvas
        for title, subtitle, entries in FIELD_GROUPS:
            box = card(form, padx=20, pady=17)
            box.pack(fill="x", pady=(0, 12))
            label(box, title, size=12, bold=True).pack(anchor="w")
            label(box, subtitle, size=9, color=MUTED, wraplength=900, justify="left").pack(anchor="w", pady=(5, 12))
            grid = tk.Frame(box, bg=WHITE)
            grid.pack(fill="x")
            for index, (key, text, kind, values) in enumerate(entries):
                column, row = index % 3, index // 3
                grid.columnconfigure(column, weight=1, uniform="settings")
                field = tk.Frame(grid, bg=WHITE)
                field.grid(row=row, column=column, sticky="ew", padx=(0, 15), pady=(0, 10))
                label(field, text, size=9, color=MUTED).pack(anchor="w", pady=(0, 4))
                var = tk.StringVar()
                widget = ttk.Entry(field, textvariable=var) if values is None else ttk.Combobox(field, textvariable=var, values=values)
                widget.pack(fill="x")
                self.fields[key] = (var, kind)
                self.settings_controls.append(widget)
                if key == "gateway.port":
                    self.port_combo = widget
            if title == "게이트웨이":
                self.port_hint = label(box, "", color=MUTED, size=9)
                self.port_hint.pack(anchor="w")
                self.refresh_ports_button = button(box, "포트 다시 검색", self.on_ports)
                self.refresh_ports_button.pack(anchor="w", pady=(8, 0))
            if title == "ChArUco 보드 · 촬영":
                self.board_button = button(box, "저장된 설정으로 인쇄 보드 열기", self.on_board)
                self.board_button.pack(anchor="w")

    def fill(self, config, config_path):
        for key, value in field_values(config).items():
            self.fields[key][0].set(value)
        self.config_name.configure(text=str(config_path))

    def edited_config(self, config):
        return apply_fields(config, {key: var.get() for key, (var, _) in self.fields.items()})

    def show_ports(self, ports, error=None):
        self.port_combo.configure(values=tuple(ports))
        text = '  /  '.join(f'{name}: {description}' for name, description in ports.items())
        self.port_hint.configure(text=f'포트 검색 실패: {error}' if error else text or '감지된 COM 포트가 없습니다.')

    def set_busy(self, busy):
        controls = self.settings_controls + [self.save_button, self.load_button,
                                             self.refresh_ports_button, self.board_button]
        for widget in controls:
            widget.configure(state='disabled' if busy else 'normal')
