"""Session list and selected-session details."""

import tkinter as tk
from tkinter import ttk

from .theme import BG, MUTED, RED, TEAL, button, card, label


class HistoryView(tk.Frame):
    def __init__(self, parent, *, on_refresh, on_open):
        super().__init__(parent, bg=BG)
        self.on_refresh, self.on_open = on_refresh, on_open
        self.sessions = {}
        self._build()

    def _build(self):
        page = self
        tools = tk.Frame(page, bg=BG)
        tools.pack(fill="x", pady=(0, 12))
        label(tools, "수집 결과와 실패 원인을 확인하세요.", color=MUTED).pack(side="left")
        button(tools, "새로고침", self.on_refresh).pack(side="right")
        box = card(page)
        box.pack(fill="both", expand=True)
        columns = ("time", "subject", "action", "status", "duration", "fps")
        self.tree = ttk.Treeview(box, columns=columns, show="headings", selectmode="browse")
        for key, title, width in zip(columns, ("수집 시각", "참가자", "동작", "상태", "시간", "FPS A / B"), (180, 90, 210, 140, 85, 110)):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, minwidth=65, stretch=key == "action")
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.tag_configure("failed", foreground=RED)
        self.tree.tag_configure("complete", foreground=TEAL)
        self.tree.bind("<<TreeviewSelect>>", self.select_session)
        detail = card(page, padx=18, pady=14)
        detail.pack(fill="x", pady=(14, 0))
        self.history_detail = label(detail, "세션을 선택하면 저장 경로와 오류가 표시됩니다.", color=MUTED,
                                    justify="left", anchor="w", wraplength=900)
        self.history_detail.pack(fill="x", pady=(0, 10))
        button(detail, "선택한 세션 폴더 열기 ↗", self.open_selected).pack(anchor="w")

    def select_session(self, event=None):
        selection = self.tree.selection()
        if selection and selection[0] in self.sessions:
            path, metadata = self.sessions[selection[0]]
            messages = metadata.get("errors", []) + metadata.get("quality_flags", [])
            self.history_detail.configure(text=f"{path.parent}\n" + ("\n".join(messages) if messages else "기록된 오류 없음 · 원본 영상과 CSV를 확인하세요."), fg=RED if metadata.get("errors") else MUTED)

    def open_selected(self):
        selection = self.tree.selection()
        if selection and selection[0] in self.sessions:
            self.on_open(self.sessions[selection[0]][0].parent)

    def display(self, rows):
        self.tree.delete(*self.tree.get_children())
        self.sessions.clear()
        for path, metadata, values in rows:
            item = self.tree.insert('', 'end', values=values, tags=(metadata['status'],))
            self.sessions[item] = (path, metadata)
        self.history_detail.configure(text='세션을 선택하면 저장 경로와 오류가 표시됩니다.' if self.sessions else
                                      '저장된 세션이 없습니다. 수집을 마치면 이곳에 표시됩니다.', fg=MUTED)
