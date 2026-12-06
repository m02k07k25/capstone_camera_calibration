"""Shared colors, widget factories and ttk styles."""

import tkinter as tk
from tkinter import ttk

BG = "#F3F5F8"
WHITE = "#FFFFFF"
INK = "#172536"
MUTED = "#718094"
LINE = "#E2E7EE"
NAVY = "#142536"
TEAL = "#087F74"
PALE = "#E9F6F1"
AMBER = "#A76516"
RED = "#BE4545"
FONT = "맑은 고딕"


def label(parent, text="", *, size=10, color=INK, bold=False, bg=None, **kwargs):
    return tk.Label(parent, text=text, font=(FONT, size, "bold" if bold else "normal"),
                    fg=color, bg=bg or parent.cget("bg"), **kwargs)


def button(parent, text, command, *, primary=False, danger=False, **kwargs):
    color = RED if danger else TEAL if primary else INK
    return tk.Button(parent, text=text, command=command, font=(FONT, 10, "bold"),
                     bg=color if primary or danger else "#EDF1F5",
                     fg=WHITE if primary or danger else color,
                     activebackground="#D8EAE5" if not danger else "#F4DCDC",
                     activeforeground=INK, disabledforeground="#A0ABB6", bd=0,
                     relief="flat", cursor="hand2", padx=14, pady=9, **kwargs)


def card(parent, **kwargs):
    return tk.Frame(parent, bg=WHITE, highlightbackground=LINE, highlightthickness=1, **kwargs)


def configure_styles(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TEntry", fieldbackground=WHITE, padding=7, bordercolor=LINE)
    style.configure("TCombobox", fieldbackground=WHITE, padding=6, bordercolor=LINE)
    style.configure("TCheckbutton", background=WHITE, font=(FONT, 10))
    style.configure("Horizontal.TProgressbar", background=TEAL, troughcolor="#EDF1F5", borderwidth=0)
    style.configure("Treeview", font=(FONT, 10), rowheight=38, background=WHITE,
                    fieldbackground=WHITE, foreground=INK, borderwidth=0)
    style.configure("Treeview.Heading", font=(FONT, 10, "bold"), padding=10,
                    background="#EDF1F5", foreground=MUTED, relief="flat")
    style.map("Treeview", background=[("selected", "#DDF1EA")], foreground=[("selected", INK)])
