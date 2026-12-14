"""Compact borderless always-on-top Tkinter control bar for JoeFish 2.0."""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk
from typing import Callable

from capture.dxgi import FrameCapturer
from capture.window_hook import HookedWindow, WindowHooker
from config.profiles import GameProfile, PLATFORM_PROFILES, load_learned_params
from harness.hotkey_guard import HotkeyEmergencyGuard
from harness.live_loop import ContinuousSessionRunner, LiveStatusSnapshot
from harness.types import JoeFishConfig, SessionState
from policy.archetypes import UniversalTablePolicy
from safety.provenance import load_and_verify_config
from safety.session_fsm import JoeFishSessionFsm
from vision.box_store import PersistedBoxStore, SavedBoxes
from vision.template_calibrator import (
    DigitTemplateCalibrator,
    isolate_entries_mask,
    isolate_gold_mask,
)


OUTER_BORDER_BLUE = "#2b4cc4"
BG_DARK = "#0d1117"
BG_PANEL = "#161b22"
BG_TERMINAL = "#090d14"
BG_BTN = "#1f2937"
BG_BTN_HOVER = "#2d3b4e"
FG_PRIMARY = "#f1f5f9"
FG_MUTED = "#94a3b8"
FG_ACCENT = "#60a5fa"
GREEN_START = "#16a34a"
GREEN_START_ACTIVE = "#22c55e"
RED_STOP = "#dc2626"
RED_STOP_ACTIVE = "#ef4444"
TEAL_WEAPON_ON = "#0f766e"
TEAL_WEAPON_ON_ACTIVE = "#14b8a6"
SLATE_WEAPON_OFF = "#374151"
SLATE_WEAPON_OFF_ACTIVE = "#4b5563"

SEAT_LABELS: dict[int, str] = {
    1: "B-Left",
    2: "B-Right",
    3: "T-Left",
    4: "T-Right",
}


def enable_windows_dpi_awareness() -> None:
    """Enable per-monitor DPI awareness on Windows BEFORE creating any Tkinter window."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            pass


def _resolve_config_path(rel_path: str | Path = "config/joefish_v2.json") -> Path:
    """Resolve config JSON locally, via sys._MEIPASS when frozen, or from repo root."""
    candidate = Path(rel_path)
    if candidate.is_file() or candidate.is_absolute():
        return candidate
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / candidate
        if bundled.is_file():
            return bundled
    repo_root = Path(__file__).resolve().parent.parent
    repo_candidate = repo_root / candidate
    if repo_candidate.is_file():
        return repo_candidate
    return candidate


resolve_config_path = _resolve_config_path


class RoiDragOverlay(tk.Toplevel):
    """Fullscreen translucent drag-overlay capturing 1:1 physical screen coordinates."""

    def __init__(
        self,
        parent: tk.Misc,
        label: str,
        on_selected: Callable[[tuple[int, int, int, int]], None],
    ) -> None:
        super().__init__(parent)
        self._on_selected = on_selected
        self._start_x: int = 0
        self._start_y: int = 0
        self._rect_id: int | None = None

        self.overrideredirect(True)
        self.attributes("-topmost", True)
        try:
            self.attributes("-alpha", 0.30)
        except tk.TclError:
            pass

        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self.geometry(f"{sw}x{sh}+0+0")
        self.configure(bg="#0a1224")

        self._canvas = tk.Canvas(
            self,
            bg="#0a1224",
            highlightthickness=0,
            cursor="crosshair",
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)
        self._canvas.create_text(
            sw // 2,
            36,
            text=f"Drag to select {label} ROI  (Release to save, Esc to cancel)",
            fill="#facc15",
            font=("TkDefaultFont", 14, "bold"),
        )

        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Escape>", lambda _e: self.destroy())
        self.focus_force()

    def _on_press(self, event: tk.Event[tk.Canvas]) -> None:
        self._start_x = int(event.x_root)
        self._start_y = int(event.y_root)
        if self._rect_id is not None:
            self._canvas.delete(self._rect_id)
        self._rect_id = self._canvas.create_rectangle(
            event.x,
            event.y,
            event.x,
            event.y,
            outline="#38bdf8",
            width=2,
            fill="#1d4ed8",
            stipple="gray25",
        )

    def _on_drag(self, event: tk.Event[tk.Canvas]) -> None:
        if self._rect_id is not None:
            x0 = self._start_x - self.winfo_rootx()
            y0 = self._start_y - self.winfo_rooty()
            self._canvas.coords(self._rect_id, x0, y0, event.x, event.y)

    def _on_release(self, event: tk.Event[tk.Canvas]) -> None:
        end_x = int(event.x_root)
        end_y = int(event.y_root)
        x1, x2 = sorted((self._start_x, end_x))
        y1, y2 = sorted((self._start_y, end_y))
        self.destroy()
        if (x2 - x1) >= 8 and (y2 - y1) >= 8:
            self._on_selected((x1, y1, x2, y2))


class PointClickOverlay(tk.Toplevel):
    """Fullscreen translucent single-click picker capturing a 1:1 physical screen coordinate."""

    def __init__(
        self,
        parent: tk.Misc,
        label: str,
        on_selected: Callable[[tuple[int, int]], None],
    ) -> None:
        super().__init__(parent)
        self._on_selected = on_selected

        self.overrideredirect(True)
        self.attributes("-topmost", True)
        try:
            self.attributes("-alpha", 0.30)
        except tk.TclError:
            pass

        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self.geometry(f"{sw}x{sh}+0+0")
        self.configure(bg="#0a1224")

        self._canvas = tk.Canvas(
            self,
            bg="#0a1224",
            highlightthickness=0,
            cursor="crosshair",
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)
        self._canvas.create_text(
            sw // 2,
            36,
            text=f"Click once on {label}  (Esc to cancel)",
            fill="#facc15",
            font=("TkDefaultFont", 14, "bold"),
        )
        self._canvas.bind("<ButtonPress-1>", self._on_click)
        self.bind("<Escape>", lambda _e: self.destroy())
        self.focus_force()

    def _on_click(self, event: tk.Event[tk.Canvas]) -> None:
        px = int(event.x_root)
        py = int(event.y_root)
        self.destroy()
        self._on_selected((px, py))


class JoeFishApp:
    """Compact draggable dark floating control window wired to the JoeFish 2.0 runtime."""

    WINDOW_WIDTH = 780
    WINDOW_HEIGHT = 296

    def __init__(
        self,
        *,
        config_path: str | Path = "config/joefish_v2.json",
        universal_tables_path: str | Path = "config/universal_fish_tables.json",
        boxes_path: str | Path = "config/boxes.json",
        templates_path: str | Path = "telemetry/templates/session_templates.json",
        root: tk.Tk | None = None,
    ) -> None:
        enable_windows_dpi_awareness()

        self.config_path: Path = _resolve_config_path(config_path)
        self.universal_tables_path: Path = _resolve_config_path(universal_tables_path)
        self.config: JoeFishConfig = load_and_verify_config(self.config_path)
        self.universal_policy: UniversalTablePolicy = UniversalTablePolicy(
            config_path=self.universal_tables_path
        )
        self.learned_generation, _ = load_learned_params()

        self.box_store: PersistedBoxStore = PersistedBoxStore(boxes_path)
        self.boxes: SavedBoxes = self.box_store.load()
        self._base_templates_path: Path = Path(templates_path)
        self._custom_templates_path: bool = (
            str(templates_path) != "telemetry/templates/session_templates.json"
        )
        self.calibrator: DigitTemplateCalibrator = DigitTemplateCalibrator(templates_path)
        self.window_hooker: WindowHooker = WindowHooker()
        self.hooked_window: HookedWindow | None = None

        self.fsm: JoeFishSessionFsm = JoeFishSessionFsm()
        self.runner: ContinuousSessionRunner | None = None
        self._closed: bool = False
        self._maximized: bool = False
        self._minimized_for_session: bool = False
        self._was_running: bool = False
        self._normal_geometry: str = f"{self.WINDOW_WIDTH}x{self.WINDOW_HEIGHT}+80+80"
        self._drag_offset_x: int = 0
        self._drag_offset_y: int = 0
        self._settings_dialog: tk.Toplevel | None = None

        self.root: tk.Tk = root if root is not None else tk.Tk()
        self.root.title("JOE FISH 2.0")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=OUTER_BORDER_BLUE)
        self.root.geometry(self._normal_geometry)

        default_platform = next(iter(PLATFORM_PROFILES.keys()))
        # Runtime settings vars
        self.bankroll_var = tk.StringVar(value="1000")
        self.goal_var = tk.StringVar(value=str(int(1000 + self.config.target_profit)))
        self.platform_var = tk.StringVar(value=default_platform)
        self.profile_var = tk.StringVar(value="")

        self.max_drawdown_var = tk.StringVar(value=f"{self.config.max_drawdown_percent:.1f}")
        self.dxgi_var = tk.BooleanVar(value=self.config.dxgi_gpu_capture_enabled)
        self.jackpot_var = tk.BooleanVar(value=self.config.jackpot_ocr_enabled)
        self.auto_sync_var = tk.BooleanVar(value=self.config.auto_sync_balance)
        self.neural_var = tk.BooleanVar(value=self.config.neural_classifier_enabled)
        self.rl_var = tk.BooleanVar(value=self.config.enable_rl_policy)
        self.dry_run_var = tk.BooleanVar(value=False)
        self.auto_tune_var = tk.BooleanVar(value=False)
        self.minimize_on_start_var = tk.BooleanVar(value=True)
        self.weapon_switching_var = tk.BooleanVar(value=True)
        self.enforce_guardrails_var = tk.BooleanVar(value=self.universal_policy.enforce_guardrails)
        self.smooth_cursor_var = tk.BooleanVar(value=True)
        self.async_input_var = tk.BooleanVar(value=True)

        init_profile = PLATFORM_PROFILES[default_platform][0]
        init_arch = self.universal_policy.classify_table(init_profile.name).short_label
        self._latest_snapshot = LiveStatusSnapshot(
            state=self.fsm.state.value,
            archetype_label=init_arch,
            backend="dxgi" if (sys.platform == "win32" and self.dxgi_var.get()) else "mss",
            param_generation=self.learned_generation,
            anchor_balance=1000.0,
            current_balance=1000.0,
            goal_balance=1000.0 + self.config.target_profit,
            stake=self.config.base_bet,
            seat_index=self.boxes.seat_index,
            status_message="Ready. Hook a window or press START (F8).",
            weapon_switching_enabled=self.weapon_switching_var.get(),
        )

        self._configure_ttk_theme()
        self._build_ui()
        self._populate_profiles_for_platform(self.platform_var.get())
        self._refresh_info_panel()

        # Hotkey guard (Win32 GetAsyncKeyState) + local Tk bindings
        self.hotkey_guard = HotkeyEmergencyGuard(
            self.fsm,
            on_start=lambda: self.root.after(0, self.on_start_clicked),
            on_disarm=lambda: self.root.after(0, lambda: self.on_stop_clicked(is_estop=False)),
            on_estop=lambda: self.root.after(0, lambda: self.on_stop_clicked(is_estop=True)),
        )
        self.hotkey_guard.start()

        self.root.bind("<Escape>", lambda _e: self.on_stop_clicked(is_estop=True))
        self.root.bind("<F8>", lambda _e: self.on_start_clicked())
        self.root.bind("<F9>", lambda _e: self.on_stop_clicked(is_estop=False))
        self.root.bind("<Map>", self._on_window_map)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self._schedule_ui_tick()

    def _configure_ttk_theme(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_TERMINAL,
            background=BG_BTN,
            foreground=FG_PRIMARY,
            arrowcolor=FG_ACCENT,
            bordercolor=OUTER_BORDER_BLUE,
            lightcolor=BG_PANEL,
            darkcolor=BG_PANEL,
            selectbackground=OUTER_BORDER_BLUE,
            selectforeground=FG_PRIMARY,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_TERMINAL)],
            foreground=[("readonly", FG_PRIMARY)],
            selectbackground=[("readonly", BG_TERMINAL)],
            selectforeground=[("readonly", FG_PRIMARY)],
        )

    def _build_ui(self) -> None:
        # Outer #2b4cc4 blue border frame wrapping the dark interior.
        self.outer_frame = tk.Frame(self.root, bg=OUTER_BORDER_BLUE, bd=0)
        self.outer_frame.pack(fill=tk.BOTH, expand=True)

        self.inner_frame = tk.Frame(self.outer_frame, bg=BG_DARK, bd=0)
        self.inner_frame.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)

        # ---- TOP BAR ----
        self.top_bar = tk.Frame(self.inner_frame, bg=BG_PANEL, height=36)
        self.top_bar.pack(fill=tk.X, side=tk.TOP)
        self.top_bar.pack_propagate(False)

        self.brand_label = tk.Label(
            self.top_bar,
            text="JOE FISH",
            bg=BG_PANEL,
            fg=FG_ACCENT,
            font=("Segoe UI", 11, "bold"),
            padx=10,
            cursor="fleur",
        )
        self.brand_label.pack(side=tk.LEFT)

        tk.Label(
            self.top_bar,
            text="Bankroll:",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(6, 3))

        self.bankroll_entry = tk.Entry(
            self.top_bar,
            textvariable=self.bankroll_var,
            width=9,
            bg=BG_TERMINAL,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
            font=("Consolas", 9, "bold"),
        )
        self.bankroll_entry.pack(side=tk.LEFT, padx=(0, 8), ipady=2)

        tk.Label(
            self.top_bar,
            text="Goal:",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 3))

        self.goal_entry = tk.Entry(
            self.top_bar,
            textvariable=self.goal_var,
            width=9,
            bg=BG_TERMINAL,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
            font=("Consolas", 9, "bold"),
        )
        self.goal_entry.pack(side=tk.LEFT, padx=(0, 8), ipady=2)

        # Custom window controls top-right: —, □, ✕
        self.close_btn = tk.Button(
            self.top_bar,
            text="✕",
            command=self.close,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            activebackground=RED_STOP,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=0,
            width=3,
            font=("Segoe UI", 10, "bold"),
            bd=0,
        )
        self.close_btn.pack(side=tk.RIGHT, fill=tk.Y)

        self.max_btn = tk.Button(
            self.top_bar,
            text="□",
            command=self.toggle_maximize,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            activebackground=BG_BTN_HOVER,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=0,
            width=3,
            font=("Segoe UI", 10, "bold"),
            bd=0,
        )
        self.max_btn.pack(side=tk.RIGHT, fill=tk.Y)

        self.min_btn = tk.Button(
            self.top_bar,
            text="—",
            command=self.minimize_window,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            activebackground=BG_BTN_HOVER,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=0,
            width=3,
            font=("Segoe UI", 10, "bold"),
            bd=0,
        )
        self.min_btn.pack(side=tk.RIGHT, fill=tk.Y)

        self.diag_btn = tk.Button(
            self.top_bar,
            text="Diag",
            command=self.open_diagnostics_dialog,
            bg=BG_PANEL,
            fg=FG_ACCENT,
            activebackground=BG_BTN_HOVER,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=0,
            padx=6,
            font=("Segoe UI", 8, "bold"),
            bd=0,
        )
        self.diag_btn.pack(side=tk.RIGHT, fill=tk.Y)

        # Bind window dragging on the top bar & brand title.
        for drag_widget in (self.top_bar, self.brand_label):
            drag_widget.bind("<ButtonPress-1>", self._start_drag)
            drag_widget.bind("<B1-Motion>", self._on_drag)

        # Thin blue separator under top bar
        tk.Frame(self.inner_frame, bg=OUTER_BORDER_BLUE, height=2).pack(fill=tk.X)

        # ---- BODY GRID ----
        self.body = tk.Frame(self.inner_frame, bg=BG_DARK)
        self.body.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.body.grid_columnconfigure(0, weight=0, minsize=108)
        self.body.grid_columnconfigure(1, weight=3, minsize=290)
        self.body.grid_columnconfigure(2, weight=2, minsize=190)
        self.body.grid_rowconfigure(0, weight=1)
        self.body.grid_rowconfigure(1, weight=1)
        self.body.grid_rowconfigure(2, weight=2)

        # ---- LEFT COLUMN: 3 stacked square buttons ----
        self.hook_btn = tk.Button(
            self.body,
            text="HOOK /\nCYCLE",
            command=self.on_hook_cycle_clicked,
            bg=BG_BTN,
            fg=FG_PRIMARY,
            activebackground=BG_BTN_HOVER,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
            font=("Segoe UI", 9, "bold"),
            width=12,
            height=3,
        )
        self.hook_btn.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 6))

        self.seat_btn = tk.Button(
            self.body,
            text=self._seat_button_text(),
            command=self.on_seat_cycle_clicked,
            bg=BG_BTN,
            fg=FG_PRIMARY,
            activebackground=BG_BTN_HOVER,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
            font=("Segoe UI", 9, "bold"),
            width=12,
            height=3,
        )
        self.seat_btn.grid(row=1, column=0, sticky="nsew", padx=(0, 8), pady=(0, 6))

        left_bottom = tk.Frame(self.body, bg=BG_DARK)
        left_bottom.grid(row=2, column=0, sticky="nsew", padx=(0, 8), pady=0)
        left_bottom.grid_rowconfigure(0, weight=1)
        left_bottom.grid_rowconfigure(1, weight=1)
        left_bottom.grid_columnconfigure(0, weight=1)

        self.weapon_switch_btn = tk.Button(
            left_bottom,
            text=self._weapon_button_text(),
            command=self.on_weapon_switch_clicked,
            bg=TEAL_WEAPON_ON if self.weapon_switching_var.get() else SLATE_WEAPON_OFF,
            fg="#ffffff",
            activebackground=TEAL_WEAPON_ON_ACTIVE
            if self.weapon_switching_var.get()
            else SLATE_WEAPON_OFF_ACTIVE,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
            font=("Segoe UI", 8, "bold"),
            width=12,
        )
        self.weapon_switch_btn.grid(row=0, column=0, sticky="nsew", pady=(0, 6))

        self.settings_btn = tk.Button(
            left_bottom,
            text="SETTINGS",
            command=self.open_settings_modal,
            bg=BG_BTN,
            fg=FG_PRIMARY,
            activebackground=BG_BTN_HOVER,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
            font=("Segoe UI", 9, "bold"),
            width=12,
        )
        self.settings_btn.grid(row=1, column=0, sticky="nsew", pady=0)

        # ---- MIDDLE COLUMN: 2 stacked dropdowns (Platform / Game-Room Profile) ----
        mid_top = tk.Frame(self.body, bg=BG_DARK)
        mid_top.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=(0, 6))
        tk.Label(
            mid_top,
            text="Platform",
            bg=BG_DARK,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 2))
        self.platform_combo = ttk.Combobox(
            mid_top,
            textvariable=self.platform_var,
            values=list(PLATFORM_PROFILES.keys()),
            state="readonly",
            style="Dark.TCombobox",
            font=("Segoe UI", 9),
        )
        self.platform_combo.pack(fill=tk.X, ipady=3)
        self.platform_combo.bind("<<ComboboxSelected>>", self._on_platform_changed)

        mid_bot = tk.Frame(self.body, bg=BG_DARK)
        mid_bot.grid(row=1, column=1, sticky="nsew", padx=(0, 8), pady=(0, 6))
        tk.Label(
            mid_bot,
            text="Game / Room Profile",
            bg=BG_DARK,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 2))
        self.profile_combo = ttk.Combobox(
            mid_bot,
            textvariable=self.profile_var,
            values=[],
            state="readonly",
            style="Dark.TCombobox",
            font=("Segoe UI", 9),
        )
        self.profile_combo.pack(fill=tk.X, ipady=3)
        self.profile_combo.bind("<<ComboboxSelected>>", self._on_profile_changed)

        # ---- RIGHT COLUMN: Large bright green START (F8) over compact red STOP (Esc) ----
        right_ctrl = tk.Frame(self.body, bg=BG_DARK)
        right_ctrl.grid(row=0, column=2, rowspan=2, sticky="nsew", pady=(0, 6))
        right_ctrl.grid_rowconfigure(0, weight=3)
        right_ctrl.grid_rowconfigure(1, weight=1)
        right_ctrl.grid_columnconfigure(0, weight=1)

        self.start_btn = tk.Button(
            right_ctrl,
            text="START (F8)",
            command=self.on_start_clicked,
            bg=GREEN_START,
            fg="#ffffff",
            activebackground=GREEN_START_ACTIVE,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=0,
            bd=0,
            font=("Segoe UI", 12, "bold"),
        )
        self.start_btn.grid(row=0, column=0, sticky="nsew", pady=(0, 5))

        self.stop_btn = tk.Button(
            right_ctrl,
            text="STOP (Esc)",
            command=lambda: self.on_stop_clicked(is_estop=True),
            bg=RED_STOP,
            fg="#ffffff",
            activebackground=RED_STOP_ACTIVE,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=0,
            bd=0,
            font=("Segoe UI", 9, "bold"),
        )
        self.stop_btn.grid(row=1, column=0, sticky="nsew")

        # ---- BOTTOM-RIGHT WIDE INFO PANEL (spans Middle + Right columns) ----
        self.info_panel = tk.Frame(
            self.body,
            bg=BG_TERMINAL,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
        )
        self.info_panel.grid(row=2, column=1, columnspan=2, sticky="nsew")

        self.info_text = tk.Label(
            self.info_panel,
            text="",
            bg=BG_TERMINAL,
            fg="#e2e8f0",
            justify=tk.LEFT,
            anchor="nw",
            font=("Consolas", 8),
            padx=8,
            pady=5,
        )
        self.info_text.pack(fill=tk.BOTH, expand=True)

    # ---- Window Drag / Minimize / Maximize / Close ----

    def _start_drag(self, event: tk.Event[tk.Misc]) -> None:
        if self._maximized:
            return
        self._drag_offset_x = int(event.x_root) - self.root.winfo_x()
        self._drag_offset_y = int(event.y_root) - self.root.winfo_y()

    def _on_drag(self, event: tk.Event[tk.Misc]) -> None:
        if self._maximized:
            return
        new_x = int(event.x_root) - self._drag_offset_x
        new_y = int(event.y_root) - self._drag_offset_y
        self.root.geometry(f"+{new_x}+{new_y}")

    def minimize_window(self) -> None:
        """Minimize borderless window cleanly by temporarily releasing overrideredirect."""
        try:
            self.root.overrideredirect(False)
            self.root.iconify()
        except tk.TclError:
            pass

    def restore_window(self) -> None:
        """Restore a minimized window back into borderless always-on-top floating mode."""
        try:
            self.root.deiconify()
            self.root.overrideredirect(True)
            self.root.attributes("-topmost", True)
            self.root.lift()
        except tk.TclError:
            pass

    def _on_window_map(self, _event: tk.Event[tk.Misc]) -> None:
        try:
            if self.root.state() == "normal":
                self.root.overrideredirect(True)
                self.root.attributes("-topmost", True)
        except tk.TclError:
            pass

    def toggle_maximize(self) -> None:
        """Toggle between compact floating bar and full-screen geometry."""
        if not self._maximized:
            self._normal_geometry = self.root.geometry()
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            self.root.geometry(f"{sw}x{sh}+0+0")
            self._maximized = True
        else:
            self.root.geometry(self._normal_geometry)
            self._maximized = False

    # ---- Profile / Seat / Weapon Switch / Hook Actions ----

    def _weapon_button_text(self) -> str:
        return "WEAPONS:\nON" if self.weapon_switching_var.get() else "WEAPONS:\nOFF"

    def _refresh_weapon_button(self) -> None:
        enabled = self.weapon_switching_var.get()
        try:
            self.weapon_switch_btn.configure(
                text=self._weapon_button_text(),
                bg=TEAL_WEAPON_ON if enabled else SLATE_WEAPON_OFF,
                activebackground=TEAL_WEAPON_ON_ACTIVE if enabled else SLATE_WEAPON_OFF_ACTIVE,
            )
        except tk.TclError:
            pass

    def on_weapon_switch_clicked(self) -> bool:
        """Toggle automatic weapon/bet-tier switching ON or OFF (works live mid-session)."""
        new_state = not self.weapon_switching_var.get()
        self.weapon_switching_var.set(new_state)
        if self.runner is not None:
            self.runner.set_weapon_switching(new_state)
        self._refresh_weapon_button()
        self._set_status_message(
            "Weapon Switching: ON (auto bet tiers)"
            if new_state
            else "Weapon Switching: OFF (fixed cannon)"
        )
        return new_state

    def _seat_button_text(self) -> str:
        seat = self.boxes.seat_index
        return f"SEAT #{seat}\n({SEAT_LABELS.get(seat, 'B-Left')})"

    @staticmethod
    def _format_profile_label(profile: GameProfile) -> str:
        return f"{profile.name} ({profile.room_name}, Bet {profile.default_bet:g})"

    def _populate_profiles_for_platform(self, platform: str) -> None:
        profiles = PLATFORM_PROFILES.get(platform, [])
        labels = [self._format_profile_label(p) for p in profiles]
        self.profile_combo["values"] = labels
        if labels:
            self.profile_var.set(labels[0])

    def get_selected_profile(self) -> GameProfile:
        platform = self.platform_var.get()
        default_platform = next(iter(PLATFORM_PROFILES.keys()))
        profiles = PLATFORM_PROFILES.get(platform) or PLATFORM_PROFILES[default_platform]
        selected_label = self.profile_var.get()
        for profile in profiles:
            if self._format_profile_label(profile) == selected_label:
                return profile
        return profiles[0]

    def _resolve_templates_path_for_profile(self, profile: GameProfile) -> Path:
        if self._custom_templates_path:
            return self._base_templates_path
        if profile.hud_layout == "golden_dragon_fkj":
            return self._base_templates_path.with_name("golden_dragon_templates.json")
        return self._base_templates_path

    def _sync_calibrator_for_profile(self, profile: GameProfile) -> None:
        primary_mask = (
            isolate_gold_mask if profile.ocr_mask_mode == "gold" else isolate_entries_mask
        )
        seed_path: Path | None = None
        if profile.hud_layout == "golden_dragon_fkj":
            candidate = _resolve_config_path("config/golden_dragon_templates.json")
            if candidate.is_file():
                seed_path = candidate
        self.calibrator = DigitTemplateCalibrator(
            self._resolve_templates_path_for_profile(profile),
            mask_fn=primary_mask,
            fallback_path=seed_path,
        )

    def _apply_profile_layout(
        self,
        win_rect: tuple[int, int, int, int],
        *,
        seat_index: int | None = None,
        frame_bgr: object | None = None,
    ) -> tuple[int, int]:
        """Compute and save seat ROIs + forbidden click zones for the active platform layout."""
        seat = seat_index if seat_index is not None else self.boxes.seat_index
        prof = self.get_selected_profile()
        if prof.hud_layout == "golden_dragon_fkj":
            canvas_rect = (
                WindowHooker.detect_game_canvas(frame_bgr, win_rect)
                if frame_bgr is not None
                else win_rect
            )
            layout = WindowHooker.golden_dragon_fkj_layout(canvas_rect, seat)
            self.boxes = SavedBoxes(
                seat_index=seat,
                balance_roi=layout["balance_roi"],
                jackpot_roi=layout["jackpot_roi"],
                turret_origin=layout["turret_origin"],
                playfield_roi=layout["playfield_roi"],
                bet_up_origin=layout["bet_up_origin"],
                bet_down_origin=layout["bet_down_origin"],
                bet_badge_roi=layout["bet_badge_roi"],
                lock_on_origin=layout["lock_on_origin"],
                forbidden_zones=layout["forbidden_zones"],
            )
            self.box_store.save(self.boxes)
            return layout["turret_origin"]

        turret, entries_roi, major_jp_roi, safe_playfield_roi = WindowHooker.seat_geometry(
            win_rect, seat
        )
        self.boxes = SavedBoxes(
            seat_index=seat,
            balance_roi=entries_roi,
            jackpot_roi=major_jp_roi,
            turret_origin=turret,
            playfield_roi=safe_playfield_roi,
            bet_up_origin=self.boxes.bet_up_origin,
            bet_down_origin=self.boxes.bet_down_origin,
            bet_badge_roi=self.boxes.bet_badge_roi,
            lock_on_origin=self.boxes.lock_on_origin,
            forbidden_zones=self.boxes.forbidden_zones,
        )
        self.box_store.save(self.boxes)
        return turret

    def auto_map_hud(self, frame_bgr: object | None = None) -> str:
        """Grab one frame (if needed) and auto-map Balance, Playfield, and Weapon/Whirlpool No-Click Zones."""
        win_rect = self.hooked_window.rect if self.hooked_window is not None else (0, 0, 1360, 767)
        prof = self.get_selected_profile()
        captured = frame_bgr
        if captured is None and prof.hud_layout == "golden_dragon_fkj":
            capturer = FrameCapturer(use_dxgi=self.dxgi_var.get())
            try:
                captured = capturer.grab(region=win_rect)
            except Exception:
                captured = None
            finally:
                capturer.close()

        self._apply_profile_layout(win_rect, seat_index=self.boxes.seat_index, frame_bgr=captured)
        zone_count = len(self.boxes.forbidden_zones)
        if prof.hud_layout == "golden_dragon_fkj":
            msg = f"Auto-mapped Golden Dragon HUD ({zone_count} No-Click Zones)"
        else:
            msg = f"Auto-mapped Seat #{self.boxes.seat_index} HUD"
        self._set_status_message(msg)
        return msg

    def _on_platform_changed(self, _event: tk.Event[tk.Misc]) -> None:
        self._populate_profiles_for_platform(self.platform_var.get())
        prof = self.get_selected_profile()
        self._sync_calibrator_for_profile(prof)
        arch = self.universal_policy.classify_table(prof.name).short_label
        self._set_status_message(
            f"Profile: {prof.platform} / {prof.room_name} (Bet {prof.default_bet:g})",
            archetype_label=arch,
        )

    def _on_profile_changed(self, _event: tk.Event[tk.Misc]) -> None:
        prof = self.get_selected_profile()
        self._sync_calibrator_for_profile(prof)
        arch = self.universal_policy.classify_table(prof.name).short_label
        self._set_status_message(
            f"Selected: {prof.name} ({prof.room_name})",
            archetype_label=arch,
        )

    def _cycle_hook(self) -> HookedWindow | None:
        """Hook and cycle candidate target windows prioritized by platform hints."""
        profile = self.get_selected_profile()
        win = self.window_hooker.cycle_hook(hints=profile.window_title_hints)
        self.hooked_window = win
        if win is None:
            self._set_status_message("No visible non-JoeFish windows (>=320x200) found.")
            return None

        captured = None
        if profile.hud_layout == "golden_dragon_fkj":
            capturer = FrameCapturer(use_dxgi=self.dxgi_var.get())
            try:
                captured = capturer.grab(region=win.rect)
            except Exception:
                captured = None
            finally:
                capturer.close()

        self._apply_profile_layout(win.rect, seat_index=self.boxes.seat_index, frame_bgr=captured)
        self._set_status_message(f"Hooked: {win.title} ({win.width}x{win.height})")
        return win

    on_hook_cycle_clicked = _cycle_hook

    def _cycle_seat(self) -> int:
        """Cycle Seat #1 -> #2 -> #3 -> #4 and update turret/Entries/Jackpot/safe playfield ROIs."""
        next_seat = (self.boxes.seat_index % 4) + 1
        win_rect = self.hooked_window.rect if self.hooked_window is not None else (0, 0, 1360, 767)
        turret = self._apply_profile_layout(win_rect, seat_index=next_seat)
        self.seat_btn.configure(text=self._seat_button_text())
        self._set_status_message(
            f"Seat #{next_seat} ({SEAT_LABELS[next_seat]}) turret={turret}"
        )
        return next_seat

    on_seat_cycle_clicked = _cycle_seat

    # ---- Settings Modal Popup ----

    def open_settings_modal(self) -> tk.Toplevel:
        """Open modal settings dialog with drawdown, toggles, ROI/point pickers, and digit calibrator."""
        if self._settings_dialog is not None and self._settings_dialog.winfo_exists():
            self._settings_dialog.lift()
            return self._settings_dialog

        dlg = tk.Toplevel(self.root)
        dlg.title("JoeFish 2.0 — Settings & Calibration")
        dlg.configure(bg=OUTER_BORDER_BLUE)
        dlg.attributes("-topmost", True)
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.geometry("480x640+120+50")
        dlg.bind("<Escape>", lambda _e: dlg.destroy())
        self._settings_dialog = dlg

        body = tk.Frame(dlg, bg=BG_DARK, padx=14, pady=12)
        body.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        tk.Label(
            body,
            text="SETTINGS & CALIBRATION",
            bg=BG_DARK,
            fg=FG_ACCENT,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        # Max Drawdown %
        dd_row = tk.Frame(body, bg=BG_DARK)
        dd_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            dd_row,
            text="Max Drawdown (%):",
            bg=BG_DARK,
            fg=FG_PRIMARY,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)
        tk.Entry(
            dd_row,
            textvariable=self.max_drawdown_var,
            width=8,
            bg=BG_TERMINAL,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
        ).pack(side=tk.RIGHT, ipady=2)

        # Feature Checkboxes
        checks_frame = tk.Frame(body, bg=BG_PANEL, padx=10, pady=8)
        checks_frame.pack(fill=tk.X, pady=(0, 10))
        checkbox_specs = (
            ("DXGI GPU Capture", self.dxgi_var),
            ("Jackpot OCR (Read-Only)", self.jackpot_var),
            ("Auto-Sync Balance", self.auto_sync_var),
            ("Neural Classifier (ONNX)", self.neural_var),
            ("RL Policy Advisor", self.rl_var),
            ("Dry-Run (No Clicks)", self.dry_run_var),
            ("Auto-Tune Soft Params", self.auto_tune_var),
            ("Minimize on Start", self.minimize_on_start_var),
            ("Smooth Cursor Aim", self.smooth_cursor_var),
            ("Async Input Pipeline", self.async_input_var),
        )
        for idx, (label, var) in enumerate(checkbox_specs):
            cb = tk.Checkbutton(
                checks_frame,
                text=label,
                variable=var,
                bg=BG_PANEL,
                fg=FG_PRIMARY,
                activebackground=BG_PANEL,
                activeforeground=FG_PRIMARY,
                selectcolor=BG_TERMINAL,
                highlightthickness=0,
                bd=0,
                anchor="w",
                font=("Segoe UI", 9),
            )
            cb.grid(row=idx // 2, column=idx % 2, sticky="w", padx=4, pady=3)

        self.guardrails_cb = tk.Checkbutton(
            checks_frame,
            text="Enforce Hard Stop-Loss & 20% Trailing Profit Floor",
            variable=self.enforce_guardrails_var,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            activebackground=BG_PANEL,
            activeforeground=FG_PRIMARY,
            selectcolor=BG_TERMINAL,
            highlightthickness=0,
            bd=0,
            anchor="w",
            font=("Segoe UI", 9, "bold"),
        )
        self.guardrails_cb.grid(
            row=(len(checkbox_specs) + 1) // 2,
            column=0,
            columnspan=2,
            sticky="w",
            padx=4,
            pady=(5, 2),
        )

        # Translucent ROI & Turret Calibration Pickers
        roi_frame = tk.Frame(body, bg=BG_PANEL, padx=10, pady=8)
        roi_frame.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            roi_frame,
            text="Screen ROI, Turret & No-Click Exclusion Zones (1:1 Physical Pixels)",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        roi_btns = tk.Frame(roi_frame, bg=BG_PANEL)
        roi_btns.pack(fill=tk.X, pady=(0, 5))
        for col, (lbl, attr) in enumerate(
            (
                ("Balance ROI", "balance_roi"),
                ("Jackpot ROI", "jackpot_roi"),
                ("Playfield ROI", "playfield_roi"),
                ("Bet Badge ROI", "bet_badge_roi"),
            )
        ):
            tk.Button(
                roi_btns,
                text=lbl,
                command=lambda a=attr, name=lbl: self._launch_roi_picker(dlg, name, a),
                bg=BG_BTN,
                fg=FG_PRIMARY,
                activebackground=BG_BTN_HOVER,
                activeforeground="#ffffff",
                relief=tk.FLAT,
                highlightthickness=1,
                highlightbackground=OUTER_BORDER_BLUE,
                font=("Segoe UI", 8, "bold"),
                pady=5,
            ).grid(row=0, column=col, sticky="ew", padx=2)
            roi_btns.grid_columnconfigure(col, weight=1)

        point_btns = tk.Frame(roi_frame, bg=BG_PANEL)
        point_btns.pack(fill=tk.X, pady=(0, 5))
        for col, (lbl, attr) in enumerate(
            (
                ("Bet + Pos", "bet_up_origin"),
                ("Bet - Pos", "bet_down_origin"),
                ("Lock-On Pos", "lock_on_origin"),
            )
        ):
            tk.Button(
                point_btns,
                text=lbl,
                command=lambda a=attr, name=lbl: self._launch_point_picker(dlg, name, a),
                bg=BG_BTN,
                fg=FG_PRIMARY,
                activebackground=BG_BTN_HOVER,
                activeforeground="#ffffff",
                relief=tk.FLAT,
                highlightthickness=1,
                highlightbackground=OUTER_BORDER_BLUE,
                font=("Segoe UI", 8, "bold"),
                pady=5,
            ).grid(row=0, column=col, sticky="ew", padx=3)
            point_btns.grid_columnconfigure(col, weight=1)

        self.forbidden_status_label = tk.Label(
            roi_frame,
            text=self._format_forbidden_zone_status(),
            bg=BG_PANEL,
            fg=FG_ACCENT,
            font=("Consolas", 8),
            anchor="w",
        )

        def _refresh_zone_label() -> None:
            try:
                self.forbidden_status_label.configure(text=self._format_forbidden_zone_status())
            except tk.TclError:
                pass

        def _do_auto_map() -> None:
            self.auto_map_hud()
            _refresh_zone_label()

        def _do_clear_zones() -> None:
            self.clear_forbidden_zones()
            _refresh_zone_label()

        zone_btns = tk.Frame(roi_frame, bg=BG_PANEL)
        zone_btns.pack(fill=tk.X, pady=(0, 4))
        self.auto_map_btn = tk.Button(
            zone_btns,
            text="Auto-Map HUD",
            command=_do_auto_map,
            bg=TEAL_WEAPON_ON,
            fg="#ffffff",
            activebackground=TEAL_WEAPON_ON_ACTIVE,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
            font=("Segoe UI", 8, "bold"),
            pady=5,
        )
        self.auto_map_btn.grid(row=0, column=0, sticky="ew", padx=2)
        self.add_forbidden_btn = tk.Button(
            zone_btns,
            text="+ No-Click Zone",
            command=lambda: self._launch_forbidden_zone_picker(dlg, on_updated=_refresh_zone_label),
            bg=BG_BTN,
            fg=FG_PRIMARY,
            activebackground=BG_BTN_HOVER,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
            font=("Segoe UI", 8, "bold"),
            pady=5,
        )
        self.add_forbidden_btn.grid(row=0, column=1, sticky="ew", padx=2)
        self.clear_forbidden_btn = tk.Button(
            zone_btns,
            text="Clear No-Click",
            command=_do_clear_zones,
            bg=SLATE_WEAPON_OFF,
            fg=FG_PRIMARY,
            activebackground=SLATE_WEAPON_OFF_ACTIVE,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
            font=("Segoe UI", 8, "bold"),
            pady=5,
        )
        self.clear_forbidden_btn.grid(row=0, column=2, sticky="ew", padx=2)
        for col in range(3):
            zone_btns.grid_columnconfigure(col, weight=1)
        self.forbidden_status_label.pack(fill=tk.X, pady=(2, 0))

        # 1-Click Calibrate Digits
        cal_frame = tk.Frame(body, bg=BG_PANEL, padx=10, pady=8)
        cal_frame.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            cal_frame,
            text="Digit Template Calibration (0–9)",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        cal_row = tk.Frame(cal_frame, bg=BG_PANEL)
        cal_row.pack(fill=tk.X)
        truth_var = tk.StringVar(value=self.bankroll_var.get())
        tk.Entry(
            cal_row,
            textvariable=truth_var,
            width=12,
            bg=BG_TERMINAL,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=OUTER_BORDER_BLUE,
            font=("Consolas", 9),
        ).pack(side=tk.LEFT, padx=(0, 8), ipady=2)

        cov_label = tk.Label(
            cal_frame,
            text=self._format_calibration_coverage(),
            bg=BG_PANEL,
            fg=FG_ACCENT,
            font=("Consolas", 8),
            anchor="w",
        )

        def _do_calibrate() -> None:
            msg = self.calibrate_digits_once(truth_var.get())
            cov_label.configure(text=f"{self._format_calibration_coverage()} | {msg}")

        tk.Button(
            cal_row,
            text="Calibrate Digits",
            command=_do_calibrate,
            bg=OUTER_BORDER_BLUE,
            fg="#ffffff",
            activebackground="#3b5bdb",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=0,
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)
        cov_label.pack(fill=tk.X, pady=(6, 0))

        # Apply & Close
        tk.Button(
            body,
            text="Save & Close",
            command=dlg.destroy,
            bg=GREEN_START,
            fg="#ffffff",
            activebackground=GREEN_START_ACTIVE,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            highlightthickness=0,
            bd=0,
            font=("Segoe UI", 9, "bold"),
            pady=6,
        ).pack(fill=tk.X, side=tk.BOTTOM)

        return dlg

    def _format_calibration_coverage(self) -> str:
        summary = self.calibrator.coverage_summary(min_samples=3)
        covered = len(summary["covered_digits"])
        total = summary["total_templates"]
        return f"Covered: {covered}/10 digits ({total} templates)"

    def _format_forbidden_zone_status(self) -> str:
        prof = self.get_selected_profile()
        saved_count = len(self.boxes.forbidden_zones)
        if prof.hud_layout == "golden_dragon_fkj":
            return (
                f"No-Click Zones: {max(6, saved_count)} active "
                "(Tiger/Dragon Weapons, Whirlpool, HUD)"
            )
        return f"No-Click Zones: {saved_count} custom (+ default HUD guards)"

    def _launch_roi_picker(self, parent: tk.Toplevel, label: str, attr_name: str) -> None:
        def _on_picked(rect: tuple[int, int, int, int]) -> None:
            data = self.boxes.to_dict()
            data[attr_name] = list(rect)
            self.boxes = SavedBoxes.from_dict(data)
            self.box_store.save(self.boxes)
            self._set_status_message(f"Saved {label}: {rect}")

        RoiDragOverlay(parent, label, _on_picked)

    def _launch_forbidden_zone_picker(
        self,
        parent: tk.Toplevel,
        *,
        on_updated: Callable[[], None] | None = None,
    ) -> None:
        def _on_picked(rect: tuple[int, int, int, int]) -> None:
            data = self.boxes.to_dict()
            zones = list(data.get("forbidden_zones") or [])
            zones.append(list(rect))
            data["forbidden_zones"] = zones
            self.boxes = SavedBoxes.from_dict(data)
            self.box_store.save(self.boxes)
            self._set_status_message(f"Added No-Click Zone #{len(zones)}: {rect}")
            if on_updated is not None:
                on_updated()

        RoiDragOverlay(parent, "No-Click Exclusion Zone", _on_picked)

    def clear_forbidden_zones(self) -> None:
        """Clear user-saved custom no-click exclusion zones (built-in layout guards remain active)."""
        data = self.boxes.to_dict()
        data["forbidden_zones"] = []
        self.boxes = SavedBoxes.from_dict(data)
        self.box_store.save(self.boxes)
        self._set_status_message("Cleared custom No-Click Zones (built-in guards remain active).")

    def _launch_point_picker(self, parent: tk.Toplevel, label: str, attr_name: str) -> None:
        def _on_picked(pt: tuple[int, int]) -> None:
            data = self.boxes.to_dict()
            data[attr_name] = list(pt)
            self.boxes = SavedBoxes.from_dict(data)
            self.box_store.save(self.boxes)
            self._set_status_message(f"Saved {label}: {pt}")

        PointClickOverlay(parent, label, _on_picked)

    def calibrate_digits_once(self, truth_digits: str) -> str:
        """Capture current Entries ROI and add confirmed digit templates atomically."""
        win_rect = self.hooked_window.rect if self.hooked_window is not None else (0, 0, 1360, 767)
        prof = self.get_selected_profile()
        if prof.hud_layout == "golden_dragon_fkj":
            default_bal = WindowHooker.golden_dragon_fkj_layout(
                win_rect, self.boxes.seat_index
            )["balance_roi"]
        else:
            _, default_bal, _, _ = WindowHooker.seat_geometry(win_rect, self.boxes.seat_index)
        bal_roi = self.boxes.balance_roi or default_bal
        capturer = FrameCapturer(use_dxgi=self.dxgi_var.get())
        try:
            crop = capturer.grab(region=bal_roi)
        finally:
            capturer.close()

        if crop is None:
            return "Capture failed"
        fallback_mask = (
            isolate_entries_mask if prof.ocr_mask_mode == "gold" else isolate_gold_mask
        )
        try:
            added = self.calibrator.add_confirmed_crop(
                crop,
                truth_digits,
                fallback_mask_fn=fallback_mask,
                allow_decimal_display=prof.decimal_credit_scale,
            )
            msg = f"Saved +{added} templates"
            self._set_status_message(msg)
            return msg
        except ValueError as exc:
            msg = str(exc)
            self._set_status_message(f"Calibration: {msg}")
            return msg

    # ---- Start / Stop Session ----

    def _parse_float(self, raw: str, fallback: float) -> float:
        try:
            val = float(raw.strip().replace(",", ""))
            return val if val > 0.0 else fallback
        except (TypeError, ValueError):
            return fallback

    def on_start_clicked(self) -> None:
        """Start the ContinuousSessionRunner in a worker thread with current UI controls."""
        if self.runner is not None and self.runner.is_running:
            self._set_status_message("Session already running.")
            return

        if self.fsm.is_estop_latched:
            self.fsm.clear_emergency_stop("Operator clicked START (F8)")

        anchor = self._parse_float(self.bankroll_var.get(), 1000.0)
        goal = self._parse_float(self.goal_var.get(), anchor + self.config.target_profit)
        max_dd = min(100.0, max(1.0, self._parse_float(self.max_drawdown_var.get(), 100.0)))
        profile = self.get_selected_profile()
        win_rect = self.hooked_window.rect if self.hooked_window is not None else (0, 0, 1360, 767)
        hooked_hwnd = self.hooked_window.hwnd if self.hooked_window is not None else None

        self.runner = ContinuousSessionRunner(
            anchor_balance=anchor,
            goal_balance=goal,
            config_path=self.config_path,
            universal_tables_path=self.universal_tables_path,
            templates_path=self._resolve_templates_path_for_profile(profile),
            profile=profile,
            boxes=self.boxes,
            window_rect=win_rect,
            hooked_hwnd=hooked_hwnd,
            fsm=self.fsm,
            dry_run=self.dry_run_var.get(),
            auto_tune=self.auto_tune_var.get(),
            max_drawdown_percent=max_dd,
            use_dxgi=self.dxgi_var.get(),
            jackpot_ocr_enabled=self.jackpot_var.get(),
            auto_sync_balance=self.auto_sync_var.get(),
            neural_classifier_enabled=self.neural_var.get(),
            enable_rl_policy=self.rl_var.get(),
            enforce_guardrails=self.enforce_guardrails_var.get(),
            weapon_switching_enabled=self.weapon_switching_var.get(),
            smooth_cursor=self.smooth_cursor_var.get(),
            async_input=self.async_input_var.get(),
            on_status=self._on_runner_status,
        )
        self._was_running = True
        self.runner.start()
        if self.minimize_on_start_var.get():
            self._minimized_for_session = True
            self.minimize_window()

    def on_stop_clicked(self, *, is_estop: bool = True) -> None:
        """Stop or emergency-stop the running session immediately."""
        reason = "ESC" if is_estop else "MANUAL_DISARM"
        if is_estop:
            self.fsm.trigger_emergency_stop("STOP (Esc) triggered")
        else:
            self.fsm.disarm("Clean disarm (F9)")

        if self.runner is not None:
            self.runner.stop(reason=reason, join_timeout=1.5)
        self._was_running = False
        if self._minimized_for_session:
            self._minimized_for_session = False
            self.restore_window()
        self._set_status_message("EMERGENCY STOP LATCHED" if is_estop else "Disarmed cleanly.")

    def _on_runner_status(self, snapshot: LiveStatusSnapshot) -> None:
        self._latest_snapshot = snapshot

    def _set_status_message(
        self,
        message: str,
        *,
        archetype_label: str | None = None,
    ) -> None:
        snap = self._latest_snapshot
        self._latest_snapshot = LiveStatusSnapshot(
            state=self.fsm.state.value,
            mode=snap.mode,
            archetype_label=archetype_label or snap.archetype_label,
            break_remaining_s=snap.break_remaining_s,
            break_reason=snap.break_reason,
            backend=snap.backend,
            rtt_ms=snap.rtt_ms,
            param_generation=self.learned_generation,
            anchor_balance=self._parse_float(self.bankroll_var.get(), snap.anchor_balance),
            current_balance=snap.current_balance,
            goal_balance=self._parse_float(self.goal_var.get(), snap.goal_balance),
            stake=snap.stake,
            cadence_ms=snap.cadence_ms,
            preplay_phase=snap.preplay_phase,
            live_qsum_phase=snap.live_qsum_phase,
            cusum_multiplier=snap.cusum_multiplier,
            jackpot_last=snap.jackpot_last,
            jackpot_peak=snap.jackpot_peak,
            seat_index=self.boxes.seat_index,
            shots_fired=snap.shots_fired,
            capture_recoveries=snap.capture_recoveries,
            stop_reason=snap.stop_reason,
            status_message=message,
            loop_ms=snap.loop_ms,
            ocr_valid_reads=snap.ocr_valid_reads,
            ocr_abstained_reads=snap.ocr_abstained_reads,
            weapon_switching_enabled=self.weapon_switching_var.get(),
            scene_state=snap.scene_state,
            active_feature=snap.active_feature,
        )
        self._refresh_info_panel()

    def _refresh_info_panel(self) -> None:
        s = self._latest_snapshot
        brk = f"{s.break_reason} {s.break_remaining_s:.0f}s" if s.break_remaining_s > 0 else "--"
        jp = (
            f"{s.jackpot_last:.0f} (pk {s.jackpot_peak:.0f})"
            if s.jackpot_last is not None and s.jackpot_peak is not None
            else "--"
        )
        wpn = "ON" if s.weapon_switching_enabled else "OFF"
        lines = [
            f"STATE: {s.state:<10} | MODE: {s.mode:<9} | ARCH: {s.archetype_label:<8} | BREAK: {brk}",
            f"BACKEND: {s.backend:<4} | RTT: {s.rtt_ms:5.1f}ms | LOOP: {s.loop_ms:4.1f}ms | PARAM GEN: Gen {s.param_generation}",
            f"BAL/GOAL: {s.current_balance:7.1f} / {s.goal_balance:7.1f}  | STAKE/CAD: {s.stake:5.2f} / {s.cadence_ms:4.0f}ms",
            f"Q-SUM: {s.preplay_phase} -> {s.live_qsum_phase} (x{s.cusum_multiplier:.2f}) | JACKPOT: {jp} | AOE: {s.active_feature}",
            f"SEAT: #{s.seat_index} ({SEAT_LABELS.get(s.seat_index, '')}) | WEAPONS: {wpn:<3} | SHOTS: {s.shots_fired:<4} | RECOVERIES: {s.capture_recoveries} | SCENE: {s.scene_state}",
            f"MSG: {s.status_message[:64]}",
        ]
        try:
            self.info_text.configure(text="\n".join(lines))
        except tk.TclError:
            pass

    def _schedule_ui_tick(self) -> None:
        if self._closed:
            return
        if self.runner is not None:
            self._latest_snapshot = self.runner.get_snapshot()
            if self._was_running and not self.runner.is_running:
                self._was_running = False
                if self._minimized_for_session:
                    self._minimized_for_session = False
                    self.restore_window()
        self._refresh_info_panel()
        self.root.after(150, self._schedule_ui_tick)

    def close(self) -> None:
        """Stop background workers, release hotkey guard, and destroy the window cleanly."""
        if self._closed:
            return
        self._closed = True
        try:
            self.hotkey_guard.stop(timeout=0.5)
        except Exception:
            pass
        try:
            if self.runner is not None:
                self.runner.stop(reason="GUI_CLOSED", join_timeout=1.5)
        except Exception:
            pass
        try:
            if self._settings_dialog is not None and self._settings_dialog.winfo_exists():
                self._settings_dialog.destroy()
        except tk.TclError:
            pass
        for attr, val in list(vars(self).items()):
            if isinstance(val, tk.Variable):
                try:
                    setattr(self, attr, None)
                except Exception:
                    pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def open_diagnostics_dialog(self) -> None:
        """Open the JoeFi$h 2.0 System Diagnostics panel with live self-test and sanitized export."""
        from harness.diagnostics import (
            export_sanitized_diagnostics,
            format_diagnostics_table,
            run_diagnostics,
        )

        dlg = tk.Toplevel(self.root)
        dlg.title("JoeFi$h 2.0 — System Diagnostics")
        dlg.configure(bg=BG_DARK)
        dlg.geometry("680x460")
        dlg.attributes("-topmost", True)

        text_box = tk.Text(
            dlg,
            bg=BG_TERMINAL,
            fg=FG_PRIMARY,
            font=("Consolas", 9),
            relief=tk.FLAT,
            padx=10,
            pady=10,
            wrap=tk.NONE,
        )
        text_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))

        state_holder: dict[str, object] = {}

        def _render(execute_st: bool = False) -> None:
            rep = run_diagnostics(config_path=self.config_path, execute_selftest=execute_st)
            state_holder["report"] = rep
            text_box.configure(state=tk.NORMAL)
            text_box.delete("1.0", tk.END)
            text_box.insert("1.0", format_diagnostics_table(rep))
            text_box.configure(state=tk.DISABLED)

        def _export() -> None:
            rep = state_holder.get("report")
            if rep is None:
                _render(False)
                rep = state_holder["report"]
            out = export_sanitized_diagnostics(rep)  # type: ignore[arg-type]
            status_lbl.configure(text=f"Exported sanitized report -> {out}")

        btn_row = tk.Frame(dlg, bg=BG_DARK)
        btn_row.pack(fill=tk.X, padx=8, pady=(2, 8))
        tk.Button(
            btn_row,
            text="RUN SELF TEST",
            command=lambda: _render(True),
            bg=GREEN_START,
            fg="#ffffff",
            relief=tk.FLAT,
            padx=10,
            pady=4,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            btn_row,
            text="EXPORT DIAGNOSTICS",
            command=_export,
            bg=BG_BTN,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=10,
            pady=4,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)
        status_lbl = tk.Label(
            btn_row,
            text="Live component verification (no simulated green states)",
            bg=BG_DARK,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
        )
        status_lbl.pack(side=tk.RIGHT)
        _render(False)

    def run(self) -> int:
        """Enter the Tkinter main loop."""
        self.root.mainloop()
        return 0


def main(config_path: str | Path = "config/joefish_v2.json", argv: list[str] | None = None) -> int:
    """Launch JoeFish 2.0 GUI or execute headless diagnostic flags (--version/--selftest/--diagnostics/--smoke)."""
    cli_args = list(sys.argv[1:] if argv is None else argv)
    if any(
        flag in cli_args
        for flag in ("--version", "--selftest", "--diagnostics", "--smoke", "--export-diagnostics")
    ):
        from harness.diagnostics import (
            APP_VERSION,
            export_sanitized_diagnostics,
            format_diagnostics_table,
            get_build_commit,
            run_diagnostics,
            run_selftest,
            run_smoke,
        )

        def _safe_print(msg: str) -> None:
            if sys.stdout is not None:
                print(msg, flush=True)

        export_path: str | None = None
        if "--export-diagnostics" in cli_args:
            idx = cli_args.index("--export-diagnostics")
            if idx + 1 < len(cli_args):
                export_path = cli_args[idx + 1]

        resolved_cfg = resolve_config_path(config_path)
        if "--version" in cli_args:
            _safe_print(f"JoeFi$h {APP_VERSION} ({get_build_commit()})")
            return 0
        if "--smoke" in cli_args:
            ok, rep = run_smoke(config_path=resolved_cfg)
            _safe_print(format_diagnostics_table(rep))
            if export_path:
                export_sanitized_diagnostics(rep, export_path)
            return 0 if ok else 1
        if "--selftest" in cli_args:
            ok, checks = run_selftest(config_path=resolved_cfg)
            for item in checks:
                _safe_print(f"[{item.status}] {item.name}: {item.detail}")
            if export_path:
                rep = run_diagnostics(config_path=resolved_cfg, execute_selftest=False)
                export_sanitized_diagnostics(rep, export_path)
            return 0 if ok else 1

        rep = run_diagnostics(config_path=resolved_cfg, execute_selftest=False)
        if "--diagnostics" in cli_args:
            _safe_print(format_diagnostics_table(rep))
        if export_path:
            out = export_sanitized_diagnostics(rep, export_path)
            _safe_print(f"Exported sanitized diagnostics to {out}")
        return 0 if rep.overall_ok else 1

    enable_windows_dpi_awareness()
    app = JoeFishApp(config_path=config_path)
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
