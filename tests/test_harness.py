"""Integration tests for harness/ (wire, hotkey_guard, live_loop, app_gui, cli)."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from capture.dxgi import FrameCapturer
from capture.window_hook import HookedWindow
from harness import cli
from harness.app_gui import JoeFishApp
from harness.hotkey_guard import HotkeyEmergencyGuard, VK_ESCAPE, VK_F8, VK_F9
from harness.live_loop import ContinuousSessionRunner
from harness.types import SessionState
from harness.wire import JoeFishRuntime
from safety.session_fsm import JoeFishSessionFsm
from telemetry.journal import TelemetryJournal
from vision.box_store import SavedBoxes


REPO_ROOT = Path(__file__).resolve().parent.parent


class _FailingDxgiCamera:
    """Fake DXGI camera that fails repeatedly to trigger failover to mss."""

    def __init__(self, fail_times: int = 3) -> None:
        self._remaining = fail_times
        self.released = False

    def grab(self, region: tuple[int, int, int, int] | None = None) -> None:
        if self._remaining > 0:
            self._remaining -= 1
            raise RuntimeError("DXGI lost")
        return None

    def release(self) -> None:
        self.released = True


class _SyntheticMss:
    """Fake mss producing animated moving-target BGR frames."""

    def __init__(self) -> None:
        self.monitors = [
            {"left": 0, "top": 0, "width": 640, "height": 360},
            {"left": 0, "top": 0, "width": 640, "height": 360},
        ]
        self._step = 0
        self.closed = False

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        w = int(monitor["width"])
        h = int(monitor["height"])
        frame = np.full((h, w, 4), (30, 20, 10, 255), dtype=np.uint8)
        x = 60 + (self._step * 24) % max(40, w - 120)
        y = h // 2 - 16
        frame[y : y + 32, x : x + 32, :3] = (230, 235, 250)
        self._step += 1
        return frame

    def close(self) -> None:
        self.closed = True


def test_runtime_wiring_and_dpi_mismatch_guard(tmp_path: Path) -> None:
    journal_path = tmp_path / "ok_session.db"
    rt = JoeFishRuntime(
        REPO_ROOT,
        REPO_ROOT / "config" / "joefish_v2.json",
        anchor_balance=1000.0,
        journal_path=journal_path,
        learned_params_path=tmp_path / "learned_params.json",
        system_dpi_fn=lambda: 1.0,
    )
    assert len(rt.tree_sha256) == 64
    assert rt.fsm.state == SessionState.Armed
    assert rt.budget.anchor_balance == 1000.0
    rt.close()

    # > 0.01 DPI divergence must log DPI_SCALE_MISMATCH and raise RuntimeError
    bad_journal = tmp_path / "dpi_bad.db"
    with pytest.raises(RuntimeError, match="DPI_SCALE_MISMATCH"):
        JoeFishRuntime(
            REPO_ROOT,
            REPO_ROOT / "config" / "joefish_v2.json",
            anchor_balance=1000.0,
            journal_path=bad_journal,
            learned_params_path=tmp_path / "learned_params.json",
            system_dpi_fn=lambda: 1.25,
        )

    reopened = TelemetryJournal(bad_journal)
    events = reopened.fetch_events(event_type="DPI_SCALE_MISMATCH")
    reopened.close()
    assert len(events) == 1
    assert events[0]["payload"]["system_dpi_scale"] == 1.25


def test_hotkey_emergency_guard_esc_f9_f8() -> None:
    fsm = JoeFishSessionFsm()
    for st in (
        SessionState.Finding,
        SessionState.ProofShot,
        SessionState.Verifying,
        SessionState.Armed,
    ):
        assert fsm.transition(st, "setup")

    pressed: set[int] = set()
    events: list[str] = []
    guard = HotkeyEmergencyGuard(
        fsm,
        on_start=lambda: events.append("F8"),
        on_disarm=lambda: events.append("F9"),
        on_estop=lambda: events.append("ESC"),
        key_state_fn=lambda vk: 0x8000 if vk in pressed else 0,
    )

    # F8 triggers start once on rising edge
    pressed.add(VK_F8)
    guard.poll_once()
    guard.poll_once()  # held -> no duplicate
    assert events == ["F8"]
    pressed.clear()
    guard.poll_once()

    # F9 triggers clean disarm without latching E-stop
    pressed.add(VK_F9)
    guard.poll_once()
    assert events == ["F8", "F9"]
    assert fsm.state == SessionState.Disarmed
    assert fsm.is_estop_latched is False
    pressed.clear()
    guard.poll_once()

    # Esc latches atomic E-stop event
    pressed.add(VK_ESCAPE)
    guard.poll_once()
    assert events == ["F8", "F9", "ESC"]
    assert fsm.is_estop_latched is True
    assert fsm.state == SessionState.Disarmed


def test_continuous_session_runner_failover_shots_and_debrief(tmp_path: Path) -> None:
    fake_mss = _SyntheticMss()

    def _capturer_factory(use_dxgi: bool) -> FrameCapturer:
        if use_dxgi:
            return FrameCapturer(
                use_dxgi=True,
                _dxcam_camera=_FailingDxgiCamera(),
                _mss_factory=lambda: fake_mss,
            )
        return FrameCapturer(use_dxgi=False, _mss_factory=lambda: fake_mss)

    debrief_path = tmp_path / "session_debrief.md"
    journal_path = tmp_path / "session.db"
    history_path = tmp_path / "history.db"
    learned_path = tmp_path / "learned_params.json"
    ledger_path = tmp_path / "ledger.jsonl"

    runner = ContinuousSessionRunner(
        anchor_balance=1000.0,
        goal_balance=2000.0,
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        window_rect=(0, 0, 640, 360),
        boxes=SavedBoxes(seat_index=1, playfield_roi=(0, 0, 640, 360)),
        dry_run=True,
        auto_tune=True,
        use_dxgi=True,
        auto_sync_balance=False,
        jackpot_ocr_enabled=False,
        root=REPO_ROOT,
        learned_params_path=learned_path,
        templates_path=tmp_path / "templates.json",
        boxes_path=tmp_path / "boxes.json",
        journal_path=journal_path,
        history_db_path=history_path,
        debrief_path=debrief_path,
        ledger_path=ledger_path,
        capturer_factory=_capturer_factory,
        max_seconds=0.45,
    )
    runner.start()
    deadline = time.monotonic() + 5.0
    while runner.is_running and time.monotonic() < deadline:
        time.sleep(0.05)

    assert not runner.is_running
    snap = runner.get_snapshot()
    assert snap.stop_reason == "MAX_DURATION_REACHED"
    assert snap.capture_recoveries >= 1
    assert snap.shots_fired >= 1
    assert debrief_path.is_file()
    debrief_text = debrief_path.read_text(encoding="utf-8")
    assert "MAX_DURATION_REACHED" in debrief_text
    assert "JoeFish 2.0" in debrief_text


def test_app_gui_layout_drag_hook_seat_settings_and_close(tmp_path: Path) -> None:
    app = JoeFishApp(
        config_path=REPO_ROOT / "config" / "joefish_v2.json",
        boxes_path=tmp_path / "boxes.json",
        templates_path=tmp_path / "templates.json",
    )
    try:
        app.root.update_idletasks()
        app.root.update()

        # Verify borderless blue-framed top-level layout elements
        assert bool(app.root.overrideredirect()) is True
        assert app.outer_frame.cget("bg") == "#2b4cc4"
        assert app.brand_label.cget("text") == "JOE FISH"
        assert app.min_btn.cget("text") == "—"
        assert app.max_btn.cget("text") == "□"
        assert app.close_btn.cget("text") == "✕"
        assert "START (F8)" in app.start_btn.cget("text")
        assert "STOP (Esc)" in app.stop_btn.cget("text")

        # Test dragging the top bar moves window geometry
        start_x = app.root.winfo_x()
        start_y = app.root.winfo_y()

        class _Evt:
            def __init__(self, xr: int, yr: int) -> None:
                self.x_root = xr
                self.y_root = yr

        app._start_drag(_Evt(start_x + 20, start_y + 10))  # type: ignore[arg-type]
        app._on_drag(_Evt(start_x + 95, start_y + 55))  # type: ignore[arg-type]
        app.root.update_idletasks()
        app.root.update()
        assert app.root.winfo_x() == start_x + 75
        assert app.root.winfo_y() == start_y + 45

        # Raw Entries UI defaults
        assert app.bankroll_var.get() == "1000"
        assert app.goal_var.get() == "2000"

        # Test HOOK / CYCLE with synthetic 1360x767 window list
        app.window_hooker._enumerator = lambda: [
            HookedWindow(101, "VBlink - Dragon Fury", (0, 0, 1360, 767)),
            HookedWindow(102, "Golden Dragon Client", (50, 50, 1050, 650)),
        ]
        hooked1 = app._cycle_hook()
        assert hooked1 is not None and hooked1.hwnd == 101
        assert app.boxes.playfield_roi == (41, 88, 1319, 598)
        hooked2 = app._cycle_hook()
        assert hooked2 is not None and hooked2.hwnd == 102

        # Test SEAT #1 -> #2 -> #3 -> #4 -> #1 cycling stores HUD-free safe_playfield_roi
        assert app.boxes.seat_index == 1
        assert app._cycle_seat() == 2
        assert app.boxes.playfield_roi is not None
        assert app.boxes.balance_roi is not None
        assert app.boxes.balance_roi[1] > app.boxes.playfield_roi[3]
        assert app._cycle_seat() == 3
        assert app._cycle_seat() == 4
        assert app._cycle_seat() == 1

        # Test SETTINGS modal opens and closes cleanly
        dlg = app.open_settings_modal()
        app.root.update_idletasks()
        app.root.update()
        assert dlg.winfo_exists() == 1
        dlg.destroy()
        app.root.update_idletasks()

        # Verify info panel contains required telemetry headings
        info_txt = app.info_text.cget("text")
        for token in (
            "STATE:",
            "MODE:",
            "BREAK:",
            "BACKEND:",
            "RTT:",
            "PARAM GEN:",
            "BAL/GOAL:",
            "STAKE/CAD:",
            "Q-SUM:",
            "JACKPOT:",
            "SEAT:",
            "SHOTS:",
            "RECOVERIES:",
            "MSG:",
        ):
            assert token in info_txt, f"Missing {token!r} in info panel"
    finally:
        app.close()


def test_cli_launch_dry_run_exits_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    rc = cli.main(
        [
            "launch",
            "--balance",
            "1000",
            "--goal",
            "2000",
            "--config",
            str(REPO_ROOT / "config" / "joefish_v2.json"),
            "--dry-run",
            "--max-seconds",
            "0.2",
        ]
    )
    assert rc == 0
    assert (tmp_path / "telemetry" / "live_session" / "session_debrief.md").is_file()
