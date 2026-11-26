"""Verification tests for Golden Dragon (Fortune King Jackpot) OCR, canvas mapping, and anti-misclick zones."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from capture.window_hook import WindowHooker
from config.profiles import GameProfile, PLATFORM_PROFILES


def _get_fkj_profile() -> GameProfile:
    for p in PLATFORM_PROFILES["Golden Dragon"]:
        if p.name == "Fortune King Jackpot":
            return p
    raise AssertionError("Fortune King Jackpot profile missing under Golden Dragon")
from harness.live_loop import ContinuousSessionRunner
from harness.pipeline import AsyncInputExecutor, FireCommand
from harness.types import SessionState, TargetState
from input.trajectory import TurretCursorController
from policy.archetypes import TableArchetype, UniversalTablePolicy
from predict.ballistics import BallisticsSolver
from predict.targeting_math import LosAnalyzer, point_in_forbidden_zones
from safety.session_fsm import JoeFishSessionFsm
from vision.balance_reader import VerifiedBalanceReader
from vision.box_store import PersistedBoxStore, SavedBoxes
from vision.live_vision import LiveGoldChannelOcr
from vision.template_calibrator import (
    DigitTemplateCalibrator,
    detect_decimal_places,
    isolate_entries_mask,
    isolate_gold_mask,
    segment_glyphs,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DRAGON_TEMPLATES = REPO_ROOT / "config" / "golden_dragon_templates.json"

REAL_SCREENSHOTS: tuple[tuple[Path, float], ...] = (
    (Path("/home/antigravity/Screenshot_2026-11-25_204803.png"), 1942.90),
    (Path("/home/antigravity/Screenshot_2026-11-25_204814.png"), 1942.90),
    (Path("/home/antigravity/Screenshot_2026-11-25_204822.png"), 1938.70),
    (Path("/home/antigravity/Screenshot_2026-11-25_204919.png"), 1923.40),
    (Path("/home/antigravity/Screenshot_2026-11-25_204934.png"), 1917.70),
)


def _render_gold_decimal_crop(
    templates: dict[str, list[np.ndarray]],
    text: str = "1,942.90",
    *,
    include_coin_icon: bool = False,
) -> np.ndarray:
    """Render a realistic Golden Dragon gold-gradient HUD pill crop using verified glyphs."""
    glyph_w = 12
    glyph_h = 16
    pad_y = 6
    pad_x = 6
    coin_space = 44 if include_coin_icon else 0

    parts: list[tuple[str, int]] = []
    for ch in text:
        if ch.isdigit():
            parts.append((ch, glyph_w))
        elif ch in (",", "."):
            parts.append((ch, 4))

    total_w = pad_x * 2 + coin_space + sum(w + 2 for _, w in parts) + 6
    total_h = glyph_h + pad_y * 2
    img = np.full((total_h, total_w, 3), (38, 22, 16), dtype=np.uint8)  # dark navy pill bg

    # Gold gradient BGR matching real Golden Dragon balance digits (warm yellow-gold, B << R)
    gold_bgr = np.array([135, 224, 248], dtype=np.uint8)

    cursor_x = pad_x
    if include_coin_icon:
        # Draw a circular 18x18 gold star coin icon separated by a wide gap to the left of digits
        cy, cx = total_h // 2, cursor_x + 9
        yy, xx = np.ogrid[:total_h, :total_w]
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 9**2
        img[disk] = gold_bgr
        cursor_x += coin_space

    for ch, width in parts:
        if ch.isdigit():
            tmpl = templates[ch][0]
            patch = tmpl > 0.35
            region = img[pad_y : pad_y + glyph_h, cursor_x : cursor_x + width]
            region[patch] = gold_bgr
        elif ch == ",":
            # Comma hangs below baseline (h=6, w=3)
            img[pad_y + glyph_h - 4 : pad_y + glyph_h + 2, cursor_x : cursor_x + 3] = gold_bgr
        elif ch == ".":
            # Compact decimal dot on baseline (h=3, w=3)
            img[pad_y + glyph_h - 3 : pad_y + glyph_h, cursor_x : cursor_x + 3] = gold_bgr
        cursor_x += width + 2

    return img


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def test_bundled_golden_dragon_templates_have_full_10_of_10_coverage() -> None:
    """Bundled Golden Dragon template bank covers all 10 digits (0-9) with >=3 verified samples."""
    assert GOLDEN_DRAGON_TEMPLATES.is_file()
    cal = DigitTemplateCalibrator(GOLDEN_DRAGON_TEMPLATES, mask_fn=isolate_gold_mask)
    summary = cal.coverage_summary(min_samples=3)
    assert summary["ready"] is True
    assert len(summary["covered_digits"]) == 10
    assert summary["missing_digits"] == []
    assert summary["total_templates"] >= 50

    prof = _get_fkj_profile()
    assert prof is not None
    assert prof.hud_layout == "golden_dragon_fkj"
    assert prof.ocr_mask_mode == "gold"
    assert prof.decimal_credit_scale is True
    assert UniversalTablePolicy.classify_table(prof.name) == TableArchetype.PROGRESSIVE_JACKPOT_BOSS


def test_synthetic_gold_decimal_balance_and_coin_icon_stripping(tmp_path: Path) -> None:
    """Gold-channel OCR reads 2-decimal balances, strips leading coin icons, and preserves Tier-1 floors."""
    seed_cal = DigitTemplateCalibrator(GOLDEN_DRAGON_TEMPLATES, mask_fn=isolate_gold_mask)
    templates = seed_cal.get_templates()

    crop_tight = _render_gold_decimal_crop(templates, "1,942.90", include_coin_icon=False)
    crop_with_coin = _render_gold_decimal_crop(templates, "1,942.90", include_coin_icon=True)

    # Confirm strict white Entries mask drops warm gold digits (the exact root cause we fixed).
    assert int(isolate_entries_mask(crop_tight).sum()) == 0
    gold_mask_tight = isolate_gold_mask(crop_tight)
    gold_mask_coin = isolate_gold_mask(crop_with_coin)
    assert len(segment_glyphs(gold_mask_tight)) == 6
    assert len(segment_glyphs(gold_mask_coin)) == 6
    assert detect_decimal_places(gold_mask_tight) == 2
    assert detect_decimal_places(gold_mask_coin) == 2

    # Primary gold mask with decimal scaling enabled reads exact 1942.90 under strict Tier-1 floors.
    reader = VerifiedBalanceReader(min_confidence=0.86, min_margin=0.05, abstain_on_decimals=True)
    ocr = LiveGoldChannelOcr(
        templates=seed_cal,
        balance_reader=reader,
        mask_fn=isolate_gold_mask,
        fallback_mask_fn=isolate_entries_mask,
        allow_decimal_credit_scale=True,
    )
    for crop in (crop_tight, crop_with_coin):
        res = ocr.read_crop(crop)
        assert res.is_valid is True
        assert res.value == pytest.approx(1942.90, abs=1e-6)
        assert res.raw_text == "1942.90"
        assert res.confidence >= 0.86
        assert res.runner_up_margin >= 0.05

    # Fallback mask kicks in automatically even if entries mask is primary.
    ocr_fallback = LiveGoldChannelOcr(
        templates=seed_cal,
        balance_reader=reader,
        mask_fn=isolate_entries_mask,
        fallback_mask_fn=isolate_gold_mask,
        allow_decimal_credit_scale=True,
    )
    res_fb = ocr_fallback.read_crop(crop_tight)
    assert res_fb.is_valid is True
    assert res_fb.value == pytest.approx(1942.90, abs=1e-6)

    # Calibration accepts "1,942.90" when allow_decimal_display=True and still rejects when False.
    user_cal = DigitTemplateCalibrator(tmp_path / "gd_user.json", mask_fn=isolate_gold_mask)
    with pytest.raises(ValueError):
        user_cal.add_confirmed_crop(crop_tight, "1,942.90", allow_decimal_display=False)
    added = user_cal.add_confirmed_crop(crop_tight, "1,942.90", allow_decimal_display=True)
    assert added == 6


def test_golden_dragon_fkj_layout_separates_playfield_from_weapons_and_whirlpool() -> None:
    """Playfield ROI has zero overlap with Tiger Power, Dragon Power, Whirlpool, and HUD zones."""
    canvas_rect = (25, 70, 985, 575)
    layout = WindowHooker.golden_dragon_fkj_layout(canvas_rect, seat_index=1)

    pf = layout["playfield_roi"]
    named = layout["named_forbidden_zones"]
    assert set(named.keys()) == {
        "tiger_power_weapon",
        "dragon_power_weapon",
        "whirlpool_ability",
        "settings_gear",
        "bottom_hud_bar",
        "top_jackpot_bar",
    }

    for zone_name, zone_rect in named.items():
        assert not _rects_overlap(pf, zone_rect), f"playfield_roi overlaps {zone_name}"

    # Verify exact pixel locations of the expensive buttons from the 1024x575 screenshots.
    assert point_in_forbidden_zones(935, 240, [named["tiger_power_weapon"]])
    assert point_in_forbidden_zones(935, 345, [named["dragon_power_weapon"]])
    assert point_in_forbidden_zones(930, 455, [named["whirlpool_ability"]])
    assert point_in_forbidden_zones(45, 395, [named["settings_gear"]])
    assert point_in_forbidden_zones(460, 528, [named["bottom_hud_bar"]])  # AUTO MODE
    assert point_in_forbidden_zones(558, 528, [named["bottom_hud_bar"]])  # TARGET LOCK
    assert point_in_forbidden_zones(500, 120, [named["top_jackpot_bar"]])  # MEGA/MAJOR/MINI

    # Verify all 4 seats produce valid geometries inside the canvas.
    for seat in (1, 2, 3, 4):
        s_layout = WindowHooker.golden_dragon_fkj_layout(canvas_rect, seat_index=seat)
        bx1, by1, bx2, by2 = s_layout["balance_roi"]
        assert canvas_rect[0] <= bx1 < bx2 <= canvas_rect[2]
        assert canvas_rect[1] <= by1 < by2 <= canvas_rect[3]


def test_los_cursor_and_async_executor_refuse_weapon_and_whirlpool_clicks() -> None:
    """LOS, cursor controller, and async executor all hard-block weapon and whirlpool clicks."""
    canvas_rect = (25, 70, 985, 575)
    layout = WindowHooker.golden_dragon_fkj_layout(canvas_rect, seat_index=1)
    zones = tuple(tuple(float(v) for v in z) for z in layout["forbidden_zones"])
    pf_bounds = tuple(float(v) for v in layout["playfield_roi"])
    turret = layout["turret_origin"]

    # 1. LOS analyzer: target sitting directly over Dragon Power (2.1) with no clear safe ricochet.
    solver = BallisticsSolver(projectile_speed_px_s=1200.0, max_bounces=0)
    los = LosAnalyzer()
    dragon_btn_target = TargetState(
        target_id=99, x=935.0, y=345.0, vx=0.0, vy=0.0, ev_score=500.0, is_boss=True
    )
    res = los.resolve_aim(
        float(turret[0]),
        float(turret[1]),
        dragon_btn_target,
        [dragon_btn_target],
        solver=solver,
        rtt_ms=50.0,
        bounds=pf_bounds,
        forbidden_zones=zones,
    )
    assert res.aim_blocked_by_forbidden is True

    # With 1-bounce ricochet enabled and a blocker on the right side, LOS must NEVER pick a wall
    # point inside Tiger Power / Dragon Power / Whirlpool.
    solver_bounce = BallisticsSolver(projectile_speed_px_s=1200.0, max_bounces=1)
    safe_target = TargetState(target_id=10, x=800.0, y=345.0, vx=0.0, vy=0.0, ev_score=100.0)
    blocker = TargetState(
        target_id=11, x=560.0, y=435.0, vx=0.0, vy=0.0, ev_score=1.0, hitbox_radius_px=45.0
    )
    res_bounce = los.resolve_aim(
        float(turret[0]),
        float(turret[1]),
        safe_target,
        [safe_target, blocker],
        solver=solver_bounce,
        rtt_ms=50.0,
        bounds=(25.0, 70.0, 985.0, 575.0),
        prefer_ricochet=True,
        forbidden_zones=zones,
    )
    assert not point_in_forbidden_zones(res_bounce.aim_point.x, res_bounce.aim_point.y, zones)

    # 2. TurretCursorController hard refusal + jitter safety near right weapon boundary.
    clicks: list[tuple[float, float]] = []
    ctrl = TurretCursorController(seed=42, steps=3, min_move_duration_s=0.001, max_move_duration_s=0.002)
    for bad_x, bad_y in ((935.0, 240.0), (935.0, 345.0), (930.0, 455.0)):
        ok, _, _ = ctrl.move_and_click(
            bad_x,
            bad_y,
            forbidden_zones=zones,
            move_fn=lambda _x, _y: True,
            click_fn=lambda x, y, _h: (clicks.append((x, y)) or True),
            sleep_fn=lambda _s: None,
        )
        assert ok is False
    assert clicks == []

    # Jitter near the right playfield edge must never drift into Tiger/Dragon/Whirlpool.
    for _ in range(50):
        jx, jy = ctrl.jitter_target_point(
            float(pf_bounds[2]) - 1.0,
            345.0,
            hitbox_radius_px=45.0,
            bounds=pf_bounds,
            forbidden_zones=zones,
        )
        assert not point_in_forbidden_zones(jx, jy, zones)

    # 3. AsyncInputExecutor hard refusal on Whirlpool button.
    fsm = JoeFishSessionFsm()
    fsm.transition(SessionState.Finding, "test")
    fsm.transition(SessionState.ProofShot, "test")
    fsm.transition(SessionState.Verifying, "test")
    fsm.transition(SessionState.Armed, "test")
    fsm.transition(SessionState.Firing, "test")

    exec_clicks: list[tuple[float, float]] = []
    executor = AsyncInputExecutor(
        fsm=fsm,
        click_fn=lambda x, y: (exec_clicks.append((x, y)) or True),
        smooth_cursor=False,
    )
    executor.start()
    try:
        executor.submit(
            FireCommand(
                aim_x=930.0,
                aim_y=455.0,
                target_id=77,
                created_ts=time.monotonic(),
                forbidden_zones=zones,
            )
        )
        deadline = time.monotonic() + 1.0
        while executor.aborted_count == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        executor.stop()

    assert executor.aborted_count >= 1
    assert executor.executed_count == 0
    assert exec_clicks == []


class _StaticFrameCapturer:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.backend = "mss"
        self._frames = frames
        self._idx = 0

    def grab(self, region=None) -> np.ndarray:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame

    def close(self) -> None:
        pass


class _ForbiddenVsSafeDetector:
    """Emits two massive-EV decoy bosses over Dragon Power & Whirlpool plus one safe open-water fish."""

    def detect(self, frame_bgr, playfield_roi=None, timestamp=None) -> list[TargetState]:
        return [
            TargetState(
                target_id=101,
                x=935.0,
                y=345.0,
                vx=0.0,
                vy=0.0,
                ev_score=999.0,
                is_boss=True,
                multiplier=500.0,
                hitbox_radius_px=40.0,
            ),
            TargetState(
                target_id=102,
                x=930.0,
                y=455.0,
                vx=0.0,
                vy=0.0,
                ev_score=888.0,
                is_boss=True,
                multiplier=300.0,
                hitbox_radius_px=40.0,
            ),
            TargetState(
                target_id=200,
                x=460.0,
                y=320.0,
                vx=0.0,
                vy=0.0,
                ev_score=15.0,
                is_boss=False,
                multiplier=10.0,
                hitbox_radius_px=25.0,
            ),
        ]


def test_runner_skips_forbidden_weapon_target_and_shoots_safe_target(tmp_path: Path) -> None:
    """End-to-end runner never clicks Tiger/Dragon/Whirlpool even when high-EV bosses sit on them."""
    prof = _get_fkj_profile()
    assert prof is not None

    # Synthetic frame with dark wrapper chrome around (25, 70, 985, 575) vivid water canvas.
    frame = np.full((575, 1024, 3), (18, 18, 18), dtype=np.uint8)
    frame[70:575, 25:985] = (140, 80, 20)  # vivid blue water canvas

    layout = WindowHooker.golden_dragon_fkj_layout((25, 70, 985, 575), seat_index=1)
    forbidden = tuple(tuple(float(v) for v in z) for z in layout["forbidden_zones"])

    # Even with an intentionally loose boxes.playfield_roi that includes the weapons,
    # the 4-layer forbidden-zone guard must block every forbidden click and shoot the safe fish.
    clicks: list[tuple[float, float]] = []
    runner = ContinuousSessionRunner(
        anchor_balance=1942.90,
        goal_balance=2500.0,
        profile=prof,
        boxes=SavedBoxes(seat_index=1, playfield_roi=(25, 70, 985, 575)),
        window_rect=(0, 0, 1024, 575),
        auto_sync_balance=False,
        jackpot_ocr_enabled=False,
        weapon_switching_enabled=False,
        smooth_cursor=True,
        async_input=True,
        capturer_factory=lambda _dxgi: _StaticFrameCapturer([frame]),
        detector=_ForbiddenVsSafeDetector(),
        click_fn=lambda x, y: (clicks.append((x, y)) or True),
        journal_path=tmp_path / "j.db",
        history_db_path=tmp_path / "h.db",
        debrief_path=tmp_path / "d.md",
        templates_path=tmp_path / "t.json",
        max_seconds=0.8,
    )
    runner.start()
    assert runner.join(timeout=8.0)

    assert len(clicks) >= 1
    for cx, cy in clicks:
        assert not point_in_forbidden_zones(cx, cy, forbidden), (
            f"Click ({cx:.1f}, {cy:.1f}) landed inside a forbidden weapon/whirlpool/HUD zone!"
        )
        # All shots should target the safe fish around (460, 320).
        assert abs(cx - 460.0) < 40.0 and abs(cy - 320.0) < 40.0


@pytest.mark.skipif(
    not all(p.is_file() for p, _ in REAL_SCREENSHOTS),
    reason="Real Golden Dragon screenshots are only present in the local calibration workspace",
)
def test_real_golden_dragon_screenshots_e2e_ocr_canvas_and_no_false_halt(tmp_path: Path) -> None:
    """Verify exact canvas detection, 5/5 real balance reads, coin stripping, and live runner stability."""
    from PIL import Image

    cal = DigitTemplateCalibrator(GOLDEN_DRAGON_TEMPLATES, mask_fn=isolate_gold_mask)
    reader = VerifiedBalanceReader(min_confidence=0.86, min_margin=0.05, abstain_on_decimals=True)
    ocr = LiveGoldChannelOcr(
        templates=cal,
        balance_reader=reader,
        mask_fn=isolate_gold_mask,
        fallback_mask_fn=isolate_entries_mask,
        allow_decimal_credit_scale=True,
    )

    frames_bgr: list[np.ndarray] = []
    for img_path, expected_bal in REAL_SCREENSHOTS:
        rgb = np.asarray(Image.open(img_path).convert("RGB"))
        bgr = rgb[:, :, ::-1].copy()
        frames_bgr.append(bgr)
        h, w = bgr.shape[:2]

        # 1. Auto-detect canvas strips the dark "Fortune King Jackpot | Reload | Exit Full Screen" header.
        canvas = WindowHooker.detect_game_canvas(bgr, (0, 0, w, h))
        assert canvas[0] >= 15 and canvas[1] >= 60 and canvas[2] <= w - 25

        # 2. Auto-mapped Seat #1 balance ROI reads the exact live balance under Tier-1 floors.
        layout = WindowHooker.golden_dragon_fkj_layout(canvas, seat_index=1)
        read = ocr.read_frame(bgr, layout["balance_roi"])
        assert read.is_valid is True, f"{img_path.name} abstained: {read.abstain_reason}"
        assert read.value == pytest.approx(expected_bal, abs=1e-6), (
            f"{img_path.name}: expected {expected_bal}, got {read.value}"
        )
        assert read.confidence >= 0.86
        assert read.runner_up_margin >= 0.05

        # 3. Even a sloppy user-drawn ROI including the gold coin icon on the left still reads cleanly.
        bx1, by1, bx2, by2 = layout["balance_roi"]
        wide_roi = (max(0, bx1 - 48), by1, bx2, by2)
        wide_read = ocr.read_frame(bgr, wide_roi)
        assert wide_read.is_valid is True
        assert wide_read.value == pytest.approx(expected_bal, abs=1e-6)

    # 4. Run full ContinuousSessionRunner across all 5 real screenshots with auto_sync_balance=True
    #    AND a deliberately stale/wrong Golden Toad balance_roi to prove self-healing works!
    prof = _get_fkj_profile()
    assert prof is not None
    clicks: list[tuple[float, float]] = []
    first_h, first_w = frames_bgr[0].shape[:2]
    # Bottom-align manual Snipping Tool crops (575..580px) to a consistent window height
    # without cutting off the bottom HUD balance bar.
    norm_frames = [f[-first_h:, :first_w].copy() for f in frames_bgr]

    runner = ContinuousSessionRunner(
        anchor_balance=1942.90,
        goal_balance=2500.0,
        profile=prof,
        boxes=SavedBoxes(seat_index=1, balance_roi=(41, 460, 126, 488)),  # stale wrong ROI
        window_rect=(0, 0, first_w, first_h),
        auto_sync_balance=True,
        jackpot_ocr_enabled=False,
        weapon_switching_enabled=False,
        capturer_factory=lambda _dxgi: _StaticFrameCapturer(norm_frames),
        detector=_ForbiddenVsSafeDetector(),
        click_fn=lambda x, y: (clicks.append((x, y)) or True),
        journal_path=tmp_path / "real_j.db",
        history_db_path=tmp_path / "real_h.db",
        debrief_path=tmp_path / "real_d.md",
        templates_path=tmp_path / "real_t.json",
        max_seconds=0.8,
    )
    runner.start()
    assert runner.join(timeout=8.0)
    snap = runner.get_snapshot()

    assert snap.stop_reason == "MAX_DURATION_REACHED", f"Unexpected halt: {snap.stop_reason}"
    assert snap.ocr_valid_reads >= 5
    assert snap.current_balance == pytest.approx(1917.70, abs=0.05)

    canvas0 = WindowHooker.detect_game_canvas(norm_frames[0], (0, 0, first_w, first_h))
    forbidden0 = tuple(
        tuple(float(v) for v in z)
        for z in WindowHooker.golden_dragon_fkj_layout(canvas0, seat_index=1)["forbidden_zones"]
    )
    assert len(clicks) >= 1
    for cx, cy in clicks:
        assert not point_in_forbidden_zones(cx, cy, forbidden0)


def test_saved_boxes_forbidden_zones_persistence_and_gui_golden_dragon_seeding(tmp_path: Path) -> None:
    """PersistedBoxStore atomically round-trips forbidden_zones and GUI wires Golden Dragon defaults."""
    store = PersistedBoxStore(tmp_path / "boxes.json")
    zones = ((870, 188, 985, 290), (870, 295, 985, 398), (865, 398, 985, 507))
    boxes = SavedBoxes(
        seat_index=1,
        balance_roi=(85, 546, 169, 571),
        playfield_roi=(78, 181, 865, 482),
        forbidden_zones=zones,
    )
    store.save(boxes)
    loaded = store.load()
    assert loaded.forbidden_zones == zones
    assert loaded.balance_roi == (85, 546, 169, 571)
    assert loaded.playfield_roi == (78, 181, 865, 482)

    # Verify GUI Golden Dragon selection & Settings No-Click Zone controls when a Tk display exists.
    import tkinter as tk
    from harness.app_gui import JoeFishApp

    try:
        tk_root = tk.Tk()
        tk_root.withdraw()
    except tk.TclError:
        pytest.skip("Headless environment without Tk DISPLAY")
        return

    app = JoeFishApp(
        boxes_path=tmp_path / "gui_boxes.json",
        templates_path=tmp_path / "gui_templates.json",
        root=tk_root,
    )
    try:
        assert "Golden Dragon" in PLATFORM_PROFILES
        app.platform_var.set("Golden Dragon")
        app._on_platform_changed(None)  # type: ignore[arg-type]

        prof = app.get_selected_profile()
        assert prof.name == "Fortune King Jackpot"
        cov = app.calibrator.coverage_summary(min_samples=3)
        assert cov["ready"] is True
        assert len(cov["covered_digits"]) == 10

        msg = app.auto_map_hud(frame_bgr=np.full((575, 1024, 3), (140, 80, 20), dtype=np.uint8))
        assert "Golden Dragon" in msg
        assert len(app.boxes.forbidden_zones) == 6

        dlg = app.open_settings_modal()
        assert app.auto_map_btn.winfo_exists()
        assert app.add_forbidden_btn.winfo_exists()
        assert app.clear_forbidden_btn.winfo_exists()
        assert "6 active" in app.forbidden_status_label.cget("text")
        dlg.destroy()
    finally:
        app.close()


def test_golden_dragon_18_species_catalog_and_synthetic_classification(tmp_path: Path) -> None:
    """Golden Dragon entity catalog loads all 18 mapped species, classifies sprites, and rejects toasts."""
    import json
    from vision.entity_detector import (
        _classify_blob_heuristic,
        _is_vfx_explosion_or_bullet,
        load_entity_catalog,
    )

    gd_entities_path = REPO_ROOT / "config" / "golden_dragon_entities.json"
    assert gd_entities_path.is_file()
    raw = json.loads(gd_entities_path.read_text(encoding="utf-8"))
    assert len(raw["screenshot_entity_maps"]) == 5

    catalog = load_entity_catalog(gd_entities_path)
    assert len(catalog) == 18
    assert catalog["lucky_buddha_koi_boss"].is_boss is True
    assert catalog["emerald_dragon_boss"].is_boss is True
    assert catalog["fire_phoenix_boss"].is_boss is True
    assert catalog["golden_jellyfish_feature"].is_feature_weapon is True
    assert catalog["blue_manta_ray"].is_feature_weapon is True

    # Synthetic BGR frame (1024x575) testing distinct species color/size signatures
    frame = np.full((575, 1024, 3), (80, 50, 20), dtype=np.uint8)

    # 1. Blue Tribal Manta Ray (BGR royal blue: B=235, G=120, R=25, ~100x160)
    frame[200:360, 500:600] = (235, 120, 25)
    manta = TargetState(1, 550.0, 280.0, 0.0, 0.0, 10.0, width=100.0, height=160.0)
    assert _classify_blob_heuristic(frame, manta, catalog).species_id == "blue_manta_ray"

    # 2. Giant Pink Pufferfish (BGR pink: B=190, G=120, R=245, ~120x150)
    frame[200:350, 100:220] = (190, 120, 245)
    puffer = TargetState(2, 160.0, 275.0, 0.0, 0.0, 10.0, width=120.0, height=150.0)
    assert _classify_blob_heuristic(frame, puffer, catalog).species_id == "giant_pufferfish"

    # 3. Purple Swordfish (BGR violet: B=180, G=50, R=150, elongated 120x35)
    frame[400:435, 600:720] = (180, 50, 150)
    sword = TargetState(3, 660.0, 417.5, 0.0, 0.0, 5.0, width=120.0, height=35.0)
    assert _is_vfx_explosion_or_bullet(frame, sword) is False
    assert _classify_blob_heuristic(frame, sword, catalog).species_id == "purple_swordfish"

    # 4. Dark semi-transparent broadcast toast banner ("...obtained 177 Bonus!", 390x40) rejected as VFX!
    frame[170:210, 170:560] = (35, 35, 35)
    toast = TargetState(4, 365.0, 190.0, 0.0, 0.0, 1.0, width=390.0, height=40.0)
    assert _is_vfx_explosion_or_bullet(frame, toast) is True

    # 5. ContinuousSessionRunner auto-selects golden_dragon_entities.json for Golden Dragon profiles.
    prof = _get_fkj_profile()
    runner = ContinuousSessionRunner(
        anchor_balance=1942.90,
        profile=prof,
        journal_path=tmp_path / "j.db",
        history_db_path=tmp_path / "h.db",
        debrief_path=tmp_path / "d.md",
    )
    assert runner.entity_catalog_path.name == "golden_dragon_entities.json"


@pytest.mark.skipif(
    not all(p.is_file() for p, _ in REAL_SCREENSHOTS),
    reason="Real Golden Dragon screenshots are only present in the local calibration workspace",
)
def test_real_golden_dragon_entity_classification_across_5_screenshots() -> None:
    """Verify >=85% exact 18-way species classification & >=90% tier match across all 88 mapped entities."""
    import json
    from PIL import Image
    from vision.entity_detector import (
        _classify_blob_heuristic,
        _is_vfx_explosion_or_bullet,
        load_entity_catalog,
    )

    gd_entities_path = REPO_ROOT / "config" / "golden_dragon_entities.json"
    raw = json.loads(gd_entities_path.read_text(encoding="utf-8"))
    catalog = load_entity_catalog(gd_entities_path)

    exact = 0
    tier_match = 0
    total = 0
    for fname, info in raw["screenshot_entity_maps"].items():
        bgr = np.asarray(Image.open(Path("/home/antigravity") / fname).convert("RGB"))[:, :, ::-1].copy()
        for ent in info["entities"]:
            x1, y1, x2, y2 = ent["bbox_px"]
            bw, bh = float(x2 - x1), float(y2 - y1)
            det = TargetState(
                target_id=1,
                x=x1 + bw * 0.5,
                y=y1 + bh * 0.5,
                vx=0.0,
                vy=0.0,
                ev_score=5.0,
                width=bw,
                height=bh,
            )
            if ent["species_id"] == "broadcast_toast_vfx":
                assert _is_vfx_explosion_or_bullet(bgr, det) is True
                continue
            if not ent["targetable"]:
                continue
            pred = _classify_blob_heuristic(bgr, det, catalog)
            total += 1
            if pred.species_id == ent["species_id"]:
                exact += 1
                tier_match += 1
            elif raw["entities"][pred.species_id]["tier"] == raw["entities"][ent["species_id"]]["tier"]:
                tier_match += 1

    assert total == 88
    assert (exact / total) >= 0.85, f"Exact accuracy too low: {exact}/{total}"
    assert (tier_match / total) >= 0.90, f"Tier accuracy too low: {tier_match}/{total}"

