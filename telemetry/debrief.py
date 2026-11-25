"""Concise 1-page post-session Markdown debrief writer."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time


def _format_money(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "N/A"
    if signed:
        return f"{value:+.2f}"
    return f"{value:.2f}"


def write_session_debrief(
    output_path: str | Path = "telemetry/live_session/session_debrief.md",
    *,
    tree_sha256: str = "",
    platform: str = "",
    profile: str = "",
    learned_generation: int = 0,
    stop_reason: str = "",
    anchor_balance: float = 0.0,
    final_balance: float = 0.0,
    goal_balance: float | None = None,
    target_profit: float | None = None,
    shots_fired: int = 0,
    qsum_phase: str = "NEUTRAL",
    jackpot_ocr_peak: float | None = None,
    capture_recoveries: int = 0,
    timestamp_utc: str | None = None,
    notes: str | None = None,
) -> Path:
    """Write a concise 1-page Markdown debrief report atomically to disk."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    ts = (
        timestamp_utc
        if timestamp_utc is not None
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    net_balance = float(final_balance) - float(anchor_balance)
    resolved_goal = (
        float(goal_balance)
        if goal_balance is not None
        else (float(anchor_balance) + float(target_profit) if target_profit is not None else None)
    )
    platform_profile = " / ".join(part for part in (platform.strip(), profile.strip()) if part) or "N/A"
    sha_display = tree_sha256.strip() or "N/A"
    stop_display = stop_reason.strip() or "N/A"
    jp_display = _format_money(jackpot_ocr_peak) if jackpot_ocr_peak is not None else "N/A"

    lines = [
        "# JoeFish 2.0 — Session Debrief",
        "",
        "## Provenance & Session Identity",
        f"- **Timestamp (UTC):** `{ts}`",
        f"- **Tree SHA-256:** `{sha_display}`",
        f"- **Platform / Profile:** {platform_profile}",
        f"- **Learned Param Generation:** `Gen {int(learned_generation)}`",
        f"- **Stop Reason:** `{stop_display}`",
        "",
        "## Bankroll & Goal Summary",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Anchor Balance | {_format_money(float(anchor_balance))} |",
        f"| Final Balance | {_format_money(float(final_balance))} |",
        f"| Net Balance | {_format_money(net_balance, signed=True)} |",
        f"| Goal Balance | {_format_money(resolved_goal)} |",
        "",
        "## Execution & Telemetry",
        f"- **Shots Fired:** `{int(shots_fired)}`",
        f"- **Q-Sum Phase:** `{str(qsum_phase).upper()}`",
        f"- **Jackpot OCR Peak:** `{jp_display}`",
        f"- **Capture Recoveries:** `{int(capture_recoveries)}`",
    ]
    if notes:
        lines.extend(["", "## Notes", notes.strip()])
    lines.append("")
    content = "\n".join(lines)

    tmp_path = target.with_name(
        f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        last_err: PermissionError | None = None
        for attempt in range(3):
            try:
                os.replace(tmp_path, target)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.015 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return target
