"""CLI entry point for JoeFish 2.0 (`joefish launch --balance <amount>` and `joefish app`)."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Sequence

from config.profiles import PLATFORM_PROFILES, find_profile_by_fingerprint, get_default_profile
from harness.app_gui import JoeFishApp, enable_windows_dpi_awareness, resolve_config_path
from harness.diagnostics import (
    APP_VERSION,
    export_sanitized_diagnostics,
    format_diagnostics_table,
    get_build_commit,
    run_diagnostics,
    run_selftest,
    run_smoke,
)
from harness.hotkey_guard import HotkeyEmergencyGuard
from harness.live_loop import ContinuousSessionRunner
from safety.session_fsm import JoeFishSessionFsm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="joefish",
        description="JoeFish 2.0 pure-Python Windows fish-table runtime CLI",
    )
    parser.add_argument("--version", action="store_true", help="Print JoeFi$h 2.0 version and commit")
    parser.add_argument("--selftest", action="store_true", help="Run safe offline self-test and exit")
    parser.add_argument("--diagnostics", action="store_true", help="Print System Diagnostics report")
    parser.add_argument("--smoke", action="store_true", help="Run packaged-app offline smoke check")
    parser.add_argument(
        "--export-diagnostics",
        type=str,
        default=None,
        help="Write sanitized JSON diagnostics report to the specified path",
    )
    parser.add_argument(
        "--diag-config",
        type=str,
        default="config/joefish_v2.json",
        help="Configuration JSON used by --selftest / --diagnostics / --smoke",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    launch_p = sub.add_parser("launch", help="Launch a verified headless continuous session")
    launch_p.add_argument(
        "--balance",
        type=float,
        required=True,
        help="Starting anchor balance for the session",
    )
    launch_p.add_argument(
        "--goal",
        type=float,
        default=None,
        help="Optional target goal balance (defaults to balance + config.target_profit)",
    )
    launch_p.add_argument(
        "--config",
        type=str,
        default="config/joefish_v2.json",
        help="Path to verified JSON config",
    )
    launch_p.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional table_fingerprint matching a profile in config/profiles.py",
    )
    launch_p.add_argument(
        "--platform",
        type=str,
        default=None,
        choices=list(PLATFORM_PROFILES.keys()),
        help="Optional platform name (uses its first profile if --profile is omitted)",
    )
    launch_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full pipeline without emitting Win32 clicks",
    )
    launch_p.add_argument(
        "--auto-tune",
        action="store_true",
        help="Run bounded soft-parameter recursive improvement after session ends",
    )
    launch_p.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Optional maximum session duration in seconds",
    )

    app_p = sub.add_parser("app", help="Launch the JoeFish 2.0 floating GUI control bar")
    app_p.add_argument(
        "--config",
        type=str,
        default="config/joefish_v2.json",
        help="Path to verified JSON config",
    )
    return parser


def _cmd_launch(args: argparse.Namespace) -> int:
    if args.balance <= 0.0:
        print("Error: --balance must be > 0", file=sys.stderr)
        return 2

    profile = None
    if args.profile:
        profile = find_profile_by_fingerprint(args.profile)
    elif args.platform:
        profile = PLATFORM_PROFILES[args.platform][0]
    if profile is None:
        profile = get_default_profile()

    fsm = JoeFishSessionFsm()
    runner = ContinuousSessionRunner(
        anchor_balance=args.balance,
        goal_balance=args.goal,
        config_path=resolve_config_path(args.config),
        profile=profile,
        fsm=fsm,
        dry_run=bool(args.dry_run),
        auto_tune=bool(args.auto_tune),
        max_seconds=args.max_seconds,
    )
    guard = HotkeyEmergencyGuard(
        fsm,
        on_disarm=lambda: runner.stop(reason="F9_DISARM", join_timeout=1.0),
        on_estop=lambda: runner.stop(reason="ESC", join_timeout=1.0),
    )

    guard.start()
    runner.start()
    print(
        f"[JoeFish 2.0] Launched {profile.platform} / {profile.name} "
        f"(balance={args.balance:.2f}, goal={runner.goal_balance:.2f}, dry_run={args.dry_run})"
    )
    try:
        while runner.is_running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        runner.stop(reason="KEYBOARD_INTERRUPT")
    finally:
        guard.stop()

    snap = runner.get_snapshot()
    print(
        f"[JoeFish 2.0] Finished: stop_reason={snap.stop_reason} "
        f"shots={snap.shots_fired} final_balance={snap.current_balance:.2f}"
    )
    return 0


def _cmd_app(args: argparse.Namespace) -> int:
    enable_windows_dpi_awareness()
    app = JoeFishApp(config_path=resolve_config_path(args.config))
    return app.run()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for `joefish`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(f"JoeFi$h {APP_VERSION} ({get_build_commit()})")
        return 0
    if args.smoke:
        ok, report = run_smoke(config_path=resolve_config_path(args.diag_config))
        print(format_diagnostics_table(report))
        if args.export_diagnostics:
            export_sanitized_diagnostics(report, args.export_diagnostics)
        return 0 if ok else 1
    if args.selftest:
        ok, checks = run_selftest(config_path=resolve_config_path(args.diag_config))
        for item in checks:
            print(f"[{item.status}] {item.name}: {item.detail}")
        if args.export_diagnostics:
            rep = run_diagnostics(config_path=resolve_config_path(args.diag_config), execute_selftest=False)
            export_sanitized_diagnostics(rep, args.export_diagnostics)
        return 0 if ok else 1
    if args.diagnostics or args.export_diagnostics:
        report = run_diagnostics(config_path=resolve_config_path(args.diag_config), execute_selftest=False)
        if args.diagnostics:
            print(format_diagnostics_table(report))
        if args.export_diagnostics:
            out_path = export_sanitized_diagnostics(report, args.export_diagnostics)
            print(f"Exported sanitized diagnostics to {out_path}")
        return 0 if report.overall_ok else 1
    if args.command == "launch":
        return _cmd_launch(args)
    if args.command == "app":
        return _cmd_app(args)
    parser.error("Provide a subcommand ('launch' or 'app') or a diagnostic flag (--version, --selftest, --diagnostics, --smoke)")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
