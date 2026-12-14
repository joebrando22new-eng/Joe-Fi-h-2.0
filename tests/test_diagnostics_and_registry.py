"""Phase 6 & 7 tests for Unified Configuration Registry and System Diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

from config.registry import CONFIG_REGISTRY_VERSION, build_config_registry
from harness.app_gui import main as gui_main
from harness.cli import main as cli_main
from harness.diagnostics import (
    export_sanitized_diagnostics,
    format_diagnostics_table,
    run_diagnostics,
    run_selftest,
    run_smoke,
)


def test_unified_config_registry_exposes_metadata_and_loaded_files() -> None:
    reg = build_config_registry("config/joefish_v2.json")
    assert reg.version == CONFIG_REGISTRY_VERSION
    assert len(reg.loaded_files) >= 5
    assert all(f.exists and len(f.sha256) == 64 for f in reg.loaded_files)

    by_name = {e.name: e for e in reg.entries}
    assert by_name["min_digit_confidence_floor"].current_value == 0.86
    assert by_name["min_digit_confidence_floor"].confidence == "tier1_enforced"
    assert by_name["auto_start"].current_value is False
    assert by_name["allow_silent_table_switch"].current_value is False


def test_diagnostics_reports_missing_onnx_models_honestly_and_sanitizes_export(tmp_path: Path) -> None:
    report = run_diagnostics(config_path="config/joefish_v2.json", execute_selftest=False)
    assert report.overall_ok is True
    by_name = {c.name: c for c in report.checks}

    # No .onnx model files exist in repo -> MUST NOT report green READY
    assert by_name["Neural Digit Model"].status == "NOT LOADED"
    assert "NO_MODEL_FILE" in by_name["Neural Digit Model"].detail
    assert by_name["RL Policy Model"].status in ("DISABLED", "NOT LOADED")

    table_txt = format_diagnostics_table(report)
    assert "SYSTEM DIAGNOSTICS" in table_txt
    assert "Neural Digit Model" in table_txt

    export_path = tmp_path / "diag.json"
    out = export_sanitized_diagnostics(report, export_path)
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["version"] == report.version
    assert str(Path.home()) not in out.read_text(encoding="utf-8")


def test_selftest_smoke_and_cli_gui_diagnostic_flags(tmp_path: Path) -> None:
    ok_st, checks = run_selftest("config/joefish_v2.json")
    assert ok_st is True
    assert all(c.status == "PASSED" for c in checks)

    ok_sm, rep = run_smoke("config/joefish_v2.json")
    assert ok_sm is True and rep.overall_ok is True

    exp1 = tmp_path / "cli_diag.json"
    exp2 = tmp_path / "gui_diag.json"
    assert cli_main(["--version"]) == 0
    assert cli_main(["--selftest"]) == 0
    assert cli_main(["--diagnostics", "--export-diagnostics", str(exp1)]) == 0
    assert cli_main(["--smoke"]) == 0
    assert exp1.is_file()

    assert gui_main(argv=["--version"]) == 0
    assert gui_main(argv=["--selftest"]) == 0
    assert gui_main(argv=["--smoke", "--export-diagnostics", str(exp2)]) == 0
    assert exp2.is_file()
