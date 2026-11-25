"""AST import linter enforcing strict 9-package architectural boundaries."""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent

NON_HARNESS_PACKAGES: tuple[str, ...] = (
    "capture",
    "vision",
    "predict",
    "input",
    "policy",
    "budget",
    "safety",
    "telemetry",
)

ALL_CORE_PACKAGES: frozenset[str] = frozenset(NON_HARNESS_PACKAGES) | {"harness"}


def _collect_imported_modules(py_file: Path) -> list[tuple[int, str]]:
    """Parse a Python file via AST and return (lineno, full_module_name) for every import."""
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    imports: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                # Relative import: only permissible within the same package.
                continue
            if node.module:
                imports.append((node.lineno, node.module))
                # Also check `from harness import types` vs `from harness import wire`.
                if node.module == "harness":
                    for alias in node.names:
                        imports.append((node.lineno, f"harness.{alias.name}"))

    return imports


def test_non_harness_packages_never_import_siblings() -> None:
    """None of the 8 non-harness core packages may import each other; only harness.types is shared."""
    violations: list[str] = []

    for pkg in NON_HARNESS_PACKAGES:
        pkg_dir = REPO_ROOT / pkg
        assert pkg_dir.is_dir(), f"Missing core package directory: {pkg_dir}"

        for py_file in sorted(pkg_dir.rglob("*.py")):
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            for lineno, mod_name in _collect_imported_modules(py_file):
                top_pkg = mod_name.split(".")[0]
                if top_pkg not in ALL_CORE_PACKAGES or top_pkg == pkg:
                    continue
                if mod_name == "harness.types" or mod_name == "harness":
                    # `from harness import types` is checked via the expanded `harness.<name>` entry.
                    continue
                violations.append(
                    f"{rel}:{lineno}: package '{pkg}' illegally imports '{mod_name}' "
                    f"(only 'harness.types' may be shared across core packages)"
                )

    assert not violations, "Package boundary violations detected:\n" + "\n".join(violations)


def test_harness_types_has_zero_project_imports() -> None:
    """harness/types.py is the shared leaf module and must stay pure standard library."""
    types_file = REPO_ROOT / "harness" / "types.py"
    assert types_file.is_file()

    forbidden = ALL_CORE_PACKAGES | {"config", "tools"}
    violations: list[str] = []
    for lineno, mod_name in _collect_imported_modules(types_file):
        top_pkg = mod_name.split(".")[0]
        if top_pkg in forbidden:
            violations.append(f"harness/types.py:{lineno}: forbidden import '{mod_name}'")

    assert not violations, "\n".join(violations)


def test_pyinstaller_spec_rules() -> None:
    """Verify tools/joefish.spec obeys PyInstaller 6.22+ one-file EXE() rules."""
    spec_file = REPO_ROOT / "tools" / "joefish.spec"
    assert spec_file.is_file()
    source = spec_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(spec_file))

    exe_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "EXE"
    ]
    collect_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "COLLECT"
    ]
    assert len(exe_calls) == 1, "Expected exactly one EXE() call in joefish.spec"
    assert len(collect_calls) == 0, "COLLECT() must not be called in one-file joefish.spec"

    exe_kw_names = {kw.arg for kw in exe_calls[0].keywords}
    assert "onefile" not in exe_kw_names, "NEVER pass onefile=True to EXE()"
    assert "a.binaries" in source and "a.datas" in source

