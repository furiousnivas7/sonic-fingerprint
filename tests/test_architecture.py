"""Architecture rules (docs/08 section 9.1: T-ARCH-01..04; docs/02 section 2.1)."""

from __future__ import annotations

import ast
import pkgutil
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest

import sonic_fingerprint

PACKAGE_ROOT = Path(sonic_fingerprint.__file__).parent
PACKAGE_NAME = "sonic_fingerprint"

# docs/02 section 2 "Must not import" column, keyed by module prefix. A module is checked
# against the longest matching prefix. Values are first components below ``sonic_fingerprint``.
_PROCESSING = {"audio", "signal_processing", "fingerprint", "database", "matching"}
FORBIDDEN_IMPORTS: dict[str, set[str]] = {
    "errors": {"config", "models", "engine", *_PROCESSING, "evaluation", "visualization", "main"},
    "config": {"models", "engine", *_PROCESSING, "evaluation", "visualization", "main"},
    "models": {"engine", *_PROCESSING, "evaluation", "visualization", "main"},
    "audio": {"signal_processing", "fingerprint", "database", "matching", "engine", "main"},
    "signal_processing": {"audio", "database", "matching", "engine", "main"},
    "fingerprint.hashing": {"database", "matching", "audio", "engine", "main"},
    "fingerprint.generator": {"database", "matching", "engine", "main"},
    "database": {"audio", "signal_processing", "fingerprint", "matching", "engine", "main"},
    "matching": {"database", "audio", "signal_processing", "engine", "main"},
    "engine": {"evaluation", "visualization", "main"},
    "visualization": {"database", "matching", "engine", "main"},
    "main": {"audio", "signal_processing", "fingerprint", "database", "matching", "evaluation"},
}


def _source_files() -> Iterator[Path]:
    yield from sorted(PACKAGE_ROOT.rglob("*.py"))


def _module_name(path: Path) -> str:
    """Return the dotted module name below the package, e.g. ``fingerprint.hashing``."""
    parts = list(path.relative_to(PACKAGE_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imported_internal(tree: ast.AST) -> set[str]:
    """Return the dotted names (below the package) of every internal import in ``tree``."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(f"{PACKAGE_NAME}."):
                    found.add(alias.name.removeprefix(f"{PACKAGE_NAME}."))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == PACKAGE_NAME:
                # ``from sonic_fingerprint import config`` imports the submodule ``config``.
                found.update(alias.name for alias in node.names)
            elif node.module.startswith(f"{PACKAGE_NAME}."):
                found.add(node.module.removeprefix(f"{PACKAGE_NAME}."))
    return found


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def test_t_arch_01_every_module_imports_without_streamlit() -> None:
    """T-ARCH-01: every package module imports with ``streamlit`` made unimportable."""
    code = f"""
        import importlib, pkgutil, sys
        sys.modules["streamlit"] = None  # any `import streamlit` now raises ImportError
        import {PACKAGE_NAME} as pkg
        names = [m.name for m in pkgutil.walk_packages(pkg.__path__, prefix="{PACKAGE_NAME}.")]
        for name in names:
            importlib.import_module(name)
        print(len(names))
    """
    result = _run_python(code)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) >= len(list(_source_files())) - 1


def test_t_arch_01_streamlit_is_not_imported_anywhere_in_src() -> None:
    """T-ARCH-01 (static): no source file mentions an import of ``streamlit``."""
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not any(n.split(".")[0] == "streamlit" for n in names), path.name


def test_t_arch_02_importing_the_package_does_not_import_matplotlib() -> None:
    """T-ARCH-02: ``import sonic_fingerprint`` does not import ``matplotlib``."""
    code = f"""
        import sys
        import {PACKAGE_NAME}
        loaded = sorted(m for m in sys.modules if m.split(".")[0] == "matplotlib")
        assert not loaded, loaded
    """
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


def test_fingerprint_generator_is_exported_lazily() -> None:
    """docs/07 section 9.1: the package root exports ``FingerprintGenerator`` without importing
    SciPy at import time; the name resolves on first access and is listed by ``dir``."""
    code = f"""
        import sys
        import {PACKAGE_NAME} as pkg
        assert "scipy" not in sys.modules, "scipy imported by the package root"
        assert "FingerprintGenerator" in pkg.__all__ and "FingerprintGenerator" in dir(pkg)
        from {PACKAGE_NAME}.fingerprint.generator import FingerprintGenerator
        assert pkg.FingerprintGenerator is FingerprintGenerator
        try:
            pkg.NoSuchName
        except AttributeError as exc:
            assert "NoSuchName" in str(exc)
        else:
            raise AssertionError("unknown attribute did not raise")
    """
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


def test_recognizer_is_exported_lazily() -> None:
    """docs/07 section 9.1: ``Recognizer`` (Phase 08) is exported like ``FingerprintGenerator``:
    no SciPy and no SQLite repository at import; the engine module loads on first access."""
    code = f"""
        import sys
        import {PACKAGE_NAME} as pkg
        assert "scipy" not in sys.modules, "scipy imported by the package root"
        assert "{PACKAGE_NAME}.engine" not in sys.modules, "engine imported by the package root"
        assert "Recognizer" in pkg.__all__ and "Recognizer" in dir(pkg)
        from {PACKAGE_NAME} import Recognizer
        from {PACKAGE_NAME}.engine import Recognizer as Direct
        assert Recognizer is Direct
    """
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


def test_t_arch_02_matplotlib_is_never_imported_at_module_level() -> None:
    """T-ARCH-02 (static): ``matplotlib`` may only be imported inside functions."""
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:  # module level only
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not any(n.split(".")[0] == "matplotlib" for n in names), path.name


def _forbidden_for(module: str) -> set[str]:
    candidates = [p for p in FORBIDDEN_IMPORTS if module == p or module.startswith(p + ".")]
    if not candidates:
        return set()
    return FORBIDDEN_IMPORTS[max(candidates, key=len)]


@pytest.mark.parametrize(
    "path", list(_source_files()), ids=lambda p: _module_name(p) or "(package root)"
)
def test_t_arch_03_import_direction_obeys_the_dependency_rules(path: Path) -> None:
    """T-ARCH-03: AST scan; imports obey docs/02 section 2.1."""
    module = _module_name(path)
    forbidden = _forbidden_for(module)
    imported = _imported_internal(ast.parse(path.read_text(encoding="utf-8")))
    violations = {i for i in imported if i.split(".")[0] in forbidden}
    # A module may import from its own package (e.g. fingerprint.generator -> fingerprint.hashing).
    assert not violations, f"{module or PACKAGE_NAME} must not import {sorted(violations)}"


def test_t_arch_03_the_rule_table_catches_a_violation() -> None:
    """T-ARCH-03 self-check: the scanner flags a ``matching`` module importing ``database``."""
    tree = ast.parse("from sonic_fingerprint.database.repository import FingerprintRepository")
    imported = _imported_internal(tree)
    assert {i.split(".")[0] for i in imported} & _forbidden_for("matching.matcher")


def test_t_arch_03_every_rule_names_a_real_module() -> None:
    """T-ARCH-03 hygiene: the rule table does not rot when modules are renamed."""
    existing = {m.name for m in pkgutil.iter_modules([str(PACKAGE_ROOT)])}
    for prefix in FORBIDDEN_IMPORTS:
        assert prefix.split(".")[0] in existing, prefix


PRINTING_MODULES = {
    PACKAGE_ROOT / "main.py",  # the command line
    PACKAGE_ROOT / "evaluation" / "__main__.py",  # the evaluation command line (Phase 10)
}


def test_t_arch_04_no_print_in_src_except_the_command_lines() -> None:
    """T-ARCH-04: no ``print(`` call in ``src/`` except the two command-line modules."""
    offenders = []
    for path in _source_files():
        if path in PRINTING_MODULES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                offenders.append(f"{_module_name(path)}:{node.lineno}")
    assert not offenders, offenders
