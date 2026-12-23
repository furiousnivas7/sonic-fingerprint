"""Command-line entry point and package import smoke tests (Phase 01 acceptance criteria)."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys

import pytest

import sonic_fingerprint
from sonic_fingerprint.main import PROGRAM_NAME, main


def test_version_flag_prints_the_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    """``--version`` prints ``<program> <version>`` and exits 0."""
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"{PROGRAM_NAME} {sonic_fingerprint.__version__}"


def test_help_flag_describes_the_program(capsys: pytest.CaptureFixture[str]) -> None:
    """``--help`` prints usage and exits 0."""
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert f"usage: {PROGRAM_NAME}" in out
    assert "--version" in out


def test_no_arguments_prints_help_and_succeeds(capsys: pytest.CaptureFixture[str]) -> None:
    """With nothing to do yet, running with no arguments shows the help and returns 0."""
    assert main([]) == 0
    assert f"usage: {PROGRAM_NAME}" in capsys.readouterr().out


def test_unknown_option_is_a_usage_error() -> None:
    """Exit code 2 is the usage-error code of docs/07 section 10."""
    with pytest.raises(SystemExit) as excinfo:
        main(["--no-such-option"])
    assert excinfo.value.code == 2


def test_python_dash_m_entry_point_works() -> None:
    """``python -m sonic_fingerprint --version`` works in a fresh interpreter."""
    result = subprocess.run(
        [sys.executable, "-m", "sonic_fingerprint", "--version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"{PROGRAM_NAME} {sonic_fingerprint.__version__}"


def test_package_imports_and_reports_the_installed_version() -> None:
    """Import smoke test: ``__version__`` is the installed distribution's version."""
    assert sonic_fingerprint.__version__ == importlib.metadata.version("sonic-fingerprint")


def test_every_name_in_all_is_importable() -> None:
    """``__all__`` lists only names that exist (docs/07 section 9.1)."""
    for name in sonic_fingerprint.__all__:
        assert hasattr(sonic_fingerprint, name), name
    assert len(set(sonic_fingerprint.__all__)) == len(sonic_fingerprint.__all__)
