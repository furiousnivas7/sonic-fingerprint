"""Packaging checks: the PEP 561 marker that lets type checkers use the package's hints."""

from __future__ import annotations

import tomllib
from importlib.resources import files
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_package_has_a_py_typed_marker() -> None:
    """``sonic_fingerprint/py.typed`` exists, so mypy checks code that imports the package."""
    assert files("sonic_fingerprint").joinpath("py.typed").is_file()


def test_py_typed_is_declared_as_package_data() -> None:
    """setuptools ships ``py.typed`` only if ``pyproject.toml`` lists it as package data."""
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    package_data = config["tool"]["setuptools"]["package-data"]
    assert "py.typed" in package_data["sonic_fingerprint"]
