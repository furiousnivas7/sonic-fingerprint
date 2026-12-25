"""Packaging checks: files other than ``.py`` modules that must ship with the package."""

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


def test_migration_scripts_are_declared_as_package_data() -> None:
    """The ``.sql`` migrations ship in a wheel only if ``pyproject.toml`` lists them."""
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    package_data = config["tool"]["setuptools"]["package-data"]
    assert "database/migrations/*.sql" in package_data["sonic_fingerprint"]


def test_every_migration_script_matches_the_package_data_pattern() -> None:
    """A script elsewhere, or with another extension, would be left out of the wheel."""
    folder = files("sonic_fingerprint").joinpath("database", "migrations")
    names = sorted(entry.name for entry in folder.iterdir() if entry.name != "__pycache__")
    assert names
    assert all(name.endswith(".sql") for name in names), names
