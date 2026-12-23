"""Logging setup (docs/03 section 8)."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from sonic_fingerprint.errors import ConfigurationError
from sonic_fingerprint.logging_utils import (
    ENV_LOG_LEVEL,
    PACKAGE_LOGGER_NAME,
    resolve_log_level,
    setup_logging,
)


@pytest.fixture(autouse=True)
def _restore_package_logger() -> Iterator[None]:
    """Leave the package logger exactly as found, whatever a test did to it."""
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def test_level_precedence_argument_over_environment_over_default() -> None:
    """Explicit argument > ``SONIC_FP_LOG_LEVEL`` > default (docs/03 sections 6.5 and 8)."""
    env = {ENV_LOG_LEVEL: "ERROR"}
    assert resolve_log_level("debug", env=env) == logging.DEBUG
    assert resolve_log_level(None, env=env) == logging.ERROR
    assert resolve_log_level(None, env={}) == logging.WARNING  # CLI default
    assert resolve_log_level(None, default="INFO", env={}) == logging.INFO  # dashboard default


def test_level_names_are_case_insensitive_and_trimmed() -> None:
    """``info``, ``INFO`` and `` Info `` are the same level."""
    assert resolve_log_level("info", env={}) == resolve_log_level(" Info ", env={}) == logging.INFO


@pytest.mark.parametrize("bad", ["loud", "TRACE", "10"])
def test_unknown_level_raises_configuration_error(bad: str) -> None:
    """An unknown level name is a configuration error that lists the valid names."""
    with pytest.raises(ConfigurationError, match="DEBUG"):
        resolve_log_level(bad, env={})


def test_setup_logging_writes_the_documented_format_to_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Messages go to stderr (stdout is for results) in the documented format."""
    setup_logging("INFO", env={})
    logging.getLogger("sonic_fingerprint.audio.loader").info("loaded %s", "clip.wav")
    captured = capsys.readouterr()
    assert captured.out == ""
    line = captured.err.strip()
    assert line.endswith("INFO    sonic_fingerprint.audio.loader: loaded clip.wav")
    assert line[:4].isdigit()  # asctime starts with the year


def test_setup_logging_respects_the_level(capsys: pytest.CaptureFixture[str]) -> None:
    """A message below the level is dropped."""
    setup_logging("WARNING", env={})
    logging.getLogger("sonic_fingerprint.x").info("hidden")
    logging.getLogger("sonic_fingerprint.x").warning("shown")
    err = capsys.readouterr().err
    assert "hidden" not in err
    assert "shown" in err


def test_setup_logging_is_idempotent(capsys: pytest.CaptureFixture[str]) -> None:
    """Calling it again (a Streamlit re-run) replaces the handler instead of duplicating output."""
    setup_logging("INFO", env={})
    setup_logging("INFO", env={})
    setup_logging("INFO", env={})
    logging.getLogger("sonic_fingerprint.x").info("once")
    assert capsys.readouterr().err.count("once") == 1
    assert len(logging.getLogger(PACKAGE_LOGGER_NAME).handlers) == 1


def test_setup_logging_leaves_the_root_logger_alone() -> None:
    """Only the package logger is configured; third-party and root loggers are untouched."""
    root = logging.getLogger()
    before = (list(root.handlers), root.level)
    setup_logging("DEBUG", env={})
    assert (list(root.handlers), root.level) == before


def test_importing_the_package_does_not_configure_logging() -> None:
    """The library never adds handlers on import (docs/03 section 8)."""
    code = (
        "import logging, sonic_fingerprint\n"
        "assert not logging.getLogger('sonic_fingerprint').handlers\n"
        "assert not logging.getLogger().handlers\n"
    )
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=120
    )
    assert result.returncode == 0, result.stderr
