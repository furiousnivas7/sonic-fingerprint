"""Logging setup for applications (the CLI and the dashboard).

Specified in docs/03 section 8. The library itself never configures logging, adds
handlers, or prints: every module just uses ``logging.getLogger(__name__)``. Only an
application calls :func:`setup_logging`, once, at start-up.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping

from sonic_fingerprint.errors import ConfigurationError

ENV_LOG_LEVEL = "SONIC_FP_LOG_LEVEL"
"""Environment variable that overrides the default log level (docs/03 section 6.5)."""

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
"""Message format required by docs/03 section 8."""

PACKAGE_LOGGER_NAME = "sonic_fingerprint"
"""Logger that owns every module logger of the package."""

LOG_LEVEL_NAMES: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

_HANDLER_MARKER = "_sonic_fingerprint_handler"


def resolve_log_level(
    level: str | None = None,
    *,
    default: str = "WARNING",
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve a log level with the precedence explicit argument, environment, default.

    Args:
        level: Explicit level name (for example from ``--log-level``), or ``None``.
        default: Level name used when neither ``level`` nor the environment gives one.
            The CLI uses ``"WARNING"`` and the dashboard ``"INFO"`` (docs/03 section 8).
        env: Environment mapping; ``os.environ`` when ``None``.

    Returns:
        The numeric :mod:`logging` level.

    Raises:
        ConfigurationError: The chosen name is not a known level.
    """
    environment = os.environ if env is None else env
    chosen = level or environment.get(ENV_LOG_LEVEL) or default
    name = chosen.strip().upper()
    if name not in LOG_LEVEL_NAMES:
        raise ConfigurationError(
            f"Unknown log level {chosen!r}. Valid levels: {', '.join(LOG_LEVEL_NAMES)}."
        )
    return logging.getLevelNamesMapping()[name]


def setup_logging(
    level: str | None = None,
    *,
    default: str = "WARNING",
    env: Mapping[str, str] | None = None,
) -> None:
    """Configure logging for the package's loggers; safe to call repeatedly.

    A single stderr handler is attached to the ``sonic_fingerprint`` logger (stdout is
    reserved for results). Calling this again replaces that handler instead of adding a
    second one, so a Streamlit re-run does not duplicate every message. Third-party
    loggers and the root logger are left untouched.

    Args:
        level: Explicit level name, or ``None`` to use ``SONIC_FP_LOG_LEVEL`` / ``default``.
        default: Fallback level name; see :func:`resolve_log_level`.
        env: Environment mapping; ``os.environ`` when ``None``.

    Raises:
        ConfigurationError: The chosen level name is not known.
    """
    numeric_level = resolve_log_level(level, default=default, env=env)
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler()  # stderr
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    setattr(handler, _HANDLER_MARKER, True)
    logger.addHandler(handler)
    logger.setLevel(numeric_level)
    logger.propagate = False
