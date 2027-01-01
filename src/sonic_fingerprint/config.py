"""Typed, validated, immutable configuration.

Specified in docs/03 section 7. All tunable values live in the frozen dataclasses below;
no parameter appears as a bare literal elsewhere (docs/10 section 4). Defaults are the
*candidate* values of the parameter register in docs/05 section 12 (``P-xx`` ids) and may
change only through the experiment process of docs/05 section 13 and an ADR.

Only :class:`FingerprintConfig` changes the fingerprint. Its :attr:`~FingerprintConfig.config_id`
is stored in the database and checked on every open (docs/06 section 3.1); the other classes
never affect stored data.

Validation runs in ``__post_init__`` and raises
:class:`~sonic_fingerprint.errors.ConfigurationError` naming the offending field.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

from sonic_fingerprint.errors import ConfigurationError

# ------------------------------------------------------------------ constants
ENV_DB_PATH = "SONIC_FP_DB"
"""Environment variable that overrides ``LibraryConfig.db_path`` (docs/03 section 6.5)."""

SUPPORTED_WINDOWS: tuple[str, ...] = ("hann",)
"""Windows the STFT implements. Only the periodic Hann window is specified (docs/05 section 3.3)."""

MAX_HASH_BITS = 31
"""Hashes must be ``< 2**31`` so they fit a signed 32-bit integer (docs/05 section 7.2)."""

CONFIG_ID_HEX_CHARS = 16
"""Length of ``config_id``: leading hex characters of a SHA-256 digest (docs/03 section 7.2)."""

MAX_LOOKUP_CHUNK = 999
"""SQLite's host-parameter limit in older builds; ``lookup_chunk_size`` may not exceed it
(docs/06 section 9)."""

OnDuplicate = Literal["error", "skip"]
_ON_DUPLICATE_CHOICES: tuple[str, ...] = ("error", "skip")


# ------------------------------------------------------------ field validators
def _fail(obj: object, name: str, problem: str, value: object) -> ConfigurationError:
    """Build the error naming the class and field (docs/03 section 7.1, rule 4)."""
    return ConfigurationError(f"{type(obj).__name__}.{name} {problem} (got {value!r})")


def _int_field(obj: object, name: str, *, ge: int | None = None, le: int | None = None) -> int:
    """Validate that ``obj.<name>`` is an integer (not a bool) within optional bounds."""
    value = getattr(obj, name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(obj, name, "must be an integer", value)
    if ge is not None and value < ge:
        raise _fail(obj, name, f"must be >= {ge}", value)
    if le is not None and value > le:
        raise _fail(obj, name, f"must be <= {le}", value)
    return value


def _float_field(
    obj: object,
    name: str,
    *,
    gt: float | None = None,
    ge: float | None = None,
    lt: float | None = None,
    le: float | None = None,
) -> float:
    """Validate a finite number within optional bounds and store it as a ``float``.

    Integers are accepted (TOML writes ``-50`` for ``-50.0``) and coerced, so that the
    canonical JSON, and therefore ``config_id``, does not depend on how a value was spelled.
    """
    value = getattr(obj, name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _fail(obj, name, "must be a number", value)
    number = float(value)
    if not math.isfinite(number):
        raise _fail(obj, name, "must be finite", value)
    if gt is not None and not number > gt:
        raise _fail(obj, name, f"must be > {gt}", value)
    if ge is not None and not number >= ge:
        raise _fail(obj, name, f"must be >= {ge}", value)
    if lt is not None and not number < lt:
        raise _fail(obj, name, f"must be < {lt}", value)
    if le is not None and not number <= le:
        raise _fail(obj, name, f"must be <= {le}", value)
    object.__setattr__(obj, name, number)  # frozen dataclass: coerce int -> float once
    return number


def _odd_field(obj: object, name: str) -> int:
    """Validate a positive odd integer (a maximum-filter neighbourhood is centred)."""
    value = _int_field(obj, name, ge=1)
    if value % 2 == 0:
        raise _fail(obj, name, "must be odd so the neighbourhood is centred", value)
    return value


# ------------------------------------------------------------------ AudioConfig
@dataclass(frozen=True, slots=True)
class AudioConfig:
    """Audio acceptance limits (docs/04 section 10). Does not affect the fingerprint.

    Attributes:
        min_duration_s: Shortest accepted audio in seconds.
        max_duration_s: Longest accepted audio in seconds; bounds memory (docs/04 section 11).
        min_peak_amplitude: Audio whose peak is below this linear level (1e-4 is about
            -80 dBFS) is treated as silent.
    """

    min_duration_s: float = 1.0
    max_duration_s: float = 600.0
    min_peak_amplitude: float = 1e-4

    def __post_init__(self) -> None:
        """Validate every field."""
        min_s = _float_field(self, "min_duration_s", gt=0.0)
        _float_field(self, "max_duration_s", ge=min_s)
        _float_field(self, "min_peak_amplitude", gt=0.0, le=1.0)


# ------------------------------------------------------------ FingerprintConfig
@dataclass(frozen=True, slots=True)
class FingerprintConfig:
    """Parameters that change the fingerprint (docs/05 section 12, ids P-01..P-19).

    Changing any field changes :attr:`config_id`; a library built under one ``config_id``
    cannot be searched under another.

    Attributes:
        sample_rate: Analysis sample rate in Hz (P-01).
        highpass_hz: Optional high-pass cut-off in Hz; ``None`` disables it (P-19).
        n_fft: STFT window length in samples (P-02).
        hop_length: STFT hop in samples (P-03).
        window: Window name; only ``"hann"`` is implemented (P-04).
        log_epsilon: Added before ``log10`` to avoid ``log(0)`` (P-05).
        peak_neighborhood_bins: Odd frequency extent of the local-maximum filter (P-06).
        peak_neighborhood_frames: Odd time extent of the local-maximum filter (P-07).
        peak_floor_db: Peaks must exceed this level in dB relative to the spectrogram
            maximum; must be negative (P-08).
        peak_min_hz: Lower edge of the band in which peaks are sought (P-09).
        peak_max_hz: Upper edge of that band (P-10).
        max_peaks_per_second: Cap on peaks kept per one-second block (P-11).
        fan_out: Targets paired with each anchor (P-12).
        target_dt_min_frames: Smallest anchor-to-target frame distance (P-13).
        target_dt_max_frames: Largest anchor-to-target frame distance (P-14).
        freq_quant_bins: Frequency quantisation step in bins (P-15).
        dt_quant_frames: Time-difference quantisation step in frames (P-16).
        freq_bits: Bits for each of the two frequency fields of a hash (P-17).
        dt_bits: Bits for the time-difference field of a hash (P-18).
    """

    sample_rate: int = 8000
    highpass_hz: float | None = 100.0
    n_fft: int = 1024
    hop_length: int = 128
    window: str = "hann"
    log_epsilon: float = 1e-10
    peak_neighborhood_bins: int = 11
    peak_neighborhood_frames: int = 21
    peak_floor_db: float = -60.0
    peak_min_hz: float = 50.0
    peak_max_hz: float = 3600.0
    max_peaks_per_second: int = 15
    fan_out: int = 5
    target_dt_min_frames: int = 1
    target_dt_max_frames: int = 127
    freq_quant_bins: int = 1
    dt_quant_frames: int = 2
    freq_bits: int = 9
    dt_bits: int = 7

    def __post_init__(self) -> None:
        """Validate every field and the cross-field constraints of docs/05 section 7.2."""
        sample_rate = _int_field(self, "sample_rate", ge=1)
        nyquist_hz = sample_rate / 2
        if self.highpass_hz is not None:
            _float_field(self, "highpass_hz", gt=0.0, lt=nyquist_hz)

        n_fft = _int_field(self, "n_fft", ge=2)
        if n_fft % 2 != 0:
            raise _fail(self, "n_fft", "must be even", n_fft)
        _int_field(self, "hop_length", ge=1, le=n_fft)
        if self.window not in SUPPORTED_WINDOWS:
            raise _fail(self, "window", f"must be one of {SUPPORTED_WINDOWS}", self.window)
        _float_field(self, "log_epsilon", gt=0.0)

        _odd_field(self, "peak_neighborhood_bins")
        _odd_field(self, "peak_neighborhood_frames")
        _float_field(self, "peak_floor_db", lt=0.0)
        peak_min_hz = _float_field(self, "peak_min_hz", ge=0.0)
        _float_field(self, "peak_max_hz", gt=peak_min_hz, le=nyquist_hz)
        _int_field(self, "max_peaks_per_second", ge=1)

        _int_field(self, "fan_out", ge=1)
        dt_min = _int_field(self, "target_dt_min_frames", ge=1)
        dt_max = _int_field(self, "target_dt_max_frames", ge=dt_min)
        freq_quant = _int_field(self, "freq_quant_bins", ge=1)
        dt_quant = _int_field(self, "dt_quant_frames", ge=1)
        freq_bits = _int_field(self, "freq_bits", ge=1)
        dt_bits = _int_field(self, "dt_bits", ge=1)

        # docs/05 section 7.2: every hash must be a non-negative value below 2**31.
        if 2 * freq_bits + dt_bits > MAX_HASH_BITS:
            raise _fail(
                self,
                "freq_bits",
                f"and dt_bits must satisfy 2*freq_bits + dt_bits <= {MAX_HASH_BITS}",
                (freq_bits, dt_bits),
            )
        if self.min_bin > self.max_bin:
            raise _fail(
                self,
                "peak_min_hz",
                "and peak_max_hz must span at least one STFT bin",
                (self.peak_min_hz, self.peak_max_hz),
            )
        if self.max_bin // freq_quant >= 2**freq_bits:
            raise _fail(
                self,
                "freq_bits",
                "is too small for the highest peak bin after quantisation",
                freq_bits,
            )
        if dt_max // dt_quant >= 2**dt_bits:
            raise _fail(
                self,
                "dt_bits",
                "is too small for target_dt_max_frames after quantisation",
                dt_bits,
            )

    # ---- derived, read-only quantities (docs/03 section 7.2) ----
    @property
    def n_bins(self) -> int:
        """Number of one-sided STFT frequency bins, ``n_fft // 2 + 1``."""
        return self.n_fft // 2 + 1

    @property
    def bin_hz(self) -> float:
        """Width of one STFT frequency bin in Hz, ``sample_rate / n_fft``."""
        return self.sample_rate / self.n_fft

    @property
    def frame_seconds(self) -> float:
        """Time between consecutive STFT frames in seconds, ``hop_length / sample_rate``."""
        return self.hop_length / self.sample_rate

    @property
    def min_bin(self) -> int:
        """Lowest bin inside the peak band, ``ceil(peak_min_hz / bin_hz)``."""
        return math.ceil(self.peak_min_hz * self.n_fft / self.sample_rate)

    @property
    def max_bin(self) -> int:
        """Highest bin inside the peak band, ``floor(peak_max_hz / bin_hz)``."""
        return math.floor(self.peak_max_hz * self.n_fft / self.sample_rate)

    # ---- identity ----
    def canonical_json(self) -> str:
        """Return the canonical JSON: every field, sorted keys, no whitespace, ``null`` for None."""
        values = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        return json.dumps(values, sort_keys=True, separators=(",", ":"))

    @property
    def config_id(self) -> str:
        """Identity of this configuration: leading hex of SHA-256 over :meth:`canonical_json`."""
        digest = hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()
        return digest[:CONFIG_ID_HEX_CHARS]


# ----------------------------------------------------------------- MatchingConfig
@dataclass(frozen=True, slots=True)
class MatchingConfig:
    """Matching and decision parameters (docs/05 sections 9-10). Does not affect stored data.

    Attributes:
        offset_tolerance_frames: Half-width ``w`` of the offset-voting window (P-20).
        min_votes: Fewest votes for any match (P-21).
        strong_votes: Votes at or above which a match is strong (P-22).
        min_ratio: Best votes must be at least this multiple of the runner-up's (P-23).
        top_k: Number of ranked candidates reported (P-24).
    """

    offset_tolerance_frames: int = 2
    min_votes: int = 20
    strong_votes: int = 50
    min_ratio: float = 2.0
    top_k: int = 5

    def __post_init__(self) -> None:
        """Validate every field."""
        _int_field(self, "offset_tolerance_frames", ge=0)
        min_votes = _int_field(self, "min_votes", ge=1)
        _int_field(self, "strong_votes", ge=min_votes)
        _float_field(self, "min_ratio", ge=1.0)
        _int_field(self, "top_k", ge=1)


# ----------------------------------------------------------------- LibraryConfig
@dataclass(frozen=True, slots=True)
class LibraryConfig:
    """Database and registration parameters (docs/06). Does not affect the fingerprint.

    Attributes:
        db_path: Library database path. The default is for CI and Linux; on macOS keep the
            database outside iCloud-synced folders (docs/03 section 6.4).
        min_reference_landmarks: Fewest landmarks a song needs to be registered.
        on_duplicate: Policy when identical audio is registered again: ``"error"`` or ``"skip"``.
        lookup_chunk_size: Hashes per ``IN (...)`` lookup statement (docs/06 section 9).
        insert_chunk_size: Rows per ``executemany`` batch (docs/06 section 9).
        backup_before_migrate: Copy a file database before applying a migration (docs/06 section 8).
    """

    db_path: str = "data/library.sqlite3"
    min_reference_landmarks: int = 100
    on_duplicate: OnDuplicate = "error"
    lookup_chunk_size: int = 900
    insert_chunk_size: int = 50000
    backup_before_migrate: bool = True

    def __post_init__(self) -> None:
        """Validate every field."""
        if not isinstance(self.db_path, str) or not self.db_path:
            raise _fail(self, "db_path", "must be a non-empty string", self.db_path)
        _int_field(self, "min_reference_landmarks", ge=1)
        if self.on_duplicate not in _ON_DUPLICATE_CHOICES:
            raise _fail(
                self, "on_duplicate", f"must be one of {_ON_DUPLICATE_CHOICES}", self.on_duplicate
            )
        _int_field(self, "lookup_chunk_size", ge=1, le=MAX_LOOKUP_CHUNK)
        _int_field(self, "insert_chunk_size", ge=1)
        if not isinstance(self.backup_before_migrate, bool):
            raise _fail(
                self, "backup_before_migrate", "must be a boolean", self.backup_before_migrate
            )


# ------------------------------------------------------------------ EngineConfig
@dataclass(frozen=True, slots=True)
class EngineConfig:
    """All configuration of the recognition engine.

    Attributes:
        audio: Audio acceptance limits.
        fingerprint: Parameters that define the fingerprint.
        matching: Matching and decision parameters.
        library: Database and registration parameters.
    """

    audio: AudioConfig = field(default_factory=AudioConfig)
    fingerprint: FingerprintConfig = field(default_factory=FingerprintConfig)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    library: LibraryConfig = field(default_factory=LibraryConfig)


# ---------------------------------------------------------------------- loading
_SECTIONS: dict[str, type] = {
    "audio": AudioConfig,
    "fingerprint": FingerprintConfig,
    "matching": MatchingConfig,
    "library": LibraryConfig,
}

_T = TypeVar("_T")

TOML_HIGHPASS_OFF = 0
"""TOML has no null, so ``highpass_hz = 0`` in a configuration file means ``None`` (no
high-pass filter; docs/03 section 7.3). Any other value is validated as a cut-off."""


def _merge(target: dict[str, dict[str, Any]], source: Mapping[str, Any], origin: str) -> None:
    """Merge ``{section: {key: value}}`` from ``source`` into ``target``, rejecting unknowns.

    Any is used because values come from TOML or callers and are validated by the
    dataclasses' ``__post_init__``.
    """
    for section, values in source.items():
        if section not in _SECTIONS:
            raise ConfigurationError(
                f"Unknown configuration section [{section}] in {origin}. "
                f"Valid sections: {', '.join(_SECTIONS)}."
            )
        if not isinstance(values, Mapping):
            raise ConfigurationError(f"Section [{section}] in {origin} must be a table.")
        known = {f.name for f in dataclasses.fields(_SECTIONS[section])}
        for key, value in values.items():
            if key not in known:
                raise ConfigurationError(
                    f"Unknown key '{key}' in section [{section}] of {origin}. "
                    f"Valid keys: {', '.join(sorted(known))}."
                )
            target[section][key] = value


def _build(cls: type[_T], values: Mapping[str, Any]) -> _T:
    """Instantiate a config class; value types are checked in its ``__post_init__``."""
    return cls(**values)


def load_config(
    path: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> EngineConfig:
    """Resolve the configuration with the precedence of docs/03 section 7.3.

    Highest precedence first: ``overrides`` (explicit arguments), environment variables,
    the TOML file, dataclass defaults.

    Args:
        path: Optional TOML file with sections ``[audio]``, ``[fingerprint]``, ``[matching]``
            and ``[library]``. In the file, ``highpass_hz = 0`` disables the high-pass
            filter (:data:`TOML_HIGHPASS_OFF`).
        env: Environment mapping to read; ``os.environ`` when ``None``. Only
            ``SONIC_FP_DB`` (``library.db_path``) is read here.
        overrides: Explicit values as ``{section: {key: value}}``, for example from CLI flags.

    Returns:
        The validated, immutable configuration.

    Raises:
        ConfigurationError: The file cannot be read or parsed, a section or key is unknown,
            or any value is invalid.
    """
    raw: dict[str, dict[str, Any]] = {name: {} for name in _SECTIONS}

    if path is not None:
        toml_path = Path(path)
        try:
            with toml_path.open("rb") as handle:
                parsed = tomllib.load(handle)
        except OSError as exc:
            raise ConfigurationError(f"Cannot read configuration file {toml_path.name}.") from exc
        except tomllib.TOMLDecodeError as exc:
            raise ConfigurationError(f"{toml_path.name} is not valid TOML: {exc}.") from exc
        _merge(raw, parsed, toml_path.name)
        highpass = raw["fingerprint"].get("highpass_hz")
        if type(highpass) in (int, float) and highpass == TOML_HIGHPASS_OFF:
            raw["fingerprint"]["highpass_hz"] = None

    environment = os.environ if env is None else env
    db_path = environment.get(ENV_DB_PATH)
    if db_path:
        raw["library"]["db_path"] = db_path

    if overrides is not None:
        _merge(raw, overrides, "overrides")

    return EngineConfig(
        audio=_build(AudioConfig, raw["audio"]),
        fingerprint=_build(FingerprintConfig, raw["fingerprint"]),
        matching=_build(MatchingConfig, raw["matching"]),
        library=_build(LibraryConfig, raw["library"]),
    )
