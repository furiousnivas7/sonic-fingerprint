"""Configuration (docs/08 section 9.1: T-CFG-01..06; docs/03 section 7)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from sonic_fingerprint.config import (
    ENV_DB_PATH,
    AudioConfig,
    EngineConfig,
    FingerprintConfig,
    LibraryConfig,
    MatchingConfig,
    load_config,
)
from sonic_fingerprint.errors import ConfigurationError, SonicFingerprintError

# --------------------------------------------------------------------- T-CFG-01


def test_t_cfg_01_default_configs_validate() -> None:
    """T-CFG-01: every default configuration validates."""
    config = EngineConfig()
    assert config.audio == AudioConfig()
    assert config.fingerprint == FingerprintConfig()
    assert config.matching == MatchingConfig()
    assert config.library == LibraryConfig()


def test_t_cfg_01_defaults_match_the_parameter_register() -> None:
    """T-CFG-01: defaults equal docs/05 section 12 (deliberately pinned).

    These literals are pinned on purpose: this test fails if a default drifts from the
    parameter register. Change a default only through its experiment, an ADR, and the
    register (CLAUDE.md, "Algorithm parameters").
    """
    fp = FingerprintConfig()
    assert (fp.sample_rate, fp.n_fft, fp.hop_length, fp.window) == (8000, 1024, 128, "hann")
    assert (fp.peak_neighborhood_bins, fp.peak_neighborhood_frames) == (11, 21)
    assert (fp.peak_floor_db, fp.peak_min_hz, fp.peak_max_hz) == (-60.0, 50.0, 3600.0)
    assert (fp.max_peaks_per_second, fp.fan_out) == (15, 5)
    assert (fp.target_dt_min_frames, fp.target_dt_max_frames) == (1, 127)
    assert (fp.freq_quant_bins, fp.dt_quant_frames, fp.freq_bits, fp.dt_bits) == (1, 2, 9, 7)
    assert fp.highpass_hz == 100.0
    assert fp.log_epsilon == 1e-10
    mc = MatchingConfig()
    assert (mc.offset_tolerance_frames, mc.min_votes, mc.strong_votes) == (2, 20, 50)
    assert (mc.min_ratio, mc.top_k) == (2.0, 5)
    ac = AudioConfig()
    assert (ac.min_duration_s, ac.max_duration_s, ac.min_peak_amplitude) == (1.0, 600.0, 1e-4)
    lc = LibraryConfig()
    assert lc.db_path == "data/library.sqlite3"
    assert (lc.min_reference_landmarks, lc.on_duplicate) == (100, "error")
    assert (lc.lookup_chunk_size, lc.insert_chunk_size) == (900, 50000)
    assert lc.backup_before_migrate is True


def test_t_cfg_01_derived_quantities_match_the_specification() -> None:
    """The worked numbers of docs/05 sections 3.6 and 12: bins 7..460, 7.81 Hz bins."""
    fp = FingerprintConfig()
    assert fp.n_bins == fp.n_fft // 2 + 1
    assert fp.bin_hz == 7.8125  # 8000 / 1024
    assert fp.frame_seconds == 0.016  # 128 / 8000
    assert (fp.min_bin, fp.max_bin) == (7, 460)  # docs/05 section 12, P-17 rationale
    assert fp.max_bin < 2**fp.freq_bits
    assert fp.target_dt_max_frames // fp.dt_quant_frames < 2**fp.dt_bits


def test_the_frozen_defaults_are_the_configuration_evaluated_in_phase_10b() -> None:
    """ADR-005: the defaults are candidate A of the joint run, config_id 7d743e440aca77dc.

    The id is recorded in experiments/results/EXP-07_dev_20270101T191700Z_fbf5e77.json; if
    this fails, the defaults no longer match what was measured on the dev split.
    """
    assert FingerprintConfig().config_id == "7d743e440aca77dc"
    assert MatchingConfig().offset_tolerance_frames == 2


# --------------------------------------------------------------------- T-CFG-02

INVALID_CASES: list[tuple[type, dict[str, object], str]] = [
    # (class, kwargs, field that must be named in the message)
    (FingerprintConfig, {"peak_neighborhood_bins": 20}, "peak_neighborhood_bins"),
    (FingerprintConfig, {"peak_neighborhood_frames": 40}, "peak_neighborhood_frames"),
    (FingerprintConfig, {"peak_neighborhood_bins": -3}, "peak_neighborhood_bins"),
    (FingerprintConfig, {"freq_bits": 12, "dt_bits": 8}, "freq_bits"),  # 2F + D = 32 > 31
    (FingerprintConfig, {"freq_bits": 8}, "freq_bits"),  # max_bin 460 needs 9 bits
    (FingerprintConfig, {"dt_bits": 5}, "dt_bits"),  # dt_max 127 // 2 = 63 needs 6 bits
    (FingerprintConfig, {"dt_bits": 6, "dt_quant_frames": 1}, "dt_bits"),  # 127 needs 7
    (FingerprintConfig, {"sample_rate": 0}, "sample_rate"),
    (FingerprintConfig, {"sample_rate": -11025}, "sample_rate"),
    (FingerprintConfig, {"sample_rate": 11025.0}, "sample_rate"),
    (FingerprintConfig, {"sample_rate": True}, "sample_rate"),
    (FingerprintConfig, {"n_fft": 1023}, "n_fft"),
    (FingerprintConfig, {"hop_length": 0}, "hop_length"),
    (FingerprintConfig, {"hop_length": 2048}, "hop_length"),
    (FingerprintConfig, {"window": "blackman"}, "window"),
    (FingerprintConfig, {"log_epsilon": 0.0}, "log_epsilon"),
    (FingerprintConfig, {"log_epsilon": math.nan}, "log_epsilon"),
    (FingerprintConfig, {"peak_floor_db": 0.0}, "peak_floor_db"),
    (FingerprintConfig, {"peak_floor_db": "low"}, "peak_floor_db"),
    (FingerprintConfig, {"peak_min_hz": -1.0}, "peak_min_hz"),
    (FingerprintConfig, {"peak_min_hz": 6000.0}, "peak_max_hz"),  # min above max
    (FingerprintConfig, {"peak_max_hz": 6000.0}, "peak_max_hz"),  # above Nyquist 5512.5
    (FingerprintConfig, {"highpass_hz": 0.0}, "highpass_hz"),
    (FingerprintConfig, {"highpass_hz": 6000.0}, "highpass_hz"),
    (FingerprintConfig, {"max_peaks_per_second": 0}, "max_peaks_per_second"),
    (FingerprintConfig, {"fan_out": 0}, "fan_out"),
    (FingerprintConfig, {"target_dt_min_frames": 0}, "target_dt_min_frames"),
    (FingerprintConfig, {"target_dt_max_frames": 0}, "target_dt_max_frames"),
    (FingerprintConfig, {"freq_quant_bins": 0}, "freq_quant_bins"),
    (FingerprintConfig, {"dt_quant_frames": 0}, "dt_quant_frames"),
    (FingerprintConfig, {"peak_min_hz": 5.0, "peak_max_hz": 6.0}, "peak_min_hz"),  # no bin inside
    (AudioConfig, {"min_duration_s": 0.0}, "min_duration_s"),
    (AudioConfig, {"min_duration_s": 10.0, "max_duration_s": 5.0}, "max_duration_s"),
    (AudioConfig, {"min_peak_amplitude": 0.0}, "min_peak_amplitude"),
    (AudioConfig, {"min_peak_amplitude": 2.0}, "min_peak_amplitude"),
    (MatchingConfig, {"min_votes": 60}, "strong_votes"),  # min_votes > strong_votes (default 50)
    (MatchingConfig, {"strong_votes": 10}, "strong_votes"),
    (MatchingConfig, {"min_votes": 0}, "min_votes"),
    (MatchingConfig, {"offset_tolerance_frames": -1}, "offset_tolerance_frames"),
    (MatchingConfig, {"min_ratio": 0.5}, "min_ratio"),
    (MatchingConfig, {"top_k": 0}, "top_k"),
    (LibraryConfig, {"db_path": ""}, "db_path"),
    (LibraryConfig, {"min_reference_landmarks": 0}, "min_reference_landmarks"),
    (LibraryConfig, {"on_duplicate": "overwrite"}, "on_duplicate"),
    (LibraryConfig, {"lookup_chunk_size": 1000}, "lookup_chunk_size"),
    (LibraryConfig, {"lookup_chunk_size": 0}, "lookup_chunk_size"),
    (LibraryConfig, {"insert_chunk_size": 0}, "insert_chunk_size"),
    (LibraryConfig, {"backup_before_migrate": "yes"}, "backup_before_migrate"),
]


@pytest.mark.parametrize(("cls", "kwargs", "field_name"), INVALID_CASES)
def test_t_cfg_02_invalid_value_raises_configuration_error_naming_the_field(
    cls: type, kwargs: dict[str, object], field_name: str
) -> None:
    """T-CFG-02: each invalid value raises ``ConfigurationError`` naming the field."""
    with pytest.raises(ConfigurationError) as excinfo:
        cls(**kwargs)
    assert field_name in str(excinfo.value)
    assert cls.__name__ in str(excinfo.value)


def test_t_cfg_02_configuration_error_is_a_sonic_fingerprint_error() -> None:
    """The CLI catches ``SonicFingerprintError``; config errors must be included."""
    assert issubclass(ConfigurationError, SonicFingerprintError)


# --------------------------------------------------------------------- T-CFG-03


def test_t_cfg_03_toml_loads(tmp_path: Path) -> None:
    """T-CFG-03: a TOML file sets values in each section."""
    path = tmp_path / "config.toml"
    path.write_text(
        "[matching]\nmin_votes = 30\nstrong_votes = 60\n"
        "[library]\ndb_path = 'somewhere/lib.sqlite3'\n"
        "[fingerprint]\nfan_out = 4\npeak_floor_db = -40\n"  # TOML integer for a float field
        "[audio]\nmax_duration_s = 300\n"
    )
    config = load_config(path, env={})
    assert (config.matching.min_votes, config.matching.strong_votes) == (30, 60)
    assert config.library.db_path == "somewhere/lib.sqlite3"
    assert config.fingerprint.fan_out == 4
    assert config.fingerprint.peak_floor_db == -40.0
    assert isinstance(config.fingerprint.peak_floor_db, float)
    assert config.audio.max_duration_s == 300.0
    # Untouched sections keep their defaults.
    assert config.fingerprint.n_fft == FingerprintConfig().n_fft


@pytest.mark.parametrize("written", ["0", "0.0"])
def test_t_cfg_03_highpass_zero_in_toml_disables_the_filter(tmp_path: Path, written: str) -> None:
    """docs/03 section 7.3: TOML has no null, so 0 means ``None``; the id is unchanged."""
    path = tmp_path / "c.toml"
    path.write_text(f"[fingerprint]\nhighpass_hz = {written}\n")
    config = load_config(path, env={})
    assert config.fingerprint.highpass_hz is None
    assert config.fingerprint == FingerprintConfig(highpass_hz=None)
    assert config.fingerprint.config_id == FingerprintConfig(highpass_hz=None).config_id


def test_t_cfg_03_highpass_off_rule_applies_only_to_zero_from_the_file(tmp_path: Path) -> None:
    """A boolean stays invalid, another number stays a cut-off, overrides keep Python rules."""
    path = tmp_path / "c.toml"
    path.write_text("[fingerprint]\nhighpass_hz = false\n")
    with pytest.raises(ConfigurationError, match="highpass_hz"):
        load_config(path, env={})
    path.write_text("[fingerprint]\nhighpass_hz = 80\n")
    assert load_config(path, env={}).fingerprint.highpass_hz == 80
    with pytest.raises(ConfigurationError, match="highpass_hz"):
        load_config(env={}, overrides={"fingerprint": {"highpass_hz": 0}})


def test_t_cfg_03_unknown_key_is_rejected(tmp_path: Path) -> None:
    """T-CFG-03: a typo in a key must not pass silently."""
    path = tmp_path / "config.toml"
    path.write_text("[matching]\nmin_vote = 30\n")
    with pytest.raises(ConfigurationError, match="min_vote"):
        load_config(path, env={})


def test_t_cfg_03_unknown_section_is_rejected(tmp_path: Path) -> None:
    """T-CFG-03: an unknown section is rejected and the valid ones are listed."""
    path = tmp_path / "config.toml"
    path.write_text("[matchin]\nmin_votes = 30\n")
    with pytest.raises(ConfigurationError, match="matchin"):
        load_config(path, env={})


def test_t_cfg_03_section_must_be_a_table(tmp_path: Path) -> None:
    """A section given as a bare value (``matching = 5``) is rejected, not misread."""
    path = tmp_path / "config.toml"
    path.write_text("matching = 5\n")
    with pytest.raises(ConfigurationError, match=r"\[matching\].*table"):
        load_config(path, env={})


def test_t_cfg_03_invalid_value_in_toml_names_the_field(tmp_path: Path) -> None:
    """A bad value in the file surfaces the same field-naming error."""
    path = tmp_path / "config.toml"
    path.write_text("[fingerprint]\npeak_neighborhood_bins = 20\n")
    with pytest.raises(ConfigurationError, match="peak_neighborhood_bins"):
        load_config(path, env={})


def test_t_cfg_03_malformed_toml_is_a_configuration_error(tmp_path: Path) -> None:
    """Malformed TOML is reported as ``ConfigurationError`` with the file name only."""
    path = tmp_path / "broken.toml"
    path.write_text("[matching\nmin_votes = ")
    with pytest.raises(ConfigurationError, match=r"broken\.toml"):
        load_config(path, env={})


def test_t_cfg_03_missing_file_is_a_configuration_error(tmp_path: Path) -> None:
    """A missing file is reported as ``ConfigurationError`` without a traceback type leak."""
    with pytest.raises(ConfigurationError, match=r"absent\.toml"):
        load_config(tmp_path / "absent.toml", env={})


def test_t_cfg_03_error_does_not_leak_the_full_path(tmp_path: Path) -> None:
    """docs/03 section 8: messages carry file names, not full home paths."""
    with pytest.raises(ConfigurationError) as excinfo:
        load_config(tmp_path / "absent.toml", env={})
    assert str(tmp_path) not in str(excinfo.value)


# --------------------------------------------------------------------- T-CFG-04


def test_t_cfg_04_precedence_arguments_over_env_over_toml_over_defaults(tmp_path: Path) -> None:
    """T-CFG-04: explicit arguments > environment > TOML > defaults."""
    path = tmp_path / "config.toml"
    path.write_text("[library]\ndb_path = 'from_toml.sqlite3'\n")
    default = LibraryConfig().db_path
    env = {ENV_DB_PATH: "from_env.sqlite3"}
    overrides = {"library": {"db_path": "from_args.sqlite3"}}

    assert load_config(env={}).library.db_path == default
    assert load_config(path, env={}).library.db_path == "from_toml.sqlite3"
    assert load_config(path, env=env).library.db_path == "from_env.sqlite3"
    assert load_config(path, env=env, overrides=overrides).library.db_path == "from_args.sqlite3"
    assert load_config(env=env).library.db_path == "from_env.sqlite3"  # env without a file


def test_t_cfg_04_empty_env_value_is_ignored() -> None:
    """An empty ``SONIC_FP_DB`` does not blank the database path."""
    assert load_config(env={ENV_DB_PATH: ""}).library.db_path == LibraryConfig().db_path


def test_t_cfg_04_overrides_are_validated() -> None:
    """Explicit arguments pass through the same validation and unknown-key checks."""
    with pytest.raises(ConfigurationError, match="top_k"):
        load_config(env={}, overrides={"matching": {"top_k": 0}})
    with pytest.raises(ConfigurationError, match="nope"):
        load_config(env={}, overrides={"matching": {"nope": 1}})


def test_t_cfg_04_reads_os_environ_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no ``env`` argument the real environment is consulted."""
    monkeypatch.setenv(ENV_DB_PATH, "from_process_env.sqlite3")
    assert load_config().library.db_path == "from_process_env.sqlite3"


# --------------------------------------------------------------------- T-CFG-05

# One valid, different value for every fingerprint-affecting field, each valid on its own
# against the defaults. `window` has a single supported value, so it cannot be varied.
ALTERNATIVE_VALUES: dict[str, object] = {
    "sample_rate": 22050,
    "highpass_hz": None,
    "n_fft": 512,
    "hop_length": 256,
    "log_epsilon": 1e-9,
    "peak_neighborhood_bins": 21,
    "peak_neighborhood_frames": 41,
    "peak_floor_db": -40.0,
    "peak_min_hz": 100.0,
    "peak_max_hz": 3000.0,
    "max_peaks_per_second": 20,
    "fan_out": 4,
    "target_dt_min_frames": 2,
    "target_dt_max_frames": 100,
    "freq_quant_bins": 2,
    "dt_quant_frames": 1,
    "freq_bits": 10,
    "dt_bits": 8,
}


def test_t_cfg_05_alternatives_cover_every_field() -> None:
    """Guard: adding a ``FingerprintConfig`` field forces this table to be updated."""
    names = {f.name for f in dataclasses.fields(FingerprintConfig)}
    assert names == set(ALTERNATIVE_VALUES) | {"window"}


@pytest.mark.parametrize("field_name", sorted(ALTERNATIVE_VALUES))
def test_t_cfg_05_config_id_changes_with_every_fingerprint_affecting_field(
    field_name: str,
) -> None:
    """T-CFG-05: changing any fingerprint-affecting field changes ``config_id``."""
    base = FingerprintConfig()
    changed = dataclasses.replace(base, **{field_name: ALTERNATIVE_VALUES[field_name]})
    assert changed.config_id != base.config_id


def test_t_cfg_05_config_id_is_stable_within_a_process() -> None:
    """T-CFG-05: equal configurations have equal ids; the id is 16 lowercase hex characters."""
    a, b = FingerprintConfig(), FingerprintConfig()
    assert a.config_id == b.config_id
    assert len(a.config_id) == 16
    assert all(c in "0123456789abcdef" for c in a.config_id)


def test_t_cfg_05_config_id_is_stable_across_runs() -> None:
    """T-CFG-05: the id does not depend on the process (hash randomisation, import order)."""
    code = "from sonic_fingerprint.config import FingerprintConfig as C; print(C().config_id)"
    ids = set()
    for seed in ("0", "1", "12345"):
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": seed, "PATH": ""},
            timeout=120,
        )
        ids.add(result.stdout.strip())
    assert ids == {FingerprintConfig().config_id}


def test_t_cfg_05_config_id_is_the_documented_digest_of_the_canonical_json() -> None:
    """docs/03 section 7.2: first 16 hex chars of SHA-256 of sorted, compact JSON."""
    config = FingerprintConfig()
    text = config.canonical_json()
    assert " " not in text
    assert text == json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
    parsed = json.loads(text)
    assert set(parsed) == {f.name for f in dataclasses.fields(FingerprintConfig)}
    assert parsed["highpass_hz"] == 100.0
    no_filter = json.loads(dataclasses.replace(config, highpass_hz=None).canonical_json())
    assert no_filter["highpass_hz"] is None  # `null` for None
    assert config.config_id == hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def test_t_cfg_05_config_id_ignores_how_a_number_was_written() -> None:
    """``-50`` (a TOML integer) and ``-50.0`` describe the same configuration."""
    assert (
        FingerprintConfig(peak_floor_db=-50).config_id
        == FingerprintConfig(peak_floor_db=-50.0).config_id
    )


def test_t_cfg_05_config_id_is_unchanged_by_matching_library_and_audio_fields() -> None:
    """T-CFG-05: only ``FingerprintConfig`` fields affect the id."""
    base = EngineConfig()
    other = EngineConfig(
        audio=AudioConfig(max_duration_s=300.0),
        matching=MatchingConfig(min_votes=30, top_k=3),
        library=LibraryConfig(db_path="elsewhere.sqlite3", on_duplicate="skip"),
    )
    assert other.fingerprint.config_id == base.fingerprint.config_id
    assert not hasattr(MatchingConfig(), "config_id")


# --------------------------------------------------------------------- T-CFG-06


@pytest.mark.parametrize(
    ("config", "field_name", "value"),
    [
        (AudioConfig(), "min_duration_s", 2.0),
        (FingerprintConfig(), "fan_out", 9),
        (MatchingConfig(), "min_votes", 99),
        (LibraryConfig(), "db_path", "x"),
        (EngineConfig(), "fingerprint", FingerprintConfig()),
    ],
    ids=["audio", "fingerprint", "matching", "library", "engine"],
)
def test_t_cfg_06_config_dataclasses_are_immutable(
    config: object, field_name: str, value: object
) -> None:
    """T-CFG-06: assigning to a field of any config class raises."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, field_name, value)


def test_t_cfg_06_configs_are_hashable_and_comparable() -> None:
    """Frozen dataclasses give value equality and hashing, so configs can key caches."""
    assert FingerprintConfig() == FingerprintConfig()
    assert hash(FingerprintConfig()) == hash(FingerprintConfig())
    assert FingerprintConfig() != FingerprintConfig(fan_out=4)
