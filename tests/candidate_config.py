"""The pre-freeze candidate fingerprint parameters, for tests of mechanisms.

The specification's worked examples (docs/04 section 5, docs/05 sections 3-7) and the unit
tests built on them use the candidate values of the parameter register (docs/05 section 12,
"Candidate" column). Phase 10b froze different defaults after measuring them on real music
(ADR-005). Tests that check *how* a stage works use this configuration, so that tuning the
defaults never changes what they check; the frozen defaults themselves are checked by
``tests/test_config.py`` and exercised by the end-to-end, engine, and CLI tests.
"""

from __future__ import annotations

from sonic_fingerprint.config import FingerprintConfig

CANDIDATE_FINGERPRINT = FingerprintConfig(
    sample_rate=11025,
    highpass_hz=None,
    hop_length=256,
    peak_neighborhood_bins=21,
    peak_neighborhood_frames=41,
    peak_floor_db=-50.0,
    peak_max_hz=5000.0,
    max_peaks_per_second=25,
    dt_quant_frames=1,
)
"""Fingerprint parameters P-01..P-19 at their candidate values (docs/05 section 12)."""

CANDIDATE_OFFSET_TOLERANCE_FRAMES = 1
"""P-20 at its candidate value (docs/05 section 12)."""
