"""``FingerprintGenerator``: audio to fingerprint (docs/07 section 6; Phase 06).

The generator chains the pure pipeline stages: ``preprocess_audio`` (docs/04),
``compute_spectrogram`` (docs/05 section 3), ``detect_peaks`` (section 5), and
``generate_landmarks`` (sections 6-7). It holds only its configuration, so one instance
can be reused for any number of clips. It does no I/O.
"""

from __future__ import annotations

import logging

from sonic_fingerprint.audio.preprocessing import preprocess_audio
from sonic_fingerprint.config import AudioConfig, FingerprintConfig
from sonic_fingerprint.fingerprint.hashing import generate_landmarks
from sonic_fingerprint.models import AnalysisArtifacts, AudioData, Fingerprint
from sonic_fingerprint.signal_processing.peaks import detect_peaks
from sonic_fingerprint.signal_processing.stft import compute_spectrogram

log = logging.getLogger(__name__)


class FingerprintGenerator:
    """Turn decoded audio into a :class:`~sonic_fingerprint.models.Fingerprint`.

    Stateless apart from its configuration: safe to reuse and to call repeatedly.

    Args:
        config: Analysis and hashing parameters; fixes the fingerprint's ``config_id``.
        audio_config: Preprocessing limits, such as the silence threshold.
    """

    def __init__(self, config: FingerprintConfig, audio_config: AudioConfig) -> None:
        """Store the configuration; no work is done until a clip is given."""
        self._config = config
        self._audio_config = audio_config

    @property
    def config_id(self) -> str:
        """The ``config_id`` that every fingerprint from this generator carries."""
        return self._config.config_id

    def generate(self, audio: AudioData) -> Fingerprint:
        """Fingerprint one clip: preprocess, spectrogram, peaks, landmarks.

        Args:
            audio: Decoded audio, as ``load_audio`` returns it. Not modified.

        Returns:
            A fingerprint satisfying the docs/05 section 8 invariants, with
            ``config_id == self.config_id``. A clip with too few peaks gives an empty
            fingerprint (length 0); it does not raise.

        Raises:
            SilentAudioError: The clip's peak is below ``AudioConfig.min_peak_amplitude``.
            SignalTooShortError: The prepared clip is shorter than one analysis frame.
        """
        return self.analyze(audio).fingerprint

    def analyze(self, audio: AudioData) -> AnalysisArtifacts:
        """Like :meth:`generate`, but also return every intermediate (for the explorer).

        Holds the prepared samples and the full spectrogram, so it needs more memory than
        :meth:`generate`.

        Args:
            audio: Decoded audio, as ``load_audio`` returns it. Not modified.

        Returns:
            The prepared audio, its spectrogram, its peaks, and the fingerprint.

        Raises:
            SilentAudioError: As for :meth:`generate`.
            SignalTooShortError: As for :meth:`generate`.
        """
        prepared = preprocess_audio(audio, self._config, self._audio_config)
        spectrogram = compute_spectrogram(prepared, self._config)
        peaks = detect_peaks(spectrogram, self._config)
        hashes, anchor_frames = generate_landmarks(peaks, self._config)
        fingerprint = Fingerprint(
            hashes=hashes,
            anchor_frames=anchor_frames,
            n_peaks=len(peaks),
            duration_s=prepared.duration_s,
            config_id=self.config_id,
        )
        log.debug(
            "fingerprint of %s: %d landmarks from %d peaks over %.2f s",
            prepared.source_name,
            len(fingerprint),
            len(peaks),
            prepared.duration_s,
        )
        return AnalysisArtifacts(prepared, spectrogram, peaks, fingerprint)
