# 04 — Audio Processing Specification

| | |
|---|---|
| **Document ID** | SF-04 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze |
| **Last updated** | 2026-12-23 |
| **Depends on** | [01](01_PROJECT_REQUIREMENTS.md), [03](03_TECHNICAL_SPECIFICATION.md) |
| **Defines** | How audio enters the system and becomes the canonical signal the DSP stages consume |
| **Delivered in** | Phase 02 (loading, validation), Phase 03 (preprocessing) |

---

## 1. Scope and stage overview

```
 path | BinaryIO
    │ Stage A  load_audio        validate + decode                 → AudioData      float32 (n, ch)  native rate
    ▼
    │ Stage B  preprocess_audio  mono → resample → [filter] → normalise → PreparedAudio  float32 (n,)  fixed rate
    ▼
  (spectrogram: see 05 §3)
```

| Stage | Input | Output | Raises |
|---|---|---|---|
| A. Load | file path or seekable binary file object | `AudioData` | `AudioFileNotFoundError`, `EmptyAudioError`, `UnsupportedFormatError`, `CorruptAudioError`, `AudioTooShortError`, `AudioTooLongError` |
| B. Preprocess | `AudioData` | `PreparedAudio` | `SilentAudioError`, `ConfigurationError` |

Neither stage modifies its input (no in-place operations on caller-owned arrays) and neither touches the source file beyond reading it.

## 2. Data types

Full definitions in [07](07_API_AND_MODULE_CONTRACTS.md) §3. Summary:

| Type | Fields | Invariants |
|---|---|---|
| `AudioMetadata` | `format` (e.g. `"WAV"`), `subtype` (e.g. `"PCM_16"`), `sample_rate`, `n_channels`, `n_samples`, `duration_s`, `file_size_bytes`, `content_sha256`, `source_name` | `duration_s == n_samples / sample_rate` |
| `AudioData` | `samples`: `float32` `(n_samples, n_channels)`, `sample_rate`, `metadata` | finite values; amplitude as decoded (nominally [-1, 1]); 2-D even for mono |
| `PreparedAudio` | `samples`: `float32` `(n,)`, `sample_rate`, `source_sample_rate`, `source_n_channels`, `scale_factor` | rate equals `FingerprintConfig.sample_rate`; `max|x| = 1.0` within `1e-6`; finite |

`scale_factor` is the multiplier applied by normalisation (`1/peak`), recorded so a debugging tool can recover the original level.

## 3. Audio loading (Stage A)

### 3.1 Supported formats

| Format | libsndfile format name | Support |
|---|---|---|
| WAV | `WAV`, `WAVEX`, `RF64` | always. `WAVEX` (WAVE_FORMAT_EXTENSIBLE, common from DAWs and recorders) and `RF64` are WAV variants; they are accepted and reported as `"WAV"` |
| FLAC | `FLAC` | always |
| OGG/Vorbis | `OGG` | always |
| MP3 | `MP3` | when `soundfile.available_formats()` contains `MP3` (libsndfile ≥ 1.1.0); otherwise `UnsupportedFormatError` with an upgrade hint |

Other libsndfile formats (AIFF, CAF, …) are **not** advertised. They are rejected with `UnsupportedFormatError` even when decodable, so the supported set stays testable. The accepted set is the constant `SUPPORTED_FORMATS = frozenset({"WAV", "FLAC", "OGG", "MP3"})`. Before the check, the libsndfile names of WAV variants are normalised (`FORMAT_ALIASES = {"WAVEX": "WAV", "RF64": "WAV"}`), so `AudioMetadata.format` is always one of the four supported names; `AudioMetadata.subtype` keeps the encoding as reported. (Phase 02 finding: without the aliases, ordinary WAVE_FORMAT_EXTENSIBLE files were rejected as unsupported.)

**No FFmpeg.** The engine decodes with SoundFile only ([11](11_ARCHITECTURE_DECISIONS.md) ADR-016).

### 3.2 Format detection is by content, not extension

Observed (design-time check; soundfile 0.14.0 / libsndfile 1.2.2): a WAV file renamed `notaudio.txt` loads successfully, because libsndfile sniffs the header. Therefore:

- Format validity is decided by `soundfile.info(...).format`, **never** by the file extension.
- The extension is used only in error messages.
- A file with a misleading extension but valid supported content loads normally.

### 3.3 Algorithm

Error classification uses the **stage at which a failure occurs**, not the text of exception messages (messages are not a stable API). Observed: for a missing file, a 0-byte file, and random bytes, soundfile raises the *same* exception class (`LibsndfileError`) with different messages; hence the explicit pre-checks.

```text
load_audio(source, config) -> AudioData
  1. if source is a path:
       p = Path(source)
       if not p.is_file():                    raise AudioFileNotFoundError(p)
       size = p.stat().st_size
       if size == 0:                          raise EmptyAudioError("file is empty (0 bytes)")
       try:    fh = open(p, "rb")
       except OSError:                        raise AudioFileNotFoundError(p)   # exists but unreadable (§9)
     else:  # seekable binary file object
       fh = source; fh.seek(0, SEEK_END); size = fh.tell(); fh.seek(0)
       if size == 0:                          raise EmptyAudioError("input is empty (0 bytes)")
  2. content_sha256 = streaming SHA-256 of fh in 1 MiB chunks; fh.seek(0)
     (an OSError while reading, e.g. an I/O error or an evicted cloud file: AudioFileNotFoundError, "cannot be read")
  3. try:    info = soundfile.info(fh)
     except soundfile.LibsndfileError:        raise UnsupportedFormatError("not a recognised audio file")
  4. fmt = FORMAT_ALIASES.get(info.format, info.format)
     if fmt not in SUPPORTED_FORMATS:         raise UnsupportedFormatError(f"{info.format} is not supported")
  5. if info.frames == 0:                     raise EmptyAudioError("audio contains zero samples")
  6. duration = info.frames / info.samplerate
     if duration < config.min_duration_s:     raise AudioTooShortError(duration, minimum)
     if duration > config.max_duration_s:     raise AudioTooLongError(duration, maximum)   # BEFORE decoding
  7. fh.seek(0)
     try:    data = soundfile.read(fh, dtype="float32", always_2d=True)
     except soundfile.LibsndfileError:        raise CorruptAudioError("audio data could not be decoded")
  8. if data.shape[0] == 0:                   raise EmptyAudioError(...)
     if not np.isfinite(data).all():          raise CorruptAudioError("audio contains NaN or infinite samples")
  9. if data.shape[0] != info.frames:         log.warning("header says %d frames, decoded %d", ...)   # not an error
 10. data.flags.writeable = False
     build AudioMetadata; return AudioData(data, info.samplerate, metadata)
```

Notes:

- **Messages.** The strings in the pseudocode describe the condition; the message a user sees is always the §9 template for that exception. The pseudocode reason fills only the `{reason}` slot of `CorruptAudioError`.
- **Metadata counts** (`n_samples`, `duration_s`) come from the decoded array (step 8), which is what the caller receives; the header count is used only for the pre-decode checks of steps 5–6.
- **Duration is checked from the header before decoding** (step 6) so an over-long file is rejected without allocating its samples.
- **Silence is not checked here.** `SilentAudioError` is raised by preprocessing (§7), which computes the peak anyway.
- **Truncation.** Observed: a WAV cut to 20 kB of a 264 kB file loads without error as a *shorter* file (`info.frames` already reflects the truncation). A truncated file is therefore indistinguishable from a short file; the minimum-duration check is the only guard. This is a recorded limitation (characterisation test `T-AUD-21`), not a defect.
- A file whose content is a supported format but whose support is missing from the installed libsndfile (MP3 on libsndfile < 1.1) fails at step 3; the message adds the upgrade hint when the file starts with an MP3 sync word or `ID3` tag.
- `soundfile.read(..., dtype="float32")` converts integer PCM to `[-1, 1)` floats.
- File objects must be seekable. A non-seekable stream is a `TypeError` (programming error), not an audio error.

### 3.4 Output

`AudioData.samples` is always 2-D `(n_samples, n_channels)`, even for mono (`n_channels = 1`). The array is read-only (`writeable = False`).

## 4. Validation rules

| Rule | Condition | Exception | Where |
|---|---|---|---|
| File exists | `is_file()` | `AudioFileNotFoundError` | A.1 |
| File readable | `open(p, "rb")` succeeds | `AudioFileNotFoundError` | A.1 |
| Not empty (bytes) | `size > 0` | `EmptyAudioError` | A.1 |
| Recognised container | `soundfile.info` succeeds | `UnsupportedFormatError` | A.3 |
| Supported format | `info.format ∈ SUPPORTED_FORMATS` | `UnsupportedFormatError` | A.4 |
| Not empty (samples) | `frames > 0` | `EmptyAudioError` | A.5 |
| Minimum duration | `duration ≥ min_duration_s` (1.0 s) | `AudioTooShortError` | A.6 |
| Maximum duration | `duration ≤ max_duration_s` (600 s) | `AudioTooLongError` | A.6 |
| Decodable | `soundfile.read` succeeds | `CorruptAudioError` | A.7 |
| Finite | no NaN/Inf | `CorruptAudioError` | A.8 |
| Not silent | `max|x| ≥ min_peak_amplitude` (1e-4 ≈ −80 dBFS) | `SilentAudioError` | B (normalise) |

**Rationale for the numeric limits**

- `min_duration_s = 1.0`: the target zone is ≈ 3 s long ([05](05_FINGERPRINT_ALGORITHM.md) §6); below 1 s there are too few peaks to be meaningful. Clips between 1 s and ~2 s are *allowed* but expected to be unreliable — that is a measured result, not a rule.
- `max_duration_s = 600.0`: bounds memory (§11). Configurable for long tracks.
- `min_peak_amplitude = 1e-4`: peak-normalising a signal whose peak is at or below −80 dBFS would amplify quantisation noise by 80 dB and then fingerprint noise. Such a recording is functionally silent.

## 5. Mono conversion

```text
to_mono(x: (n, ch) float32) -> (n,) float32
  if ch == 1: return x[:, 0].copy()
  return x.mean(axis=1, dtype=float32)
```

Averaging keeps content common to the channels at full level and is the standard baseline. Out-of-phase stereo can partially cancel; this is a documented limitation, not handled in v0.1.0. Any channel count ≥ 1 is accepted.

## 6. Resampling

**Target rate:** `FingerprintConfig.sample_rate`: **8 000 Hz**, frozen in Phase 10b (EXP-01 and the joint run; [11](11_ARCHITECTURE_DECISIONS.md) ADR-005). The candidate was 11 025 Hz; the worked examples and unit tests of this document still use it (`tests/candidate_config.py`), so the table lists both targets.

```text
resample(x, source_rate, target_rate):
  if source_rate == target_rate: return x
  g = gcd(target_rate, source_rate); up = target_rate // g; down = source_rate // g
  return scipy.signal.resample_poly(x, up, down)        # default Kaiser anti-aliasing FIR, zero-phase
```

| Source rate | `up / down` to 8 000 Hz (frozen) | `up / down` to 11 025 Hz (candidate, worked examples) |
|---|---|---|
| 44 100 | 80 / 441 | 1 / 4 |
| 22 050 | 160 / 441 | 1 / 2 |
| 48 000 | 1 / 6 | 147 / 640 |
| 16 000 | 1 / 2 | 441 / 640 |
| 8 000 | none (`x` returned) | 441 / 320 |

Requirements:

- Output length is `ceil(len(x) · up / down)` — asserted in tests.
- Duration is preserved within one output sample.
- Content above the new Nyquist (target/2: 4 000 Hz at the frozen rate, 5 512.5 Hz at 11 025 Hz) is attenuated by the polyphase anti-alias filter. Test: an 8 kHz tone in 44.1 kHz audio, faded in and out over 10 ms (raised cosine), is attenuated ≥ 60 dB over the whole output (`T-PRE-08`). **Measured (Phase 03): 63.9 dB**, identical on scipy 1.18.1 and 1.11.1, and for 48 kHz input. The fade matters: a tone that starts at full level at t = 0 is not band-limited, and its first output sample alone brings the whole-signal figure to 53.7 dB. That is the onset, not aliasing; excluding the first sample gives 62.8 dB.
- Upsampling (source < target, e.g. 8 kHz → 11 025 Hz; at the frozen rate only sources below 8 kHz) is allowed. Content well inside the source band creates no measurable images: a 1 kHz tone at 8 kHz leaves −72 dB of energy above 4 kHz (tested).
- The result is cast to `float32` explicitly if the SciPy version returns another dtype. (Both tested SciPy versions return `float32` for `float32` input, so the cast is a guard only.) When the rates are equal, `resample` returns `x` itself.

**Known limitation: the filter's transition band.** SciPy's default filter (Kaiser window, β = 5, half-length `10·max(up, down)` taps) does not cut off sharply at the new Nyquist. Measured on faded tones, 44.1 kHz → 11 025 Hz:

| Input tone | 6 000 Hz | 6 500 Hz | 7 000 Hz | 7 500 Hz | 8 000 Hz | 10 000 Hz |
|---|---|---|---|---|---|---|
| Attenuation | 19.7 dB | 55.2 dB | 58.0 dB | 61.8 dB | 63.9 dB | 68.7 dB |

**At the frozen rate (measured in Phase 10b, scipy 1.18.1; 44.1 kHz and 48 kHz → 8 kHz agree within 0.6 dB):**

| Input tone | 4 100 Hz | 4 200 Hz | 4 300 Hz | 4 400 Hz | 4 500 Hz | 4 600 Hz | 4 700 Hz | 5 000 Hz | 6 000 Hz |
|---|---|---|---|---|---|---|---|---|---|
| Attenuation | 8.7 dB | 12.2 dB | 16.7 dB | 22.6 dB | 30.6 dB | 43.4 dB | 57.4 dB | 57.3 dB | 69.7 dB |
| Folds to | 3 900 Hz | 3 800 Hz | 3 700 Hz | 3 600 Hz | 3 500 Hz | 3 400 Hz | 3 300 Hz | 3 000 Hz | 2 000 Hz |

With the frozen `peak_max_hz = 3 600` (0.9 × Nyquist), folded content above 3.6 kHz is outside the peak band, but 4.4–4.6 kHz folds into 3.4–3.6 kHz at only 23–43 dB below its original level, above the −60 dB peak floor. Reference and query are resampled by the same filter, so the folding is consistent between them; it matters only when the two differ in that band (for example a phone recording). Tones in the passband lose 0.7 dB at 3 600 Hz and 2.4 dB at 3 800 Hz.
| Folds to | 5 025 Hz | 4 525 Hz | 4 025 Hz | 3 525 Hz | 3 025 Hz | 1 025 Hz |

Content between about 6.0 and 6.5 kHz folds into 4.5–5.0 kHz, the top of the peak band ([05](05_FINGERPRINT_ALGORITHM.md) §5.1), attenuated by only 20–55 dB. `peak_max_hz = 5 000` (P-10) keeps the transition band itself (5.0–5.5 kHz) out of the peak search, but not what folds below it. Upsampling has the mirror effect: for 8 kHz input, a 3.5 kHz tone leaves −30 dB of images above 4 kHz and a 3.9 kHz tone −6 dB. Both effects are deterministic and identical for references and queries, so they add a few spurious peaks rather than breaking matches. A sharper filter (an explicit `window=` argument) would need its own experiment and ADR; it is not a v0.1.0 change.

## 7. Amplitude normalisation

```text
peak = max(|x|)
if peak < config.min_peak_amplitude: raise SilentAudioError
x_norm = x / peak                      # max |x_norm| = 1.0
scale_factor = 1 / peak
```

**Why peak normalisation, and why it is not what makes the fingerprint level-independent.** Level independence comes from the *relative* thresholds downstream: the spectrogram is expressed in dB relative to its own maximum ([05](05_FINGERPRINT_ALGORITHM.md) §3.5) and the peak floor is relative to that maximum. A constant gain therefore shifts every dB value equally and changes no hash. Peak normalisation exists so that (a) floating-point ranges are consistent, (b) the silent-input check has a definite meaning, and (c) plots and diagnostics are comparable. Gain invariance is a required, tested property (`T-FP-12`).

**Known weakness.** A single loud transient (a click) lowers every other component's relative level. Alternatives (RMS or percentile normalisation) are not adopted in v0.1.0; see EXP-03 and EXP-08.

## 8. Optional filtering

| Filter | Default | Status |
|---|---|---|
| High-pass (`highpass_hz`) | `None` (off) | Experimental (EXP-08). When set: zero-phase 4th-order Butterworth high-pass via `scipy.signal.sosfiltfilt`, applied **after** resampling and **before** normalisation. SciPy computes it in `float64`; the result is cast back to `float32`. `sosfiltfilt` pads the signal at both ends and needs **more than 15 samples** (its default pad length for this design); shorter input raises `ValueError` ([07](07_API_AND_MODULE_CONTRACTS.md) §4.2). Input from `load_audio` is at least `min_duration_s` long and never this short. Measured: with a 100 Hz cut-off a 20 Hz tone loses 112 dB and a 1 kHz tone 0.0002 dB. |
| DC removal | off | Not needed: the peak search excludes bins below `peak_min_hz` (50 Hz). |
| Band-pass emulating a phone/speaker | **evaluation only** (`evaluation.augment`) | Used to *test* robustness; never part of the engine. |

Filtering "should be evaluated rather than applied blindly" (project blueprint): it stays off unless EXP-08 shows a measured benefit and an ADR enables it.

## 9. Error handling

| Exception | Condition | Message template |
|---|---|---|
| `AudioFileNotFoundError` | path missing or not a regular file | `Audio file not found: {name}` |
| `AudioFileNotFoundError` | file exists but cannot be opened (e.g. permission denied) | `Audio file cannot be read: {name}.` |
| `EmptyAudioError` | 0 bytes, or 0 decoded samples | `{name} is empty (no audio samples).` |
| `UnsupportedFormatError` | not recognised, or format ∉ supported set | `{name} is not a supported audio file. Supported formats: WAV, FLAC, OGG, MP3.` (+ `MP3 decoding needs libsndfile ≥ 1.1; upgrade soundfile.` when applicable) |
| `CorruptAudioError` | decode failure, NaN/Inf | `{name} could not be decoded: {reason}.` |
| `AudioTooShortError` | duration < min | `{name} is {d:.2f} s long; at least {min:.1f} s is required.` |
| `AudioTooLongError` | duration > max | `{name} is {d:.1f} s long; the maximum is {max:.0f} s.` |
| `SilentAudioError` | peak < min amplitude | `{name} is silent (peak level below {threshold} dBFS).` |

All inherit `AudioError` → `SonicFingerprintError`. `{name}` is the file **name**, not the full path. Exceptions keep the original library exception as `__cause__`. Stage B has no file name; it uses `AudioMetadata.source_name`. `{threshold}` is `20·log10(min_peak_amplitude)` rounded to whole dB and written with a Unicode minus sign, so the default `1e-4` gives `−80` and `1e-3` gives `−60`. The figure follows the configuration, so the message stays true if the threshold changes.

## 10. Configuration

`AudioConfig` (Stage A and the silence rule):

| Field | Default | Meaning |
|---|---|---|
| `min_duration_s` | `1.0` | Shortest accepted audio |
| `max_duration_s` | `600.0` | Longest accepted audio |
| `min_peak_amplitude` | `1e-4` | Below this peak, audio is "silent" |

`FingerprintConfig` fields used by Stage B: `sample_rate` (8 000; candidate 11 025), `highpass_hz` (100.0; candidate `None`). Rationale and measurements: [05](05_FINGERPRINT_ALGORITHM.md) §12 (P-01, P-19) and [05](05_FINGERPRINT_ALGORITHM.md) §12.1.

## 11. Memory and performance

For the maximum accepted input (600 s, stereo, 44.1 kHz), float32:

| Array | Size |
|---|---|
| Decoded stereo | 600 × 44 100 × 2 × 4 B ≈ **212 MB** |
| Mono (same rate) | ≈ 106 MB |
| Resampled to 8 000 Hz (frozen) | ≈ **19 MB** (11 025 Hz: ≈ 26 MB) |
| Magnitude spectrogram (frozen hop 128: 37 493 frames × 513 bins, float32) | ≈ **77 MB** (candidate hop 256 at 11 025 Hz: 25 836 frames, ≈ 53 MB) |

Rules: free (`del`) the full-rate arrays as soon as the resampled signal exists; do not keep both stereo and mono copies alive; compute the STFT in blocks ([05](05_FINGERPRINT_ALGORITHM.md) §3.4). Peak resident memory for a 10-minute file should stay below ~1 GiB (NFR-03); Phase 12 measures it.

Performance: loading is I/O- and decode-bound; resampling is O(n·taps); neither is expected to dominate the pipeline. Profile before optimising (NFR-02; [10](10_CODING_STANDARDS.md) §8).

## 12. Examples and test vectors

All test audio is generated in code ([08](08_TESTING_AND_EVALUATION.md) §6) — no audio files are committed for unit tests.

| Vector | Construction | Expected |
|---|---|---|
| Mono 1 kHz tone | 3 s, 44 100 Hz, amplitude 0.5, WAV PCM_16 | `samples.shape == (132300, 1)`, `sample_rate == 44100`, `duration_s == 3.0` |
| Stereo, left 1 kHz, right 2 kHz | 3 s, 44 100 Hz | `shape == (132300, 2)`; mono = mean; spectrum shows both tones at half amplitude |
| 44.1 kHz → 11 025 Hz (worked rate) | the mono tone | length `33075`; dominant frequency 1 000 Hz ± 1 bin |
| 48 kHz → 11 025 Hz (worked rate) | 3 s tone (144 000 samples) | length `ceil(144000·147/640) = 33075` |
| Gain | tone × 0.1 and tone × 1.0 | identical `PreparedAudio.samples` within 1e-6 |
| Silence | 3 s zeros | `SilentAudioError` |
| 0.5 s audio | tone | `AudioTooShortError` |
| 20 bytes of random data | `os.urandom(20)` | `UnsupportedFormatError` |
| Empty file | 0 bytes | `EmptyAudioError` |
| WAV named `.txt` | | loads (content sniffing) |
