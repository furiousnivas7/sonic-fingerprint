# 05 — Fingerprint Algorithm Specification

| | |
|---|---|
| **Document ID** | SF-05 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze |
| **Last updated** | 2026-12-24 |
| **Depends on** | [01](01_PROJECT_REQUIREMENTS.md), [04](04_AUDIO_PROCESSING_SPEC.md) |
| **Defines** | STFT, peak detection, landmark pairing, hash encoding, offset-voting matching, decision rule, parameter register, experiment plan |
| **Delivered in** | Phases 04 (STFT), 05 (peaks), 06 (landmarks, hashes), 08 (matching), 09 (decision), 10 (experiments) |

> **How to read this document.** The *algorithm* (what is computed) is **normative**: implement it as written. The *numeric parameter values* in §12 are **candidates**: each has a rationale, a risk, and an experiment (§13) that will confirm or change it. Do not tune a parameter by feel, and do not change a default without closing its experiment and recording an ADR ([11](11_ARCHITECTURE_DECISIONS.md)).

---

## 1. Conventions and notation

| Symbol | Meaning | Frozen value [candidate] |
|---|---|---|
| `fs` | sample rate after preprocessing (Hz) | 8 000 [11 025] |
| `N` | FFT / window length (`n_fft`) | 1 024 [1 024] |
| `H` | hop length (`hop_length`) | 128 [256] |
| `L` | number of samples in the signal | — |
| `K` | number of STFT frames | `1 + ⌊(L−N)/H⌋` |
| `B` | number of frequency bins | `N/2 + 1 = 513` |
| `k` | frame index, `0 ≤ k < K` | — |
| `b` | bin index, `0 ≤ b < B` | — |
| `S[b,k]` | log-magnitude spectrogram, dB relative to its maximum | `≤ 0` |

Derived for the frozen values (Phase 10b, §12.1): bin width `fs/N = 7.8125 Hz`; window length `N/fs = 128 ms`; hop `H/fs = 16 ms`; frame rate `fs/H = 62.5 frames/s`. For the candidate values, on which the worked examples of this document are built: 10.767 Hz, 92.88 ms, 23.22 ms, 43.07 frames/s.

**Time is an integer.** Everywhere in storage and matching, time is a **frame index** `k`; conversions to seconds are display-only: frame *start* time `kH/fs`, frame *centre* time `(kH + N/2)/fs`. Offsets between a query and a reference are differences of frame indices, so the constant `N/2` cancels and start-based time is used. (ADR-007.)

**Arrays are `(bins, frames)`** for spectrograms, i.e. `S[b, k]`.

## 2. Pipeline overview

```
 PreparedAudio ──§3──► Spectrogram S[b,k] (dB re max)
                          │
                          ├──§5──► PeakSet {(k_i, b_i, S_i)}            sparse constellation
                          │
                          └──§6──► landmarks (anchor_i → target_j)
                                      │
                                      └──§7──► hash_i = pack(f1, f2, Δk), with anchor frame k_i
                                                   │
                                                   └──§8──► Fingerprint {(hash, anchor_frame)}
 §9 matching: Fingerprint(query) ⨝ index(reference) → offsets → vote → §10 decision
```

## 3. Spectrogram (Phase 04)

### 3.1 Discrete Fourier Transform

For a length-`N` sequence `x[n]`:

$$X[b] = \sum_{n=0}^{N-1} x[n]\,e^{-j 2\pi b n / N}, \qquad b = 0,\dots,N-1.$$

For real `x`, `X[N−b] = conj(X[b])`, so only `b = 0 … N/2` is kept (`numpy.fft.rfft`). Bin `b` corresponds to frequency `f_b = b·fs/N`.

### 3.2 Short-Time Fourier Transform

$$X_k[b] = \sum_{n=0}^{N-1} w[n]\,x[kH + n]\,e^{-j 2\pi b n / N}, \qquad k = 0,\dots,K-1.$$

- Frames are taken at sample positions `kH`. **No padding**: only complete frames are used, so `K = 1 + ⌊(L − N)/H⌋` and the trailing `< H` samples that do not complete a frame are dropped.
- If `L < N` the function raises `SignalTooShortError` with the message `signal has {L} samples; one STFT frame needs n_fft = {N}.` (Cannot occur for validated audio: the minimum duration of 1 s is 11 025 samples.)

### 3.3 Window

Periodic Hann window:

$$w[n] = \tfrac12\left(1 - \cos\frac{2\pi n}{N}\right), \qquad n = 0,\dots,N-1$$

(`scipy.signal.get_window("hann", N, fftbins=True)`). The Hann window has a main lobe four bins wide (±2 bins) and a first sidelobe ≈ 31 dB below the peak, so one spectral line produces one clear maximum. **No amplitude normalisation** of `|X|` is applied: all later thresholds are relative (§3.5), so any constant scale cancels.

**Oracle for tests.** `scipy.signal.stft(x, fs, window="hann", nperseg=N, noverlap=N−H, nfft=N, detrend=False, return_onesided=True, boundary=None, padded=False, scaling="spectrum")` divides by `Σw`; hence `|X_ours| ≈ |X_scipy|·Σw`. The test asserts this to a relative tolerance of `1e-4` (float32 storage) and **the implementer must confirm the constant empirically** against the installed SciPy rather than trusting this sentence. A second test compares one frame against a naive `O(N²)` evaluation of §3.1.

*Confirmed (Phase 04, scipy 1.18.1 and 1.11.1):* `Σw = 512` for `N = 1024`, and `|X_ours| / (|X_scipy|·Σw)` lies within 4·10⁻⁵ of 1 on every cell above 10⁻³ of the maximum. SciPy computes in `complex64` for `float32` input, so on a pure tone most cells are near-zero rounding noise where a relative tolerance alone fails (200 265 of 219 051 cells). The test therefore uses `rtol = 1e-4` **plus** `atol = 1e-6 · max|X|`. The naive DFT agrees within 4.7·10⁻⁷ against a peak of 10.1.

### 3.4 Block-wise computation (memory bound)

Never materialise all windowed frames at once. Process `FRAMES_PER_BLOCK = 2048` frames at a time:

```python
def compute_magnitude(x, n_fft, hop, window):               # x: 1-D float32
    K = 1 + (len(x) - n_fft) // hop
    mag = np.empty((n_fft // 2 + 1, K), dtype=np.float32)
    view = sliding_window_view(x, n_fft)[::hop]               # (K', n_fft) strided view, no copy
    for k0 in range(0, K, FRAMES_PER_BLOCK):
        blk = view[k0:min(k0 + FRAMES_PER_BLOCK, K)] * window  # float64 (window is float64), (block, n_fft)
        mag[:, k0:k0 + len(blk)] = np.abs(np.fft.rfft(blk, axis=1)).T
    return mag
```

Each frame is independent, so the result must be **bit-identical for any block size** (test `T-STFT-09`). `FRAMES_PER_BLOCK` is a constant, not a fingerprint parameter.

**Precision: compute in `float64`, store `float32`.** The windowed frames and the FFT are `float64`/`complex128`; only the magnitude is stored as `float32`. This makes the stored values independent of the NumPy version: NumPy 1.x upcasts a `float32` FFT input to `complex128`, while NumPy 2.x computes it in `complex64`. Measured (Phase 04): with `float64` maths the magnitudes, and `compute_spectrogram` output, are bit-identical on NumPy 2.5.5 and 1.26.0 (0 of 660 744 cells differ for 30 s); with `float32` maths 39 % of cells differ. The cost is about 34 MB of temporaries per 2 048-frame block. The magnitude of a 600 s input (25 836 frames) takes about 0.1 s on the development machine.

### 3.5 Log magnitude, relative to the maximum

$$S[b,k] = 20\log_{10}\!\big(|X_k[b]| + \varepsilon\big) \;-\; \max_{b',k'} 20\log_{10}\!\big(|X_{k'}[b']| + \varepsilon\big), \qquad \varepsilon = 10^{-10}.$$

- `max S = 0` exactly (one cell is the reference); every other cell is `< 0` dB or equal.
- **Gain invariance:** multiplying the signal by `g > 0` multiplies every `|X|` by `g`; away from `ε` this adds `20 log10 g` to every term and the subtracted maximum cancels it. Therefore `S` — and everything derived from it — is unchanged. This is a required property (`T-STFT-10`, `T-FP-12`).
- `S` is computed in `float64` and stored as `float32`; the subtraction happens before the cast, so the maximum is still exactly `0.0`.
- **Testing gain invariance.** A power-of-two gain scales `float32` samples exactly, and every cell then agrees within 10⁻⁵ dB. Any other gain re-rounds every input sample; that rounding noise lies about 144 dB below the signal and moves only the deepest cells (measured: none above −71.9 dB, at most 1.2·10⁻³ dB). `T-STFT-10` therefore checks power-of-two gains on every cell, and other gains on cells within 60 dB of the maximum, which is 10 dB below the peak floor (P-08).

### 3.6 Time–frequency resolution (why 1024 / 256)

An STFT cannot be sharp in both time and frequency: halving the window halves frequency resolution and doubles time resolution.

| `N` | window (ms) | bin width (Hz) | `H = N/4` (ms) | Notes |
|---|---|---|---|---|
| 512 | 46.4 | 21.5 | 11.6 | Sharper in time; neighbouring harmonics blur together. |
| **1 024** | **92.9** | **10.8** | **23.2** | **Candidate** (at 11 025 Hz). At the frozen 8 000 Hz with `H = N/8`: 128 ms window, 7.8 Hz bins, 16 ms hop. |
| 2 048 | 185.8 | 5.4 | 46.4 | Sharper in frequency; blurs note onsets. |

Two sinusoids closer than about the main-lobe width (4 bins ≈ 43 Hz for the candidate) cannot be resolved as separate maxima. Fingerprinting needs *stable, repeatable* maxima rather than precise pitch, which is why moderate resolution is acceptable. Alternatives are examined in EXP-02.

## 4. Time conventions and frame alignment

A query clip generally starts at an arbitrary *sample*, not at a multiple of `H`. Relative to the reference's frame grid the query's grid is shifted by a sub-hop amount `δ ∈ [0, H)` samples. Consequences the design accepts and tests:

1. Peaks may land one frame earlier or later, and the frame difference `Δk` of a landmark may differ by ±1 from the reference → some hashes will not match even for a perfect copy. This is expected loss, not a bug.
2. The **offset tolerance** (§9, `offset_tolerance_frames = 1`) groups matches whose offsets differ by one frame.
3. For a shift of exactly `m·H` samples the frame grids coincide and, away from the clip edges, landmarks must be identical shifted by `m` frames (property test `T-FP-13`: ≥ 95 % interior agreement, provisional; the design-time prototype measured 100 %, Appendix A).

## 5. Peak detection (Phase 05)

### 5.1 Definition

Let `S` be the spectrogram, `b_min = ⌈peak_min_hz·N/fs⌉`, `b_max = ⌊peak_max_hz·N/fs⌋` (frozen: 7 and 460; candidate: 5 and 464), and `S' = S[b_min … b_max, :]` — the band is **cropped first**, so out-of-band energy (rumble, the anti-alias transition region) cannot suppress in-band peaks.

Let `p = peak_neighborhood_bins`, `q = peak_neighborhood_frames` (both **odd**). Define the neighbourhood-maximum

$$M[b,k] = \max_{|b'-b|\le \lfloor p/2\rfloor,\ |k'-k|\le \lfloor q/2\rfloor} S'[b',k'], \quad \text{(cells outside } S' \text{ count as } -\infty\text{)}.$$

A cell `(b,k)` of `S'` is a **peak** iff

$$S'[b,k] = M[b,k] \quad\text{and}\quad S'[b,k] > \texttt{peak\_floor\_db}.$$

Bin indices are shifted back by `b_min` so peaks refer to the full spectrogram's bins. Treating outside-the-array as `−∞` means peaks at the clip edges are not penalised (`scipy.ndimage.maximum_filter(S', size=(p, q), mode="constant", cval=-inf)`).

Why local maxima over a *large* neighbourhood: a local maximum of a rectangle `p×q` is the loudest thing in a region of about 226 Hz × 0.95 s. Requiring this selects spectral landmarks that dominate their surroundings and are therefore most likely to survive noise, compression, and loudspeaker colouration; it also bounds density (§5.3).

### 5.2 Plateaus (ties)

`S' == M` is true for *every* cell of an exactly flat region. Ties are **accepted**: all tied cells are peaks. In real audio exact float ties are vanishingly rare; the pathological case (a perfectly flat spectrogram) is bounded by the density cap (§5.3) and is covered by test `T-PK-07`.

*Measured (Phase 05):* steady synthetic tones **do** tie. The bin of a 3 s, 1 kHz sine takes only 2 distinct `float32` values over its 126 frames, so all 41 of its peaks equal another cell of their neighbourhood. The synthetic songs of [08](08_TESTING_AND_EVALUATION.md) §6.6 (30 s) and seeded white noise give no tied peaks. Phase 06 should expect repeated landmarks along steady tones.

### 5.3 Density control

Three independent controls, applied in this order:

1. **Neighbourhood size** `(p, q)` — structural upper bound on density. For an i.i.d. random field the expected fraction of local maxima is `1/(p·q)`; for the candidate (`21 × 41`) and the cropped band (460 bins × 43.07 frames/s) that is ≈ **23 peaks/s** — an upper-bound *estimate* for noise-like fields; music-like material is smoother. Density depends on the material: synthetic audio gave ≈ 17/s with the Appendix A prototype's generator and 8.7/s with `make_song` (measured below).
2. **Floor** `peak_floor_db` — discards peaks more than 50 dB below the loudest cell.
3. **Hard cap** `max_peaks_per_second` — within each 1-second block, `block(k) = (k·H) // fs` (integer arithmetic), keep the `max_peaks_per_second` peaks with the largest `S`; ties broken by smaller `(k, b)`.

The cap is a safety bound that should rarely bind; EXP-03 reports how often it does. **Known risk:** when it binds, the kept set depends on where 1-second blocks fall, and a query's blocks are misaligned with the reference's, so near-cap content can fingerprint differently.

*Measured (Phase 05, `experiments/peak_density_report.py`; **synthetic audio only**, not evidence about music and not EXP-03).* Five `make_song` seeds × 30 s, one control varied at a time, the others at their candidates:

| Control | Values | Peaks/s | Blocks where the cap bound (of 150) |
|---|---|---|---|
| Neighbourhood `p × q` | 11 × 21 / **21 × 41** / 31 × 61 | 13.9 / **8.7** / 5.6 | 0 / 0 / 0 |
| Floor | −30 / **−50** / −70 dB | 8.5 / **8.7** / 18.3 | 0 / 0 / 1 |
| Cap | 10 / **25** / 50 per s | 8.3 / **8.7** / 8.7 | 34 / 0 / 0 |

Seeded white noise (60 s, uncapped) gives 23.39 peaks/s, 1.02 × the `1/(p·q)` estimate above (`T-PK-09`).

### 5.4 Ordering and tie-breaking (determinism)

Determinism (NFR-01) requires that **no output depends on hash-table or set iteration order**:

| Where | Rule |
|---|---|
| `PeakSet` | sorted lexicographically by `(frame, bin)`; `(frame, bin)` unique |
| Density cap | rank by `(−S, frame, bin)` |
| Landmark targets | taken in `PeakSet` order (§6) |
| `Fingerprint` | sorted by `(anchor_frame, hash)`; duplicate `(anchor_frame, hash)` pairs removed |
| Candidate songs | sorted by `(−votes, song_id)` |
| Offset-window ties | smallest window start; mode ties → smallest offset |
| Randomness | none in the engine; evaluation uses `numpy.random.default_rng(seed)` |

### 5.5 Reference implementation (pseudocode, NumPy)

```python
def detect_peaks(S, cfg):                       # S: float32 (B, K), max == 0
    sub = S[cfg.min_bin : cfg.max_bin + 1]       # crop band first
    M = maximum_filter(sub, size=(cfg.peak_neighborhood_bins, cfg.peak_neighborhood_frames),
                       mode="constant", cval=-np.inf)
    b, k = np.nonzero((sub == M) & (sub > cfg.peak_floor_db))
    b += cfg.min_bin
    mag = S[b, k]
    o = np.lexsort((b, k)); b, k, mag = b[o], k[o], mag[o]          # sort by (frame, bin)
    block = (k.astype(np.int64) * cfg.hop_length) // cfg.sample_rate
    keep = np.zeros(len(k), bool)
    for blk in np.unique(block):
        idx = np.flatnonzero(block == blk)
        top = idx[np.lexsort((b[idx], k[idx], -mag[idx]))[: cfg.max_peaks_per_second]]
        keep[top] = True
    return PeakSet(frames=k[keep], bins=b[keep], magnitudes_db=mag[keep])
```

(The per-block loop is acceptable: one iteration per second of audio. Optimise only after profiling.)

**Implementation notes (Phase 05).**

- With no in-band cell above the floor the result is an empty `PeakSet` with the stated dtypes (`int32`, `int32`, `float32`).
- *Gain.* Scaling the input leaves `frames` and `bins` identical and moves `magnitudes_db` by at most 10⁻⁴ dB (`T-PK-10`). Peaks lie above the floor, so only the `float32` re-rounding of §3.5 reaches them (prototype: at most 3.8·10⁻⁶ dB for gains 0.1, 3, and 0.501).
- *Versions.* The `PeakSet`s of fixed synthetic inputs (two 30 s songs, 20 s of noise) are bit-identical under numpy 1.26.0 / scipy 1.11.1 and numpy 2.5.5 / scipy 1.18.1.
- *Cost.* A 600 s synthetic song (25 836 frames, 5 074 peaks): `detect_peaks` 220 ms, of which `maximum_filter` 188 ms (best of 5, Apple-silicon laptop, numpy 2.5.5 / scipy 1.18.1). Not a bottleneck; no optimisation.

## 6. Landmark pairing (Phase 06)

### 6.1 Definition

Every peak `a = (k_a, b_a)` is an **anchor**. Its **target zone** is the set of peaks `t = (k_t, b_t)` with

$$\texttt{target\_dt\_min\_frames} \le k_t - k_a \le \texttt{target\_dt\_max\_frames}.$$

(There is no frequency restriction in v0.1.0; EXP-04 may add one.) Because `PeakSet` is sorted by frame, the zone is a **contiguous index range** `[lo, hi]` found by binary search. The landmark targets are the **first `fan_out` peaks of that range** in `PeakSet` order, i.e. the earliest in time (ties: lower bin).

*Why the earliest targets:* deterministic; independent of peak strength (which varies with noise); and robust to clip truncation, because the peaks closest after the anchor are the ones least likely to fall beyond the clip end.

Each anchor therefore yields at most `fan_out` landmarks, so `#landmarks ≤ fan_out · #peaks`. Anchors near the end of the audio have fewer or no targets.

### 6.2 Reference implementation

```python
def generate_landmarks(peaks, cfg):
    k, b = peaks.frames, peaks.bins                       # sorted by (frame, bin)
    lo = np.searchsorted(k, k + cfg.target_dt_min_frames, side="left")
    hi = np.searchsorted(k, k + cfg.target_dt_max_frames, side="right")
    hashes, frames = [], []
    for i in range(len(k)):
        for j in range(lo[i], min(hi[i], lo[i] + cfg.fan_out)):
            hashes.append(pack_hash(b[i], b[j], k[j] - k[i], cfg))
            frames.append(k[i])
    # canonical order, de-duplicate
    return unique_sorted_pairs(frames, hashes)            # by (anchor_frame, hash)
```

(Vectorise after profiling; the loop is the specification of behaviour, not a performance requirement.)

**Implementation notes (Phase 06).**

- *Vectorised form.* `generate_landmarks` gathers the `j`-th target of every anchor at once, for `j = 0 … fan_out − 1` (target index `lo + j`, kept where `lo + j < hi`, with `hi` from `side="right"` as in the loop), then sorts by `(anchor_frame, hash)` and drops repeated pairs. Its output equals the loop above exactly; the tests compare it against a plain-Python copy of the loop for several songs, zones, fan-outs, and quantisation steps.
- *Cost.* A 600 s synthetic song (5 074 peaks → 25 348 landmarks): 2.9 ms, against 21 ms for the loop (best of 5, Apple-silicon laptop, numpy 2.5.5). Not a bottleneck.
- *Density (synthetic songs, `make_song`, default parameters).* 42.8 landmarks/s and 4.92 landmarks per peak (five seeds × 30 s); the bound is `fan_out = 5` per peak. This is about half the 84.3/s of Appendix A, whose generator gave twice as many peaks. Real music is measured in Phase 10.
- *Steady tones repeat hashes.* A steady 1 kHz tone (3 s) gives 46 peaks and 215 landmarks but only 11 distinct hashes, because the same `(f1, f2, Δ)` recurs along a sustained partial. Tonal music will therefore lengthen some posting lists (§7.4, OD-04).
- *Duplicates.* With the candidate quantisation of 1 a duplicate `(anchor_frame, hash)` pair cannot occur (peaks are unique by `(frame, bin)`); with coarser quantisation, two anchors in one frame whose bins quantise alike can produce one, and it is kept once.

## 7. Hash encoding (Phase 06)

### 7.1 Fields and quantisation

For a landmark with anchor bin `b1`, target bin `b2`, and frame difference `Δk = k_t − k_a`:

$$f_1 = \lfloor b_1/\texttt{freq\_quant\_bins}\rfloor,\quad f_2 = \lfloor b_2/\texttt{freq\_quant\_bins}\rfloor,\quad \Delta = \lfloor \Delta k/\texttt{dt\_quant\_frames}\rfloor.$$

Candidate quantisation is **none** (`freq_quant_bins = dt_quant_frames = 1`): the hash resolves the STFT's native bin and frame grid. Coarser quantisation trades *specificity* for *tolerance to jitter*; EXP-05 decides.

### 7.2 Bit layout (candidate: `freq_bits = 9`, `dt_bits = 7` ⇒ 25 bits)

| Bits | 24 … 16 | 15 … 7 | 6 … 0 |
|---|---|---|---|
| Field | `f1` (9 bits) | `f2` (9 bits) | `Δ` (7 bits) |
| Range | 0 … 511 | 0 … 511 | 0 … 127 |

$$h = (f_1 \ll (F + D)) \;|\; (f_2 \ll D) \;|\; \Delta, \qquad F = \texttt{freq\_bits},\ D = \texttt{dt\_bits}.$$

`unpack_hash(h)` inverts this exactly: `f1 = h >> (F+D)`, `f2 = (h >> D) & (2^F − 1)`, `Δ = h & (2^D − 1)`.

**Constraints (validated in `FingerprintConfig.__post_init__`):**

- `2F + D ≤ 31`, so every hash is a non-negative value `< 2^31` (fits SQLite's compact integer encoding and a signed 32-bit integer).
- `⌊max_bin / freq_quant_bins⌋ < 2^F` and `⌊target_dt_max_frames / dt_quant_frames⌋ < 2^D`.
- `pack_hash` raises `FingerprintError` if a field is out of range (never silently truncates).

### 7.3 Worked example

Anchor at bin 93 (≈ 1 001 Hz), target at bin 186 (≈ 2 003 Hz), 17 frames later (≈ 0.395 s):

`h = (93 ≪ 16) | (186 ≪ 7) | 17 = 6 094 848 + 23 808 + 17 =` **6 118 673** (`0x5D5D11`). `unpack_hash(6118673) = (93, 186, 17)`.

### 7.4 Collisions — what the word means here

The packing is **injective** (a bijection between `(f1, f2, Δ)` triples in range and integers `< 2^25`), so there are no cryptographic-style hash collisions. Two *different* things are meaningfully "collisions":

1. **Quantisation merging** — distinct landmarks that quantise to the same triple. With no quantisation (candidate) this cannot happen.
2. **Coincidental sharing** — landmarks from *unrelated* audio that share a triple. This is what creates false hits. It is unavoidable: there are only `2^25 ≈ 33.5 M` triples, many far more probable than others (low frequencies dominate music).

"Hash collisions are measured" (Phase 06 acceptance) therefore means measuring **posting-list statistics** on a real library: distinct hashes, mean/p99/max rows per hash, share of hashes occurring in ≥ 2 songs, and the mean number of *false* hits per query hash. Definitions in [08](08_TESTING_AND_EVALUATION.md) §4.3.

**Measured in Phase 06 on synthetic songs** (`experiments/hash_stats_report.py`; synthetic audio only, not evidence about real music):

| Measurement | Result |
|---|---|
| 100 songs × 40 s (seeds 1000–1099): rows, distinct hashes | 169 826 rows, 100 964 distinct |
| Rows per hash: mean, p50, p99, max | 1.68, 1, 6, 45 |
| Distinct hashes found in ≥ 2 songs | 37.6 % |
| Largest hash | 30 443 905 (< 2²⁵) |
| Shared-hash fraction between two different songs (20 songs × 30 s, 380 ordered pairs; distinct hashes of A also in B ÷ distinct hashes of A) | mean 1.13 %, p95 1.99 %, max 3.08 % |

The sharing comes mostly from `make_song`'s semitone pitch grid: a probe that drew pitches continuously, otherwise identical, gave a mean of 0.07 % and a maximum of 0.51 %. Test T-FP-14's bound (mean < 2 %, every pair < 5 %) is set from this measurement; the 1 % first proposed was below what the generator produces. The query-based statistics (false hits per query hash) need matching and are measured from Phase 08 on.

### 7.5 Why not a cryptographic hash?

A packed integer is smaller, faster to index, reversible (the explorer can draw landmarks from hashes), and its meaning is inspectable. A cryptographic digest would destroy that structure, give no benefit (we need equality, not secrecy), and cost space. (ADR-006.)

## 8. The `Fingerprint` object (Phase 06)

| Field | Type | Meaning |
|---|---|---|
| `hashes` | `uint32[n]` | packed hashes |
| `anchor_frames` | `int32[n]` | anchor frame index of each landmark |
| `n_peaks` | `int` | peaks the landmarks were built from |
| `duration_s` | `float` | duration of the fingerprinted audio |
| `config_id` | `str` | `FingerprintConfig.config_id` that produced it |

Invariants: equal lengths; sorted and unique by `(anchor_frame, hash)`; every hash `< 2^31`; `anchor_frames ≥ 0`.

**Serialisation** (`to_bytes` / `from_bytes`): an uncompressed `numpy.savez` archive (no pickle) with entries `format_version` (=1), `hashes`, `anchor_frames`, `n_peaks`, `duration_s`, `config_id`. Round trip is bit-exact. An unknown `format_version` or missing entry raises `SerializationError`.

**Implementation notes (Phase 06).**

- *Entries.* `format_version` and `n_peaks` are 0-d `int64`, `duration_s` 0-d `float64`, `config_id` a 0-d Unicode string, `hashes` 1-d `uint32`, `anchor_frames` 1-d `int32`. No entry is an object array, so nothing needs pickle; `numpy.savez` gets no `allow_pickle` argument (numpy 1.26 would store it as an extra entry).
- *Reading.* `from_bytes` loads with `numpy.load(allow_pickle=False)` and raises `SerializationError` (message prefix `not a valid serialised fingerprint:`) for: bytes that are not a `.npz` archive (including a bare `.npy` array and truncated data); a missing **or extra** entry; an unknown version; an entry of another dtype kind, shape, or (for the two arrays) exact dtype; unequal lengths; landmarks not sorted and unique by `(anchor_frame, hash)`; a hash ≥ 2³¹; a negative anchor frame; a negative `n_peaks`; a non-finite or negative `duration_s`. A pickled (object) entry is refused without being unpickled. Returned arrays are read-only.
- *Bytes are not stable across calls.* `numpy.savez` stamps each zip entry with the time of writing, so two serialisations of one fingerprint can differ in bytes; they decode to identical fields. "Bit-exact" refers to the decoded fields, which is all that storage and matching rely on.
- *Size.* 8 bytes per landmark plus a fixed ≈ 1.6 kB of archive overhead (measured: 1 620 bytes for an empty fingerprint); about 9 bytes per landmark for a 40 s synthetic song.

## 9. Matching (Phase 08)

### 9.1 Idea

If a clip really is an excerpt of song `s`, then for every landmark that both fingerprints contain, the reference anchor frame equals the query anchor frame plus a **constant**:

$$\delta = t_{\text{ref}} - t_{\text{query}} = \text{(frame in the reference at which the query starts)}.$$

Coincidental hash matches have scattered offsets; true matches pile up on one. Counting the pile-up is the vote.

### 9.2 Algorithm

Input: query fingerprint with landmarks `(h_i, t_i)`, `i = 0 … n−1`, and a `HashIndex`.

1. **Lookup.** `U = unique(h_i)`; `hits = index.lookup(U)` → arrays `(hash, song_id, ref_frame)` **sorted by hash**.
2. **Pair.** For each query landmark `i`, all hits with `hash == h_i` give pairs `(song_id, δ = ref_frame − t_i, i)`. Vectorised with `searchsorted` (left/right) on the sorted hit hashes and `repeat`.
3. **Vote per song.** For song `s` with offsets `δ_1 ≤ δ_2 ≤ … ≤ δ_m` (sorted) and window width `W = 2·offset_tolerance_frames + 1`:
   - for each `j`, `count_j = #{ δ_u : δ_j ≤ δ_u ≤ δ_j + W − 1 }`;
   - `votes_s = max_j count_j`, attained first at `j*` (ties → smallest `δ_j`, i.e. smallest window start);
   - `offset_s` = the **mode** of the offsets inside that window (ties → smallest offset);
   - `unique_landmarks_s` = number of *distinct query landmarks `i`* inside the window (diagnostic: a single landmark can pair with several reference rows).
4. **Rank** songs by `(−votes_s, song_id)`; keep `top_k`.
5. **Decide** (§10).

```python
def vote(offsets, qidx, w):                       # offsets, qidx: int arrays for ONE song
    order = np.argsort(offsets, kind="stable")
    o, q = offsets[order], qidx[order]
    width = 2 * w + 1
    cnt = np.searchsorted(o, o + width - 1, side="right") - np.arange(len(o))
    j = int(np.argmax(cnt))                       # first maximum -> smallest window start
    win_o, win_q = o[j : j + cnt[j]], q[j : j + cnt[j]]
    vals, c = np.unique(win_o, return_counts=True)
    return int(cnt[j]), int(vals[np.argmax(c)]), len(np.unique(win_q))
```

### 9.3 Interpretation of the offset

`offset_s` is in frames; `offset_seconds = offset_s · H / fs`. It is the position in the reference at which the **start of the query** corresponds. It may be slightly negative (the query contains material before the reference's start). Accuracy: with `offset_tolerance_frames = 1` the estimate is expected within ±1 frame (≈ 23 ms) of the true start; Appendix A measured |error| < 0.6 frame on synthetic audio.

### 9.4 Complexity

Lookup is `O(|U| log R)` with the index (`R` = total rows). Pairing and voting are `O(M log M)` where `M` is the number of `(query hash, reference row)` pairs — dominated by popular hashes. A **linear scan** instead costs `O(R)` per query regardless of `|U|`; that contrast is benchmark EV-08 / EXP-09.

### 9.5 Properties the tests assert

- A query that is an exact excerpt of a registered song gets `offset ≈ true start` and the song at rank 1.
- Votes are never negative; `votes ≤ number of pairs for that song`; `unique_landmarks ≤ votes`.
- Result is invariant to the order of the query's landmarks.
- Results from the in-memory index and the SQLite repository are identical (parity test).
- Indexed lookup and linear scan return identical hits (parity test).

## 10. Decision and confidence (Phase 09)

### 10.1 Inputs

`v1` = votes of the top-ranked song, `v2` = votes of the second-ranked song (0 if none), `ratio = v1 / max(v2, 1)`.

### 10.2 Status rule

| Condition (evaluated top to bottom) | Status | `best` | `diagnostics.reason` |
|---|---|---|---|
| zero query landmarks | `NO_MATCH` | `None` | `insufficient_landmarks` |
| no candidate songs | `NO_MATCH` | `None` | `no_hash_hits` |
| `v1 < min_votes` | `NO_MATCH` | `None` | `below_min_votes` |
| `ratio < min_ratio` | `NO_MATCH` | `None` | `ambiguous_candidates` |
| `v1 ≥ strong_votes` | `STRONG_MATCH` | top candidate | `strong` |
| otherwise | `WEAK_MATCH` | top candidate | `weak` |

A *no-match* result still lists the ranked `candidates` for diagnostics, but `best` is `None`, and clients must not present those candidates as an identification. **Accepted** (for metrics) means `status ∈ {STRONG_MATCH, WEAK_MATCH}`.

`ambiguous_candidates` also fires when the library contains near-duplicate versions of one song (both score high). That is a documented limitation of v0.1.0 (§14).

### 10.3 Confidence score

$$\texttt{confidence\_score} = \Big(1 - \frac{v_2}{v_1}\Big)\cdot\min\!\Big(1,\ \frac{v_1}{\texttt{strong\_votes}}\Big) \in [0,1] \quad (0 \text{ if } \texttt{NO\_MATCH}).$$

It is reported on `best` only: every other candidate carries `0` (07 §8). It rises with (a) the margin over the runner-up and (b) the absolute evidence. **It is a heuristic ranking aid, not a probability.** It is not calibrated, and no document, UI label, or test may call it a probability or a percentage chance of being correct. If Phase 10 finds that empirical accuracy is a stable, monotone function of the score, the report may state *"observed accuracy by score band on the dev split"* — still not a probability — and only a validated calibration (e.g. isotonic regression checked on the held-out test split) would allow the word (ADR-010).

### 10.4 Thresholds

`min_votes = 20`, `strong_votes = 50`, `min_ratio = 2.0` — see §11 for how these were chosen, §12 (P-21…P-23) for the register, and EXP-07 for the calibration. Phase 10b calibrated them on the dev split of real music and kept them (§12.1; [11](11_ARCHITECTURE_DECISIONS.md) ADR-011); they are frozen for the test split.

## 11. Chance matches and why thresholds need data

Under a naive model (hash values uniform, offsets uniform over the reference length), the chance that ≥ 5 unrelated hash matches fall into one 3-frame window is negligible. **Real signals violate this model:** music is repetitive (loops, sustained notes, repeated riffs), hash values are far from uniform (low frequencies and common intervals dominate), and the maximum is taken over *every window of every song*. The chance tail therefore grows with library size.

Design-time evidence (Appendix A; **synthetic audio, not music**): for unknown 5 s clips against a 100-song synthetic library, the best-song vote count had median 8, 95th percentile 12, and maximum 16 (n = 80); `min_votes = 15` would have falsely accepted 3 of 80. The candidate `min_votes = 20` sits above the observed maximum. This number is **not** validated for real music and **will rise with library size**; EXP-07 measures the chance tail on real data and sets the threshold from a target false-accept rate, not from this prototype.

## 12. Parameter register

Every tunable value, in one place. "Default" is the shipped value; where Phase 10b changed it, the candidate value it replaced is given in brackets. "Rationale" is the reasoning behind the candidate; the measurements behind the frozen values are in §12.1. "Status": **Accepted** (closed by its experiment and the joint run, [11](11_ARCHITECTURE_DECISIONS.md) ADR-005), **Kept** (listed under an experiment whose value list does not vary it), **Fixed** (no experiment), or **Candidate** (experiment still open). "Fingerprint-affecting" = changes `config_id`.

| ID | Parameter | Default | Rationale | Main risk | Exp. | FP-affecting | Status |
|---|---|---|---|---|---|---|---|
| P-01 | `sample_rate` | **8 000 Hz** [11 025 Hz] | Most spectral landmarks used for identification lie below ~5 kHz; 11 025 has Nyquist 5 512 Hz and is an exact `1/4` of 44.1 kHz and `1/2` of 22.05 kHz (cheap, exact polyphase resampling); 4× less data than 44.1 kHz. | Discards > 5.5 kHz (hi-hats, sibilance); may reduce distinctiveness for some material. | EXP-01 | yes | Accepted |
| P-02 | `n_fft` | 1 024 | ≈ 93 ms window: long enough for a stable spectrum of a musical note, short enough to follow note changes; 10.8 Hz bins. | Poor resolution of low bass harmonics. | EXP-02 | yes | Accepted, unchanged |
| P-03 | `hop_length` | **128** [256] | 75 % overlap → 23 ms landmark time resolution; a sub-hop misalignment between query and reference is at most 11.6 ms. | 2× frames and compute vs 50 % overlap; adjacent frames highly correlated. | EXP-02 | yes | Accepted |
| P-04 | `window` | `"hann"` | Standard low-leakage window; one line → one maximum (§3.3). | Wider main lobe than rectangular. | — | yes | Fixed |
| P-05 | `log_epsilon` | `1e-10` | Avoids `log(0)`; ≈ −200 dB below normalised full scale, so it never affects non-silent audio. | None expected. | — | yes | Fixed |
| P-06 | `peak_neighborhood_bins` | **11** (±5 bins ≈ ±39 Hz at 7.8 Hz/bin) [21: ±10 bins ≈ ±108 Hz at 10.8 Hz/bin] | Wider than the Hann main lobe (±2 bins) so one spectral line gives one peak; narrower than the harmonic spacing of mid-register notes so harmonics can be separate peaks. | Low notes (harmonics < 108 Hz apart) are suppressed. | EXP-03 | yes | Accepted |
| P-07 | `peak_neighborhood_frames` | **21** (±10 frames ≈ ±160 ms at 16 ms/frame) [41: ±20 frames ≈ ±465 ms] | With P-06 gives an i.i.d.-field density bound ≈ 23 peaks/s; long enough that a sustained tone does not emit a peak every few frames. | Rhythmic detail finer than ~0.5 s is lost. | EXP-03 | yes | Accepted |
| P-08 | `peak_floor_db` | **-60.0** [-50.0] | Ignore anything > 50 dB below the loudest cell: below typical room/recording noise floors; relative to the maximum so gain-invariant. | Depends on the *global* max: a loud transient raises the floor for the rest of the clip; reference and query maxima differ. | EXP-03 | yes | Accepted |
| P-09 | `peak_min_hz` | 50.0 | Little music energy and poor loudspeaker/phone reproduction below 50 Hz; avoids rumble. | Loses sub-bass landmarks. | EXP-03 | yes | Kept (not varied by EXP-03) |
| P-10 | `peak_max_hz` | **3 600.0** (0.9 × Nyquist) [5 000.0] | Just below Nyquist (5 512 Hz) to exclude the anti-alias filter's transition band. | — | EXP-01 | yes | Accepted with P-01 |
| P-11 | `max_peaks_per_second` | **15** [25] | Safety cap above the expected 15–20/s; bounds database growth (≤ 25 × `fan_out` landmarks/s). | When binding, selection depends on 1-s block alignment (§5.3). | EXP-03 | yes | Accepted |
| P-12 | `fan_out` | 5 | More targets per anchor raises robustness to missing peaks but multiplies database size and false hits roughly linearly; 5 is a moderate start. | Too few → fragile under noise; too many → bloat. | EXP-04 | yes | Accepted, unchanged |
| P-13 | `target_dt_min_frames` | 1 | Excludes only same-frame pairs (Δ = 0 carries no time information). | Nearby-frame pairs are highly correlated. | EXP-04 | yes | Kept (not varied by EXP-04) |
| P-14 | `target_dt_max_frames` | 127 (≈ 2.03 s at the frozen hop; 2.95 s before) | A 5 s query then contains many anchors with a full target zone; 127 fits 7 bits. | Longer reach → more pairs/hashes; shorter → hashes more robust but less distinctive. | EXP-04 | yes | Accepted, unchanged |
| P-15 | `freq_quant_bins` | 1 | Start at native resolution; measure before coarsening. | Peak jumping ±1 bin between recordings breaks the hash. | EXP-05 | yes | Accepted, unchanged |
| P-16 | `dt_quant_frames` | **2** [1] | Same reasoning for time difference. | Sub-hop misalignment shifts Δ by ±1. | EXP-05 | yes | Accepted |
| P-17 | `freq_bits` | 9 | `max_bin` = 460 < 512 at the frozen values (464 at the candidate values). | — | — | yes | Derived; kept |
| P-18 | `dt_bits` | 7 | `target_dt_max_frames` = 127 < 128 (derived). With `dt_quant_frames = 2` the stored field is at most 63, which would fit 6 bits; 7 is kept because the bit width changes only the hash layout, not what is matched. | — | — | yes | Derived; kept |
| P-19 | `highpass_hz` | **100.0** [`None`] | Filtering is applied only if measured to help. | — | EXP-08 | yes | Accepted |
| P-20 | `offset_tolerance_frames` | **2** (window of 5 frames ≈ 80 ms at 16 ms/frame) [1: 3 frames ≈ 70 ms] | Absorbs the ±1-frame jitter of §4. | Wider windows admit more chance coincidences. | EXP-06 | no | Accepted |
| P-21 | `min_votes` | 20 | Above the chance tail seen at design time (§11). | Library-size dependent; punishes very short clips. | EXP-07 | no | Accepted, unchanged |
| P-22 | `strong_votes` | 50 | Requires clear evidence beyond the chance tail. | Arbitrary until calibrated. | EXP-07 | no | Accepted, unchanged |
| P-23 | `min_ratio` | 2.0 | Best song must clearly beat the second. | Near-duplicate songs always fail it. | EXP-07 | no | Accepted, unchanged |
| P-24 | `top_k` | 5 | Reporting only; supports the top-5 metric. | — | — | no | Fixed (reporting only) |


### 12.1 Frozen values (Phase 10b measurements)

Dev pool only: 500 library songs, 2 500 known clips per condition (clean 5 s, 5 s at 10 dB SNR white noise, clean 2 s) and 1 860 unknown clips, query seed 42; real music ([08](08_TESTING_AND_EVALUATION.md) §6, `data/manifests/tracks.csv`). Top-1 is the mean over the three conditions; rows are database rows relative to the candidate baseline (9 896 283). Every setting below had **0 / 1 860** false accepts at the candidate thresholds. The baseline gave 99.64 / 98.48 / 98.92 %, mean **99.01 %**.

| Parameter | Adopted value | Mean top-1 alone (Δ vs baseline) | Rows | Other values tried (mean top-1, rows) | Result file |
|---|---|---|---|---|---|
| P-01 `sample_rate` (+ P-10) | 8 000 Hz | 99.11 % (+0.09) | 0.74× | 22 050 Hz: 98.96 %, 1.27× | `EXP-01_dev_20270101T134217Z_fbf5e77.json` |
| P-03 `hop_length` | 128 | 99.55 % (+0.53) | 1.32× | 512: 96.60 %, 0.54×; `n_fft` 512: 98.96 %; 2 048: 98.85 % | `EXP-02_dev_20270101T165437Z_fbf5e77.json` |
| P-06/07 neighbourhood | 11 × 21 | 99.63 % (+0.61) | 1.37× | 21×21: 99.49 %, 1.32×; 31×61: 98.47 %, 0.49× | `EXP-03_dev_20270101T183459Z_fbf5e77.json` |
| P-08 `peak_floor_db` | −60 | 99.21 % (+0.20) | 1.03× | −40: 98.41 %, 0.90× | same |
| P-11 `max_peaks_per_second` | 15 | 99.09 % (+0.08) | 0.77× | 40: 99.01 %, 1.02× (at 25 the cap removed 1.8 % of rows) | same |
| P-12 `fan_out`, P-14 | unchanged (5, 127) | — | — | `fan_out` 3: 98.79 %, 0.60×; 10: 99.21 %, **2.00×**; 15: 99.28 %, **2.99×** (both over the 1.5× row limit); `dt_max` 63: 99.00 % | `EXP-04_dev_20270101T144328Z_fbf5e77.json` |
| P-15/16 quantisation | `freq` 1, `dt` 2 | 99.07 % (+0.06) | 1.00× | (2,1) 98.96 %; (4,1) 98.77 %; (2,2) 98.96 %; (4,2) 98.85 % | `EXP-05_dev_20270101T155717Z_fbf5e77.json` |
| P-20 `offset_tolerance_frames` | 2 | 99.03 % (+0.03) | — | 0: 98.91 % | `EXP-06_dev_20270101T124745Z_fbf5e77.json` |
| P-19 `highpass_hz` | 100 Hz | 99.09 % (+0.08) | 1.00× | (whitening not run) | `EXP-08_dev_20270101T130952Z_fbf5e77.json` |

**Significance.** The 95 % Wilson half-width of a mean over 7 500 clips near 99 % is about 0.22 percentage points, so by [08](08_TESTING_AND_EVALUATION.md) §4.2 only the hop (+0.53) and the neighbourhood (+0.61) are improvements on their own; the floor (+0.20) and the other adopted values are within noise individually and were adopted as part of the joint set, whose gain is not.

**Joint confirmation (§13.1).** Three candidate sets were run with the EXP-07 scenario and `--config` (configuration files in `experiments/configs/`):

| Set | Parameters changed | Clean 5 s / 10 dB / 2 s | Mean top-1 | Recall at 20 / 2.0 | Rows | Median query | Result file |
|---|---|---|---|---|---|---|---|
| C | hop 128, 21×21 | 99.80 / 99.52 / 99.68 | 99.67 % | 99.13 % | 1.37× | 28.4 ms | `EXP-07_dev_20270101T185133Z_fbf5e77.json` |
| B | C + 8 kHz, cap 15 | 99.80 / 99.80 / 99.64 | 99.75 % | 99.13 % | 0.83× | 20.1 ms | `EXP-07_dev_20270101T190252Z_fbf5e77.json` |
| **A (frozen)** | all nine adopted values | **99.96 / 99.96 / 99.80** | **99.91 %** | **99.67 %** | **0.84×** | 33.1 ms | `EXP-07_dev_20270101T191700Z_fbf5e77.json` |

All three beat the best single change (99.63 %), so no parameter was reverted. A − B = 0.16 points is within noise; the owner chose A (2027-01-02) because it follows the decision rule literally and keeps more votes per true match (recall at `min_votes = 40`: 98.69 % against 93.19 % for B), at a smaller false-accept margin below the thresholds (EXP-07 grid). `config_id` of the frozen set: `7d743e440aca77dc`.

**Threshold calibration (EXP-07, P-21…P-23).** The frozen fingerprint configuration, one run per library size; known clips are 5 per condition per library song, unknown clips are the same 1 860 each time.

| Library | Result file | Recall at 20 / 2.0 (clean 5 s / 10 dB / 2 s) | False accepts at 20 / 2.0 | Lowest `min_votes` with 0 false accepts: ratio 2.0 / 1.25 | Correct answers that are `STRONG_MATCH` |
|---|---|---|---|---|---|
| 100 | `EXP-07_dev_20270101T202615Z_fbf5e77.json` | 99.67 % (100.0 / 99.8 / 99.2) | 0 / 1 860 | 12 / 12 | 97.5 % |
| 250 | `EXP-07_dev_20270101T203227Z_fbf5e77.json` | 99.79 % (100.0 / 99.92 / 99.44) | 0 / 1 860 | 12 / 15 | 96.9 % |
| 500 | `EXP-07_dev_20270101T204815Z_fbf5e77.json` (repeat of joint set A) | 99.67 % (99.88 / 99.76 / 99.36) | 0 / 1 860 | 10 / 15 | 96.6 % |

The candidate thresholds are kept: no unknown clip was accepted at `min_votes = 15` at any tested ratio, so every observed chance acceptance had at most 14 votes, at least 6 below `min_votes = 20`; lowering it to 12 would gain at most 0.13 points of recall. **Reproducibility.** The 500-song calibration run repeats joint set A (`EXP-07_dev_20270101T191700Z_fbf5e77.json`) from the same command with the frozen defaults instead of `--config`: apart from the recorded `library_size` (500 instead of “whole pool”, also 500 songs), every accuracy figure, threshold-grid point, query digest and library statistic is identical (`evaluation.scenarios.accuracy_view`; timings excluded).

A smaller library does not lower the chance tail here, because its runner-up songs are weaker, so the ratio test rejects fewer unknown clips.

**Not run.** EXP-03 does not vary P-09, EXP-04 does not vary P-13, and the optional ±frequency window of EXP-04 and the spectral whitening of EXP-08 were not implemented; those parameters keep their candidate values.

## 13. Experiments (parameter validation plan)

**Protocol (applies to every experiment).**

1. **Data.** Dev split only ([08](08_TESTING_AND_EVALUATION.md) §6). The test split is not touched until the end (§13.2).
2. **Design.** One-at-a-time (OAT) from the baseline in §12. Other parameters stay at baseline.
3. **Conditions.** Clean 5 s excerpts, 5 s at 10 dB SNR, and 2 s clean — plus the unknown-clip set for false-accept rate.
4. **Metrics.** Top-1 accuracy, recall and false-accept rate at the *current* thresholds, landmark count per second, database rows per song-second, fingerprint time, lookup time.
5. **Decision rule.** Choose the setting that maximises mean top-1 accuracy over the three conditions, **subject to** false-accept rate ≤ 1 % and ≤ 1.5× baseline database rows; ties go to the cheaper setting. *A tie is not defined numerically.* [08](08_TESTING_AND_EVALUATION.md) §4.2 says differences smaller than the 95 % interval are not called improvements, which would make most single-parameter gains of Phase 10b ties; the owner applied the rule literally (highest mean wins) when choosing the joint set (§12.1). A later tuning round must fix its tie band before it looks at results.
6. **Record.** Result JSON in `experiments/results/`, named and laid out as in [08](08_TESTING_AND_EVALUATION.md) §8 (`EXP-xx_dev_<UTC>_<git sha>.json`: config, seed, versions, metrics) and a short entry in [11](11_ARCHITECTURE_DECISIONS.md) changing the parameter's status Candidate → Accepted (or revising it).
7. **Smoke version.** In the phase that introduces the parameter, run a small synthetic version to confirm the code path; the real-data run is Phase 10.

| ID | Question | Values (baseline in **bold**) | Phase |
|---|---|---|---|
| EXP-01 | Which canonical sample rate? | 8 000, **11 025**, 22 050 (with `peak_max_hz` scaled to 0.9 × Nyquist) | 10 |
| EXP-02 | STFT resolution? | `n_fft` 512 / **1 024** / 2 048 with `hop = n_fft/4`; then hop `n_fft/2` / **`n_fft/4`** / `n_fft/8` at `n_fft = 1 024` | 10 |
| EXP-03 | Peak picking? | neighbourhood (bins × frames): 11×21, 21×21, **21×41**, 31×61; floor −40/**−50**/−60 dB; cap 15/**25**/40; also report how often the cap binds | 10 |
| EXP-04 | Landmark pairing? | `fan_out` 3/**5**/10/15; `target_dt_max_frames` 63/**127**; optional ±frequency window | 10 |
| EXP-05 | Hash quantisation? | `freq_quant_bins` **1**/2/4 × `dt_quant_frames` **1**/2 (re-check bit widths) | 10 |
| EXP-06 | Offset tolerance? | 0 / **1** / 2 frames | 10 |
| EXP-07 | Decision thresholds? | grid over `min_votes` × `min_ratio`; ROC (recall vs false-accept rate) per library size 100 / 250 / 500. `strong_votes` only splits accepted answers into strong and weak, so it cannot move recall or false accepts; it is checked against the chance tail instead | 10 |
| EXP-08 | Pre-filtering / whitening? | none / high-pass 100 Hz / spectral whitening (per-bin mean subtraction of `S`) | 10 |
| EXP-09 | Scaling and index benefit? | library 10 / 100 / 250 / 500 / 1 000 songs; indexed vs linear scan | 10 |

### 13.1 Interactions

OAT misses interactions. After the OAT runs, run **one confirmatory joint run** of all chosen values against the baseline on the dev split; if the joint result is not at least as good as the best single change, revert to the baseline for the conflicting parameters and record why. Phase 10b ran three candidate sets in its joint step because the tie rule was undefined; all three beat the best single change (§12.1).

### 13.2 Freeze

When EXP-01…EXP-08 are closed, the parameters are frozen in an ADR, the library is rebuilt once with the frozen configuration, and **the test split is evaluated exactly once**. If the test result misses an acceptance criterion (AC-03…AC-05), that is reported as is. It does not trigger further tuning on the test split.

## 14. Known failure modes and limitations

| Condition | Why it breaks / degrades | Mitigation / status |
|---|---|---|
| Tempo or pitch change (e.g. DJ pitch-shift, 33 vs 45 rpm) | `Δk` and bin positions change; hashes no longer equal | Out of scope (ADR-001). Report measured degradation vs shift %. |
| Very short clips (< 2 s) | Few landmarks → few votes | Allowed; reported. Absolute vote thresholds penalise short clips. |
| Heavy noise (≤ 0 dB SNR) | Noise creates spurious maxima and removes true ones | Measured; no claim below the tested SNRs. |
| Narrow-band playback (phone, small speakers) | Energy outside the passband missing | Band-limit augmentation in tests. |
| Strong reverberation | Smears onsets and peaks in time | Tested with a synthetic impulse response; no claim for real rooms. |
| Repetitive music (loops) | Several valid offsets split the vote | Window picks the best single offset; reduces votes. |
| Near-duplicate versions (remaster, live) | Two songs both score high → `ambiguous_candidates` | Documented limitation; evaluation dataset excludes near-duplicates. |
| Quiet intros / silence | Few or no peaks | Insufficient-landmark path; `NO_MATCH`. |
| Speech-dominated audio | Sparser, less stable peaks | Not targeted. |
| Out-of-phase stereo | Mono mix cancels content | Documented ([04](04_AUDIO_PROCESSING_SPEC.md) §5). |
| Loud transient in a clip | Raises the relative floor (§P-08) | EXP-03/EXP-08. |
| Floating-point differences across platforms or library versions | Near-tie maxima may flip | NFR-01: measured, not promised. |
| Large libraries | Chance-vote tail and posting lists grow | EXP-07/EXP-09; thresholds depend on library size. |
| Truncated files | Look like short files | Cannot be detected ([04](04_AUDIO_PROCESSING_SPEC.md) §3.3). |

## Appendix A — Design-time sanity check (non-normative)

**Purpose.** Before freezing this specification, the algorithm exactly as written in §3–§9 was run once as a throw-away NumPy prototype (not part of the repository) to catch specification errors — overflow in the bit layout, a vote rule that cannot work, parameters that produce absurd densities. **It is not an evaluation.** The audio was synthetic (random notes with four harmonics plus light noise), which is *not* representative of real music; no accuracy claim about real recordings may be derived from it.

Setup: 100 synthetic "songs" of 40 s; queries are excerpts starting at arbitrary samples, random gain −12…+3 dB; noise is white at the stated SNR.

| Quantity | Observed |
|---|---|
| Peaks / second | 17.0 |
| Landmarks / second | 84.3 (⇒ ≈ 8.4 M rows for 500 songs × 200 s) |
| Rows / distinct hashes / mean postings per hash | 337 224 / 282 483 / 1.19 |
| p99 / max postings per hash | 3 / 48 |
| Share of hashes occurring in ≥ 2 songs | 14.3 % |
| Largest hash value | 30 468 120 (< 2^25 = 33 554 432) |
| Top-1, clean, 5 s / 2 s | 60/60 / 60/60 |
| Top-1, 10 dB SNR, 5 s / 2 s | 59/60 / 39/60 |
| Top-1, 0 dB SNR, 5 s / 2 s | 56/60 / 38/60 |
| Median votes of the true song, clean 5 s | 140 (runner-up 6) |
| Unknown 5 s clips: best-song votes | median 8, p95 12, max 16 (n = 80); 3 of 80 ≥ 15 |
| Offset error (frames), arbitrary sample start | mean −0.06, range −0.52 … +0.37 |
| Gain-scaled signal gives identical landmarks | yes |
| Repeat run gives identical landmarks | yes |
| Hop-multiple shift: interior landmark agreement | 100 % (n = 870) |

What it taught the specification: (a) the 25-bit layout holds; (b) a sliding-window vote on integer offsets works; (c) the chance tail of best-song votes is high enough that `min_votes = 15` is unsafe, motivating 20 and, more importantly, calibration (§11); (d) the estimated storage in [06](06_DATABASE_DESIGN.md) §9 rests on ≈ 84 landmarks/s, which **must be re-measured on real music**.

*Note (Phase 05).* The prototype's song generator was not kept. `evaluation.synthetic.make_song`, adopted for tests ([08](08_TESTING_AND_EVALUATION.md) §6.6), gives 8.7 peaks/s with the same parameters, against 17.0 here, so the table above cannot be reproduced with it. The figures that rest on this table (≈ 84 landmarks/s, the storage estimate in [06](06_DATABASE_DESIGN.md) §9, and the chance-vote tail behind `min_votes`) should be re-measured with `make_song` in Phases 06 and 08, and on real music in Phase 10. *Phase 06:* `make_song` gives 42.8 landmarks/s (§6.2 notes), so the synthetic storage estimate halves; the chance-vote tail is re-measured in Phase 08.

## Appendix B — Pseudocode for the whole fingerprinting path

```python
def fingerprint_audio(prepared, cfg):
    S      = compute_spectrogram(prepared, cfg)          # §3
    peaks  = detect_peaks(S, cfg)                         # §5
    hashes, frames = generate_landmarks(peaks, cfg)       # §6, §7
    return Fingerprint(hashes, frames, len(peaks), prepared.duration_s, cfg.config_id)   # §8

def identify(query_fp, index, catalog, mcfg):
    hits  = index.lookup(np.unique(query_fp.hashes))      # §9.2 (1)
    pairs = pair_hits(query_fp, hits)                     # §9.2 (2): (song_id, offset, qidx)
    cands = [vote_for_song(s, o, q, mcfg) for s, o, q in group_by_song(pairs)]   # §9.2 (3)
    cands.sort(key=lambda c: (-c.votes, c.song_id))       # §9.2 (4)
    return decide(cands[:mcfg.top_k], query_fp, mcfg)     # §10
```
