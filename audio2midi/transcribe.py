# SPDX-License-Identifier: GPL-3.0-or-later
"""The built-in transcriber: polyphonic notes from audio with numpy and scipy only.

1. Pitch: a long-window (186 ms) spectrogram on a log-frequency axis, three bins
   per semitone, explained by harmonic templates, one per key (partials
   stretched a little, as on a real piano), with KL-divergence NMF. The
   templates are then fitted to the recording's timbre (partial strengths
   shared by neighbouring keys), so the instrument's own sound is used.
2. Onsets: a short-window (46 ms) spectral flux with the steady background of
   every band ignored, so hiss does not flicker into false onsets.
3. Notes: at each onset, a key starts if its activation jumps from just before
   to just after the onset, the jump is its own (it explains most of the energy
   at its partials, its first partials are real spectral peaks, and those
   partials get sharply louder at that moment), and it is not a ghost of a
   louder note starting with it: a neighbouring key (a smeared fundamental),
   one of its harmonics, a subharmonic, or a quiet "missing fundamental" deep
   in the bass.

Measured on real piano recordings (tools/benchmark.py): note-onset F1 0.77 on a
Bach clip and 0.44 on a fast Liszt one; Spotify's Basic Pitch scores 0.71 and
0.56 on the same clips.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .midi import Note

RATE = 22050
LOW, HIGH = 21, 108  # piano range, A0..C8
BINS_PER_SEMITONE = 3
# Tuned on synthetic pieces and real piano recordings (see tools/benchmark.py).
ONSET_BASE, ONSET_SPAN = 0.01, 0.06  # an onset is a flux peak above BASE + SPAN * onset_threshold
FLUX_FLOOR = 2.0  # onsets ignore this many times each band's quiet (20th percentile) level
PARTIALS = 30  # harmonics per key template
GROUP_KEYS = 3  # keys sharing one learned timbre (a register)
ADAPT_ROUNDS = 2  # rounds of fitting the templates to the recording
EVIDENCE, EVIDENCE_PARTIALS = 0.01, 4  # a key may sound only with energy at one of its first partials
DOMINANCE = 0.5  # share of the energy at its own partials a note must explain
PEAK_RATIO, PEAK_PARTIALS = 2.0, 2  # partial_peaks(): how sharp, and how many
ATTACK = 0.2  # the least rise of a key's own partials (log units) at its onset
UPPER_GHOST = 0.35  # a harmonic-interval note this much quieter than the one below is its harmonic
OCTAVE_GHOST = 0.6  # octaves: a quiet upper octave is usually the lower note's second partial
DEEP, DEEP_RATIO = 33, 0.8  # keys below A1, and how loud (vs the loudest at the onset) they must be
_TRACE = None  # set to a list to record why candidate notes were kept or dropped (tuning aid)

@dataclass
class Settings:
    onset_threshold: float = 0.5  # 0..1: higher finds fewer, surer notes
    min_level: float = 0.2  # 0..1: quietest note kept, relative to the loudest
    min_note: float = 0.05  # seconds
    min_repeat: float = 0.07  # the same key cannot restart sooner than this (seconds)
    low: int = LOW
    high: int = HIGH
    iterations: int = 40
    adapt: bool = True  # fit the templates to this recording's timbre
    instrument: str = "piano"  # one of INSTRUMENTS
    progress: object = field(default=None, repr=False)


def _stft_mag(x, n_fft, hop, project=None):
    """STFT magnitudes (bins, frames), computed in blocks; with *project*, project @ magnitudes
    is returned instead, so the full linear spectrogram never has to sit in memory."""
    pad = n_fft // 2
    x = np.pad(x, (pad, pad))
    frames = 1 + (len(x) - n_fft) // hop
    window = np.hanning(n_fft).astype(np.float32)
    rows = n_fft // 2 + 1 if project is None else project.shape[0]
    out = np.empty((rows, frames), np.float32)
    view = np.lib.stride_tricks.sliding_window_view(x, n_fft)
    block = 256
    for start in range(0, frames, block):
        idx = np.arange(start, min(frames, start + block))
        mag = np.abs(np.fft.rfft(view[idx * hop] * window, axis=1)).T.astype(np.float32)
        out[:, idx] = mag if project is None else project @ mag
    return out


def _midi_of(freq):
    return 69.0 + 12.0 * np.log2(np.maximum(freq, 1e-9) / 440.0)


def _log_filterbank(n_fft, rate, lo_pitch, hi_pitch):
    """Linear STFT bins -> log bins (BINS_PER_SEMITONE per semitone), triangular weights."""
    n_bins = (hi_pitch - lo_pitch) * BINS_PER_SEMITONE + 1
    centres = lo_pitch + np.arange(n_bins) / BINS_PER_SEMITONE
    freqs = np.arange(n_fft // 2 + 1) * rate / n_fft
    pitch_of_bin = _midi_of(freqs)
    fb = np.zeros((n_bins, freqs.size), np.float32)
    width = 1.0 / BINS_PER_SEMITONE
    for k, c in enumerate(centres):
        w = np.maximum(0.0, 1.0 - np.abs(pitch_of_bin - c) / width)
        if w.sum() == 0.0:  # below the STFT's resolution: take the nearest linear bin
            w[np.argmin(np.abs(freqs - 440.0 * 2 ** ((c - 69) / 12)))] = 1.0
        fb[k] = w / w.sum()
    return fb, centres


INSTRUMENTS = ("piano", "harmonic", "mallet")
_MALLET = (1.0, 4.0, 10.0)  # marimba / vibraphone bars: a tuned fourth partial, then a high one


def _templates(centres, pitches, instrument="piano"):
    """Key templates. piano: partial h at h * f0 * sqrt(1 + B h^2) (stretched); harmonic: exact
    multiples (guitar, strings, voice, winds); mallet: bar partials. Amplitude ~ 1/h.

    Returns the lobe of every partial of every key (partials, bins, keys), each normalised to
    sum 1, a mask of where adapted templates may have energy, and the starting partial amplitudes.
    """
    top = centres[-1]
    lobes = np.zeros((PARTIALS, centres.size, len(pitches)), np.float32)
    mask = np.zeros((centres.size, len(pitches)), bool)
    for j, p in enumerate(pitches):
        b = 1e-4 * 2.0 ** ((p - 60) / 18.0) if instrument == "piano" else 0.0
        for h in range(1, PARTIALS + 1):
            if instrument == "mallet":
                if h > len(_MALLET):
                    break
                partial = p + 12.0 * np.log2(_MALLET[h - 1])
            else:
                partial = p + 12.0 * np.log2(h * np.sqrt(1.0 + b * h * h))
            if partial > top + 0.5:
                break
            sigma = 0.3 + 0.015 * h
            lobe = np.exp(-0.5 * ((centres - partial) / sigma) ** 2)
            lobes[h - 1, :, j] = lobe / (lobe.sum() + 1e-12)
            mask[:, j] |= np.abs(centres - partial) < 3.0 * sigma + 0.3
    amps = 1.0 / np.arange(1, PARTIALS + 1, dtype=np.float32)
    return lobes, mask, amps


def _assemble(lobes, amps_by_key):
    """W (bins, keys) from partial lobes and per-key partial amplitudes (keys, partials); columns sum to 1."""
    W = np.einsum("hbk,kh->bk", lobes, amps_by_key)
    return W / (W.sum(axis=0, keepdims=True) + 1e-12)


def _nmf(V, lobes, mask, amps, groups, iterations, adapt, progress=None, allowed=None):
    """KL-NMF: V ~ W @ H with harmonic templates W.

    Adaptation learns how loud each partial is, shared by all the keys of a register (*groups*):
    the instrument's timbre is fitted, but one key cannot learn to swallow a note that happens to
    sit on one of its harmonics (the trap of adapting every key on its own).
    """
    eps = 1e-9
    n_groups = int(groups.max()) + 1
    a = np.tile(amps, (n_groups, 1))  # (groups, partials)
    W = _assemble(lobes, a[groups])
    scale = V.mean() + eps
    V = V / scale
    H = np.full((W.shape[1], V.shape[1]), V.sum(axis=0, keepdims=True).mean() / W.shape[1] + eps, np.float32)
    if allowed is not None:  # multiplicative updates keep zeros at zero
        H *= allowed
    total = iterations + (ADAPT_ROUNDS * 8 if adapt else 0)
    done = 0

    def update_h(n):
        nonlocal H, done
        ones = W.sum(axis=0)[:, None]
        for _ in range(n):
            H *= (W.T @ (V / (W @ H + eps))) / (ones + eps)
            done += 1
            if progress is not None and done % 5 == 0:
                progress(done / total)

    update_h(iterations)
    if adapt:
        for _ in range(ADAPT_ROUNDS):
            for _ in range(4):
                R = V / (W @ H + eps)
                RH = R @ H.T  # (bins, keys)
                hsum = H.sum(axis=1)  # (keys,)
                # d/da of the KL cost, through W = sum_h lobe_h * a_h, pooled over each register
                num = np.einsum("hbk,bk->kh", lobes, RH)
                den = np.einsum("hbk,k->kh", lobes, hsum)
                num_g = np.zeros_like(a)
                den_g = np.zeros_like(a)
                np.add.at(num_g, groups, num)
                np.add.at(den_g, groups, den)
                a *= num_g / (den_g + eps)
                a /= a.sum(axis=1, keepdims=True) + eps
                W = _assemble(lobes, a[groups])
                done += 1
            update_h(4)
    return H * scale, W


def _peaks(x, distance, height):
    from scipy.signal import find_peaks

    idx, _ = find_peaks(x, distance=max(1, int(distance)), height=height)
    return idx


def transcribe(samples: np.ndarray, rate: int = RATE, settings: Settings = None) -> list:
    """Notes in mono *samples* (float, any rate: resampled to 22.05 kHz)."""
    s = settings or Settings()
    if s.low > s.high or s.high < LOW or s.low > HIGH:
        raise ValueError(f"the pitch range must overlap {LOW}-{HIGH} (the piano) with low <= high")
    if s.instrument not in INSTRUMENTS:
        raise ValueError(f"instrument must be one of {INSTRUMENTS}")
    if not (0.0 <= s.onset_threshold <= 1.0 and 0.0 <= s.min_level < 1.0):
        raise ValueError("onset_threshold must be in 0..1 and min_level in 0..1 (exclusive)")
    if rate != RATE:
        from .audio import resample

        samples = resample(samples, rate, RATE)
    x = np.asarray(samples, np.float32)
    if x.ndim != 1:
        raise ValueError("samples must be mono (one dimension)")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size < RATE // 10 or not np.any(x):
        return []
    x = x / (np.max(np.abs(x)) + 1e-12)
    lead = 0.25  # silence in front, so a note at time 0 still has an onset to find
    x = np.concatenate([np.zeros(int(lead * RATE), np.float32), x])
    progress = s.progress or (lambda f: None)

    # Pitch: long window. Onsets: short window.
    n_fft, hop = 4096, 256
    frame_time = hop / RATE
    # Every key is always modelled (a smaller dictionary would pin out-of-range notes on in-range
    # keys); the range only filters the result.
    lo_bin_pitch = LOW - 6
    fb, centres = _log_filterbank(n_fft, RATE, lo_bin_pitch, min(127, HIGH + 36))
    V = _stft_mag(x, n_fft, hop, project=fb)
    progress(0.1)

    pitches = list(range(LOW, HIGH + 1))
    lobes, mask, amps = _templates(centres, pitches, s.instrument)
    groups = (np.asarray(pitches) - pitches[0]) // GROUP_KEYS
    # A key may sound only where the spectrum has energy at one of its first partials: otherwise the
    # dense harmonic comb of a low key would happily explain a melody note far above it.
    from scipy.ndimage import maximum_filter1d

    near = maximum_filter1d(V, 3, axis=0)
    peak = V.max(axis=0, keepdims=True) + 1e-12
    allowed = np.zeros((len(pitches), V.shape[1]), np.float32)
    for j, p in enumerate(pitches):
        for h in range(1, EVIDENCE_PARTIALS + 1):
            b = int(round((p + 12.0 * np.log2(h) - centres[0]) * BINS_PER_SEMITONE))
            if 0 <= b < V.shape[0]:
                allowed[j] = np.maximum(allowed[j], near[b] / peak[0])
    allowed = maximum_filter1d((allowed > EVIDENCE).astype(np.float32), 9, axis=1)
    H, W = _nmf(V, lobes, mask, amps, groups, s.iterations, s.adapt,
                progress=lambda f: progress(0.1 + 0.7 * f), allowed=allowed)

    # Onset times from a short window: sharp broadband rises in log magnitude.
    short = _stft_mag(x, 1024, 128)
    flux_time = 128 / RATE
    # Ignore the steady background in each band, or hiss flickers into hundreds of false onsets.
    quiet = FLUX_FLOOR * np.percentile(short, 20, axis=1, keepdims=True)
    flux = np.zeros(short.shape[1], np.float32)
    for start in range(0, short.shape[1], 4096):  # in blocks: no second full-size copy
        a = max(0, start - 2)
        logs = np.log1p(100.0 * np.maximum(short[:, a:start + 4096] - quiet, 0.0))
        flux[a + 2:a + 2 + logs.shape[1] - 2] = np.maximum(0.0, logs[:, 2:] - logs[:, :-2]).sum(axis=0)
    from scipy.ndimage import median_filter

    flux = flux - median_filter(flux, size=int(0.5 / flux_time) | 1)  # adaptive: above the local level
    flux /= np.percentile(flux, 99.5) + 1e-12  # not the max: one huge chord must not hide the rest
    onset_height = ONSET_BASE + ONSET_SPAN * s.onset_threshold
    onsets = _peaks(flux, s.min_repeat / flux_time, onset_height) * flux_time
    onsets = onsets - 0.5 * flux_time  # the difference spans two hops

    # Which keys start at each onset: compare each key's activation just after the onset with just
    # before it (the long window centred 0.1 s away sees only one side).
    A = H / (H.max() + 1e-12)
    n_frames = A.shape[1]

    def frame(t):
        return int(min(n_frames - 1, max(0, round(t / frame_time))))

    floor = s.min_level ** 2  # activations are energy-like: min_level is an amplitude ratio
    bin_hz = RATE / 1024

    def partial_peaks(pitch, k):
        """Are at least two of the key's first four partials real peaks in the spectrum? A low key
        whose dense comb grazes another note's partials has nothing at its own first partials."""
        col = V[:, k]
        top = col.max()
        hits = possible = 0
        for h in (1, 2, 3, 4):
            b = int(round((pitch + 12.0 * np.log2(h) - centres[0]) * BINS_PER_SEMITONE))
            away = BINS_PER_SEMITONE
            if b - away < 0 or b + away >= col.size:
                continue
            possible += 1
            centre = col[max(0, b - 1):b + 2].max()
            sides = min(col[b - away], col[b + away])
            hits += centre > PEAK_RATIO * sides and centre > 0.003 * top
        # A pure-toned instrument (flute, whistle, mallets) may have only one strong partial.
        need = PEAK_PARTIALS if s.instrument == "piano" else 1
        return hits >= min(need, possible)

    def attack(o, pitch):
        """How sharply the key's own partials get louder at *o* (short window): a struck note jumps,
        a held note merely wobbling in its activation does not."""
        f0 = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
        # Its first four partials that the short window can resolve (low keys: higher partials).
        harmonics = [h for h in range(1, 40) if 120.0 < h * f0 < RATE / 2 - 200][:4]
        bins = sorted({int(round(h * f0 / bin_hz)) for h in harmonics})
        if not bins:
            return np.inf
        c = int(round(o / flux_time))
        before = short[bins, max(0, c - 6):max(1, c - 1)]
        after = short[bins, c + 1:c + 6] if c + 1 < short.shape[1] else before
        return float(np.log1p(100.0 * after).mean() - np.log1p(100.0 * before).mean())

    events = []  # (onset index, pitch index, increase, level after)
    for i, o in enumerate(onsets):
        nxt = onsets[i + 1] if i + 1 < len(onsets) else o + 1.0
        reach = min(0.1, max(0.05, nxt - o + 0.02))
        after = A[:, frame(o + 0.5 * reach):frame(o + reach) + 1].max(axis=1)
        before = A[:, frame(o - 0.1)]
        gain = after - before
        loudest = after.max()
        if loudest <= 0.0:
            continue
        new = (gain > floor) & (gain > 0.35 * after) & (after > (0.06 + 0.1 * s.onset_threshold) * loudest)
        if _TRACE is not None:
            for j in range(len(pitches)):
                _TRACE.append(("level", o - lead, pitches[j], float(gain[j]), float(after[j]), float(before[j]),
                               float(loudest), bool(new[j])))
        if not new.any():
            continue
        # A real note explains most of the energy at its own partials; a ghost (a low key whose
        # dense comb soaks up bits of other notes and noise) only a small share of it.
        k = frame(o + reach)
        parts = W[:, new] * H[new, k][None, :]
        model = W @ H[:, k] + 1e-12
        share = (parts * (parts / model[:, None])).sum(axis=0) / (parts.sum(axis=0) + 1e-12)
        for j, dominance in zip(np.nonzero(new)[0], share):
            if _TRACE is not None:
                _TRACE.append(("dominance", o - lead, pitches[j], float(dominance)))
            if dominance < DOMINANCE or not partial_peaks(pitches[j], k):
                continue
            rise = attack(o, pitches[j])
            if _TRACE is not None:
                _TRACE.append(("attack", o - lead, pitches[j], rise))
            if rise >= ATTACK:
                events.append([i, int(j), float(gain[j]), float(after[j])])

    # One onset per key per stroke: a key rising across two close onsets belongs to the larger rise.
    events.sort(key=lambda e: (e[1], e[0]))
    strokes = []
    for e in events:
        prev = strokes[-1] if strokes else None
        if prev and prev[1] == e[1] and onsets[e[0]] - onsets[prev[0]] < max(s.min_repeat, 0.1):
            if e[2] > prev[2]:
                strokes[-1] = e
            continue
        strokes.append(e)

    # Ghosts of a louder note at the same onset: its neighbouring keys (a smeared fundamental),
    # its harmonics (octave, twelfth, two octaves...) and its subharmonics.
    by_onset = {}
    for e in strokes:
        by_onset.setdefault(e[0], []).append(e)
    keep = []
    upper = (12, 19, 24, 28, 31, 34, 36)
    for group in by_onset.values():
        for c in group:
            ghost = False
            for d in group:
                if d is c:
                    continue
                interval = pitches[c[1]] - pitches[d[1]]
                ratio = c[3] / d[3]
                limit = OCTAVE_GHOST if interval == 12 else UPPER_GHOST
                if (abs(interval) <= 2 and ratio < 1.0) or (interval in upper and ratio < limit) or \
                        (-interval in upper and ratio < 0.25):
                    ghost = True
                    if _TRACE is not None:
                        _TRACE.append(("ghost", onsets[c[0]] - lead, pitches[c[1]], pitches[d[1]], ratio))
                    break
            # The lowest keys' dense harmonic combs also fit chords far above them (a "missing
            # fundamental"): there, only a note about as strong as the loudest at the onset counts.
            if not ghost and pitches[c[1]] < DEEP and c[3] < DEEP_RATIO * max(d[3] for d in group):
                ghost = True
            if not ghost:
                keep.append(c)
    progress(0.9)

    notes = []
    for i, j, gain, after in keep:
        t_on = float(onsets[i])
        k = frame(t_on + 0.1)
        while k + 1 < n_frames and A[j, k + 1] > max(0.5 * floor, 0.2 * after):
            k += 1
        t_off = max(t_on + s.min_note, k * frame_time)
        velocity = int(round(25 + 102 * min(1.0, np.sqrt(after))))
        notes.append(Note(round(max(0.0, t_on - lead), 4), round(max(0.0, t_off - lead), 4), pitches[j], velocity))

    # Same key twice: end the first where the next begins; drop restarts that come too soon.
    notes.sort(key=lambda n: (n.pitch, n.start))
    tidy = []
    for n in notes:
        if tidy and tidy[-1].pitch == n.pitch and n.start - tidy[-1].start < s.min_repeat:
            continue
        if tidy and tidy[-1].pitch == n.pitch and tidy[-1].end > n.start:
            last = tidy[-1]
            tidy[-1] = Note(last.start, max(last.start + 0.02, n.start), last.pitch, last.velocity)
        tidy.append(n)
    progress(1.0)
    return sorted((n for n in tidy if s.low <= n.pitch <= s.high), key=lambda n: (n.start, n.pitch))
