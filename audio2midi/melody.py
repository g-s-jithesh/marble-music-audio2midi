# SPDX-License-Identifier: GPL-3.0-or-later
"""A sung (or played) melody, one note at a time, from a single voice: pitch tracking + note cutting.

Used on the vocal stem that a source separator pulls out of a full song. The pitch tracker is YIN
(numpy only), or CREPE when ``torchcrepe`` is installed. Singing slides between notes, wobbles
(vibrato) and drifts out of tune, so the notes are cut with hysteresis: a note only changes when the
pitch leaves it for a while, short glides are absorbed, and the singer's tuning is measured first.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .midi import Note

RATE = 22050
HOP = 256  # 11.6 ms
PICK = 0.1  # YIN: take the first lag whose aperiodicity dips under this (the voicing limit is separate)


@dataclass
class MelodySettings:
    fmin: float = 65.0  # Hz: C2, below any singer's lowest note
    fmax: float = 1400.0  # Hz: about F6
    threshold: float = 0.3  # YIN aperiodicity a voiced frame must stay under
    min_note: float = 0.08  # seconds
    hysteresis: float = 0.65  # semitones the pitch must move from a note before it changes ...
    change_time: float = 0.045  # ... for at least this long (vibrato swings back sooner)
    split_dip: float = 6.0  # dB: a dip this deep in loudness inside a held pitch starts a new note
    tracker: str = "auto"  # "yin", "crepe" or "auto" (crepe when installed)
    progress: object = field(default=None, repr=False)


def _frames(x, frame, hop):
    pad = np.pad(x, (frame // 2, frame // 2))
    n = 1 + (len(pad) - frame) // hop
    return np.lib.stride_tricks.sliding_window_view(pad, frame)[np.arange(n) * hop]


def yin(x, rate=RATE, fmin=65.0, fmax=1400.0, hop=HOP, threshold=0.2):
    """(f0 in Hz with 0 where unvoiced, aperiodicity 0..1) per hop, by YIN (de Cheveigne & Kawahara)."""
    tau_min = max(2, int(rate / fmax))
    tau_max = int(rate / fmin) + 1
    window = 2 * tau_max
    frames = _frames(x.astype(np.float64), window, hop)
    n = frames.shape[0]
    f0 = np.zeros(n)
    aper = np.ones(n)
    block = 1024
    size = 1 << int(np.ceil(np.log2(2 * window)))
    for start in range(0, n, block):
        f = frames[start:start + block]
        w = f[:, :window // 2]  # compare the first half with lagged copies of the frame
        spec_w = np.fft.rfft(w, size)
        spec_f = np.fft.rfft(f, size)
        cross = np.fft.irfft(np.conj(spec_w) * spec_f, size)[:, :tau_max + 1]
        sq = np.cumsum(f * f, axis=1)
        energy_w = sq[:, window // 2 - 1][:, None]
        lagged = sq[:, window // 2 - 1 + np.arange(tau_max + 1)] - np.concatenate(
            [np.zeros((len(f), 1)), sq[:, np.arange(tau_max)]], axis=1)
        d = energy_w + lagged - 2.0 * cross
        d[:, 0] = 0.0
        cum = np.cumsum(d[:, 1:], axis=1) / np.arange(1, tau_max + 1)
        cmnd = np.ones_like(d)
        cmnd[:, 1:] = d[:, 1:] / np.maximum(cum, 1e-12)
        for k in range(len(f)):
            c = cmnd[k]
            below = np.nonzero(c[tau_min:tau_max] < PICK)[0]  # the first clear dip (else octave errors)
            if below.size:
                tau = tau_min + below[0]
                while tau + 1 < tau_max and c[tau + 1] < c[tau]:  # walk down to the local minimum
                    tau += 1
            else:  # noisy: not the deepest dip (often a multiple of the period) but the first nearly as deep
                deepest = float(c[tau_min:tau_max].min())
                tau = tau_min + int(np.nonzero(c[tau_min:tau_max] <= deepest + 0.06)[0][0])
                while tau + 1 < tau_max and c[tau + 1] < c[tau]:
                    tau += 1
            best = c[tau]
            if 1 <= tau < tau_max:  # parabolic interpolation for sub-sample lag
                a, b, cc = c[tau - 1], c[tau], c[tau + 1]
                den = a - 2 * b + cc
                shift = 0.5 * (a - cc) / den if den > 1e-12 else 0.0
            else:
                shift = 0.0
            aper[start + k] = best
            f0[start + k] = rate / (tau + shift)
    # Voicing with hysteresis: a frame starts a voiced stretch under *threshold*, and a stretch
    # carries on while aperiodicity stays under 1.5 x threshold (breath and noise in a held note).
    voiced = np.zeros(n, bool)
    on = False
    for k in range(n):
        on = aper[k] < (1.5 * threshold if on else threshold)
        voiced[k] = on
    return np.where(voiced, f0, 0.0), aper


def _crepe(x, rate, fmin, fmax, hop):
    import torch
    import torchcrepe

    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio = torch.tensor(x, dtype=torch.float32)[None]
    if rate != 16000:
        from .audio import resample

        audio = torch.tensor(resample(x, rate, 16000), dtype=torch.float32)[None]
    step = int(round(16000 * hop / rate))
    pitch, periodicity = torchcrepe.predict(audio, 16000, step, fmin, fmax, "full", batch_size=1024,
                                            device=device, return_periodicity=True)
    f0 = pitch[0].cpu().numpy().astype(np.float64)
    conf = periodicity[0].cpu().numpy().astype(np.float64)
    # CREPE's frames are step / 16000 s apart, which is not exactly hop / rate: resample its
    # curves onto our frame times (else strikes drift by ~0.1 % of the song), unvoiced past its end.
    n = len(_frames(x, 2, hop))
    theirs = np.arange(len(f0)) * step / 16000.0
    ours = np.arange(n) * hop / rate
    conf = np.interp(ours, theirs, conf, right=0.0)
    f0 = np.interp(ours, theirs, f0, right=0.0)
    voiced = (conf > 0.5) & (f0 > 0)
    return np.where(voiced, f0, 0.0), 1.0 - conf


def _crepe_available():
    """torchcrepe and a GPU (on a CPU its full model is far slower than YIN for little gain)."""
    try:
        import torch
        import torchcrepe
    except Exception:
        return False
    return torchcrepe is not None and bool(torch.cuda.is_available())


def track(x, rate=RATE, settings: MelodySettings = None):
    """(f0 Hz per hop, 0 = unvoiced) and loudness in dB per hop, for mono samples at *rate*."""
    s = settings or MelodySettings()
    use_crepe = s.tracker == "crepe" or (s.tracker == "auto" and _crepe_available())
    if use_crepe:
        f0, aper = _crepe(x, rate, s.fmin, s.fmax, HOP)
    else:
        f0, aper = yin(x, rate, s.fmin, s.fmax, HOP, s.threshold)
    frames = _frames(x, 1024, HOP)[: len(f0)]
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-12) + 1e-12)
    f0 = f0[: len(db)]
    f0[db < -45.0] = 0.0  # too quiet to be the voice (separation leftovers)
    return f0, db


def notes_from_pitch(f0, db, frame_time=HOP / RATE, settings: MelodySettings = None) -> list:
    """Cut a pitch track into notes (one at a time)."""
    s = settings or MelodySettings()
    voiced = f0 > 0
    if voiced.sum() < 3:
        return []
    midi = np.full(len(f0), np.nan)
    midi[voiced] = 69.0 + 12.0 * np.log2(f0[voiced] / 440.0)
    # Octave jumps lasting a few frames are tracker errors.
    # Median of the voiced neighbours only: unvoiced frames must not drag a note towards pitch 0.
    padded = np.pad(midi, 2, constant_values=np.nan)
    window = np.lib.stride_tricks.sliding_window_view(padded, 5)
    smooth = midi.copy()
    rows = window[voiced]
    smooth[voiced] = np.sort(rows, axis=1)[np.arange(len(rows)), (np.sum(~np.isnan(rows), axis=1) - 1) // 2]
    jump = np.abs(midi - smooth) > 6
    midi[jump] = smooth[jump]
    # The singer's own tuning: the average offset from the equal-tempered grid.
    dev = midi[voiced] - np.round(midi[voiced])
    tuning = float(np.angle(np.mean(np.exp(2j * np.pi * dev))) / (2 * np.pi))
    midi = midi - tuning

    need = max(1, int(round(s.change_time / frame_time)))
    labels = np.full(len(midi), -1)
    current, away = None, 0
    for i in range(len(midi)):
        if not voiced[i]:
            current, away = None, 0
            continue
        p = midi[i]
        if current is None:
            current = int(round(p))
        elif abs(p - current) > s.hysteresis:
            away += 1
            if away >= need:  # it really moved: the new note starts where the pitch left the old one
                new = int(round(np.median(midi[i - need + 1:i + 1])))
                j = i - need + 1
                # Back to where the slide began: the pitch was still moving towards the new note.
                up = 1.0 if new > current else -1.0
                while (j - 1 >= 0 and labels[j - 1] == current and voiced[j - 1]
                       and up * (midi[j - 1] - current) > 0.15 and up * (midi[j] - midi[j - 1]) > 0.0):
                    j -= 1
                current = new
                labels[j:i] = current
                away = 0
        else:
            away = 0
        labels[i] = current

    # Bridge tiny unvoiced gaps inside the same note (consonants, tracker dropouts).
    gap = int(round(0.06 / frame_time))
    i = 0
    while i < len(labels):
        if labels[i] == -1:
            j = i
            while j < len(labels) and labels[j] == -1:
                j += 1
            if 0 < i and j < len(labels) and j - i <= gap and labels[i - 1] == labels[j]:
                labels[i:j] = labels[j]
            i = j
        else:
            i += 1

    # Runs of one label are notes; a deep loudness dip inside a run starts a new one.
    segments = []
    i = 0
    while i < len(labels):
        if labels[i] == -1:
            i += 1
            continue
        j = i
        while j < len(labels) and labels[j] == labels[i]:
            j += 1
        cuts = [i]
        seg = db[i:j]
        k = i + 2
        while k < j - 2:
            local = db[k]
            before = db[max(i, k - 8):k].max()
            after = db[k + 1:min(j, k + 9)].max()
            if before - local > s.split_dip and after - local > s.split_dip and local == db[k - 2:k + 3].min():
                cuts.append(k)
                k += 4
            k += 1
        cuts.append(j)
        for a, b in zip(cuts, cuts[1:]):
            segments.append([a, b, int(labels[i])])
        i = j
        del seg

    # Glides and blips: too-short pieces join the neighbour they touch (or vanish).
    min_frames = max(1, int(round(s.min_note / frame_time)))
    merged = []
    for seg in segments:
        if seg[1] - seg[0] >= min_frames:
            merged.append(seg)
        elif merged and merged[-1][1] >= seg[0] - 1:
            merged[-1][1] = seg[1]
    notes = []
    loud = db.max()
    for a, b, pitch in merged:
        level = float(np.percentile(db[a:b], 90)) - loud  # dB below the loudest moment
        velocity = int(np.clip(110 + 2.0 * level, 30, 127))
        notes.append(Note(round(a * frame_time, 4), round(b * frame_time, 4), int(pitch), velocity))
    return notes


def transcribe(samples, rate: int = RATE, settings: MelodySettings = None) -> list:
    """Notes of the single melody in mono *samples*."""
    s = settings or MelodySettings()
    x = np.nan_to_num(np.asarray(samples, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim == 2:  # stereo: (n, channels) or (channels, n)
        x = x.mean(axis=1 if x.shape[0] > x.shape[1] else 0)
    if x.ndim != 1:
        raise ValueError("samples must be mono (1-D) or stereo (2-D)")
    if x.size:
        peak = float(np.max(np.abs(x)))
        x = x - float(np.mean(x))  # a DC offset is not a note
        if float(np.max(np.abs(x))) <= 1e-4 * max(peak, 1e-12):
            return []
    if rate != RATE:
        from .audio import resample

        x = resample(x, rate, RATE)
    if x.size < RATE // 10 or not np.any(x):
        return []
    x = x / np.max(np.abs(x))
    f0, db = track(x, RATE, s)
    if s.progress:
        s.progress(0.8)
    notes = notes_from_pitch(f0, db, HOP / RATE, s)
    if s.progress:
        s.progress(1.0)
    return notes
