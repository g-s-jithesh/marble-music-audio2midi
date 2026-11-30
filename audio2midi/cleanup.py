# SPDX-License-Identifier: GPL-3.0-or-later
"""Tidy a transcription: simplify it for marble music, quantise it, estimate its tempo."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from .midi import Note


def chords(notes, window: float = 0.04) -> List[List[Note]]:
    """Notes grouped by onset: a group starts with a note and takes every note within *window* of it."""
    groups = []
    for note in sorted(notes, key=lambda n: (n.start, n.pitch)):
        if groups and note.start - groups[-1][0].start <= window:
            groups[-1].append(note)
        else:
            groups.append([note])
    return groups


def melody(notes, window: float = 0.04) -> List[Note]:
    """Only the highest note of every chord (the tune, for a single marble or a simple xylophone)."""
    return [max(group, key=lambda n: n.pitch) for group in chords(notes, window)]


def max_polyphony(notes, limit: int, window: float = 0.04) -> List[Note]:
    """At most *limit* notes per chord: the loudest, with the highest note always kept."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    out = []
    for group in chords(notes, window):
        top = max(group, key=lambda n: n.pitch)
        rest = sorted((n for n in group if n is not top), key=lambda n: -n.velocity)[:limit - 1]
        out += [top] + rest
    return sorted(out, key=lambda n: (n.start, n.pitch))


def filter_notes(notes, *, low: int = 0, high: int = 127, min_velocity: int = 1,
                 min_duration: float = 0.0) -> List[Note]:
    return [n for n in notes if low <= n.pitch <= high and n.velocity >= min_velocity
            and n.duration >= min_duration]


def fold_into_range(notes, low: int, high: int) -> List[Note]:
    """Move notes outside [low, high] by octaves until they fit (a small xylophone has few keys)."""
    if high - low < 11:
        raise ValueError("the range must span at least an octave")
    out = []
    for n in notes:
        p = n.pitch
        while p < low:
            p += 12
        while p > high:
            p -= 12
        out.append(Note(n.start, n.end, p, n.velocity))
    unique, last = [], {}
    for n in sorted(out, key=lambda n: (n.start, n.pitch)):  # folding can stack two notes on one key
        prev = last.get(n.pitch)
        if prev is not None and n.start - prev.start < 0.03:
            continue
        last[n.pitch] = n
        unique.append(n)
    return unique


def transpose(notes, semitones: int) -> List[Note]:
    """Shift by *semitones*; notes pushed off the MIDI range (0-127) are dropped."""
    return [Note(n.start, n.end, n.pitch + semitones, n.velocity) for n in notes if 0 <= n.pitch + semitones <= 127]


def trim(notes) -> List[Note]:
    """Shift everything so the first note starts at 0."""
    if not notes:
        return []
    t0 = min(n.start for n in notes)
    return [Note(n.start - t0, n.end - t0, n.pitch, n.velocity) for n in notes]


def estimate_bpm(notes, low: float = 60.0, high: float = 180.0) -> Optional[float]:
    """Tempo from the onsets (autocorrelation of an onset train), or None if there are too few notes."""
    onsets = sorted({round(g[0].start, 3) for g in chords(notes)})
    if len(onsets) < 8:
        return None
    res = 0.01
    train = np.zeros(int(onsets[-1] / res) + 2)
    for t in onsets:
        train[int(round(t / res))] = 1.0
    from scipy.ndimage import gaussian_filter1d

    train = gaussian_filter1d(train, 2.0)
    ac = np.correlate(train, train, mode="full")[train.size - 1:]
    best, best_score = None, 0.0
    for bpm in np.arange(low, high + 0.01, 0.5):
        beat = 60.0 / bpm
        score = 0.0
        for k, w in ((1, 1.0), (2, 0.5), (0.5, 0.5), (4, 0.25)):  # the beat, and its neighbours
            i = int(round(beat * k / res))
            if 0 < i < ac.size:
                score += w * ac[i]
        score *= 1.0 + 0.1 * np.exp(-0.5 * ((bpm - 110.0) / 30.0) ** 2)  # mild preference for usual tempi
        if score > best_score:
            best, best_score = float(bpm), score
    return best


def quantize(notes, bpm: float, division: int = 4, strength: float = 1.0) -> List[Note]:
    """Pull onsets towards a grid of *division* steps per beat (4 = sixteenth notes).

    *strength* 1 snaps exactly; 0.5 moves each onset half way (keeps some feel). Durations are kept.
    """
    if bpm <= 0 or division < 1:
        raise ValueError("bpm and division must be positive")
    step = 60.0 / bpm / division
    out = []
    for n in notes:
        target = round(n.start / step) * step
        start = n.start + strength * (target - n.start)
        out.append(Note(round(start, 6), round(start + n.duration, 6), n.pitch, n.velocity))
    return sorted(out, key=lambda n: (n.start, n.pitch))
