# SPDX-License-Identifier: GPL-3.0-or-later
"""Render notes as audio with a known answer, to measure transcription accuracy.

Not a musical instrument: a physically flavoured additive model with the
features that make piano transcription hard (stretched, inharmonic partials;
detuned unison strings that beat; partials that decay at different rates; a
hammer thump; a little room), plus a simpler mallet sound.
"""

from __future__ import annotations

import numpy as np

from .midi import Note


def _hz(pitch: float) -> float:
    return 440.0 * 2.0 ** ((pitch - 69) / 12.0)


def render(notes, rate: int = 22050, timbre: str = "piano", tail: float = 1.5, seed: int = 0,
           noise: float = 0.0, reverb: float = 0.15) -> np.ndarray:
    rng = np.random.default_rng(seed)
    notes = list(notes)
    length = int((max((n.end for n in notes), default=0.0) + tail) * rate) + 1
    out = np.zeros(length, np.float64)
    for note in notes:
        f0 = _hz(note.pitch)
        loud = (note.velocity / 127.0) ** 1.6
        start = int(round(note.start * rate))
        ring = max(0.15, note.duration) + (0.35 if timbre == "piano" else 1.0)
        n = min(int(ring * rate), length - start)
        if n <= 0:
            continue
        t = np.arange(n) / rate
        sig = np.zeros(n)
        if timbre == "piano":
            b = 1e-4 * 2.0 ** ((note.pitch - 60) / 18.0)  # inharmonicity grows up the keyboard
            bright = 0.6 + 0.4 * note.velocity / 127.0
            decay = 6.0 * 2.0 ** (-(note.pitch - 21) / 18.0) + 0.4  # bass rings longer
            for h in range(1, 40):
                fh = h * f0 * np.sqrt(1.0 + b * h * h)
                if fh > rate * 0.45:
                    break
                amp = h ** -1.1 * bright ** (h - 1) * (0.35 if (note.pitch < 40 and h == 1) else 1.0)
                tau1, tau2 = 0.25 * decay / (1 + 0.25 * h), decay / (1 + 0.1 * h)
                env = 0.6 * np.exp(-t / tau1) + 0.4 * np.exp(-t / tau2)
                for cents in (-0.6, 0.0, 0.7):  # three unison strings, slightly apart
                    phase = rng.uniform(0, 2 * np.pi)
                    sig += amp * env * np.sin(2 * np.pi * fh * 2 ** (cents / 1200) * t + phase) / 3.0
            thump = rng.standard_normal(min(n, int(0.012 * rate)))
            thump *= np.exp(-np.arange(thump.size) / (0.003 * rate))
            sig[:thump.size] += 0.15 * thump
        else:  # mallet: strong fundamental, tuned overtone, quick decay
            for ratio, amp, tau in ((1.0, 1.0, 0.6), (4.0, 0.35, 0.12), (9.9, 0.1, 0.04)):
                if ratio * f0 < rate * 0.45:
                    sig += amp * np.exp(-t / tau) * np.sin(2 * np.pi * ratio * f0 * t)
        release = np.ones(n)
        off = int(round((note.end - note.start) * rate))
        if timbre == "piano" and off < n:  # damper falls
            release[off:] = np.exp(-np.arange(n - off) / (0.08 * rate))
        attack = np.minimum(1.0, np.arange(n) / (0.002 * rate))
        out[start:start + n] += loud * sig * release * attack
    if reverb > 0.0:
        ir_len = int(0.6 * rate)
        ir = rng.standard_normal(ir_len) * np.exp(-np.arange(ir_len) / (0.12 * rate))
        ir[0] = 0.0
        from scipy.signal import fftconvolve

        wet = fftconvolve(out, ir)[:length]
        out = out + reverb * wet / (np.sqrt(np.sum(ir ** 2)) + 1e-12)
    if noise > 0.0:
        out += noise * rng.standard_normal(length) * np.max(np.abs(out))
    peak = np.max(np.abs(out))
    return (0.8 * out / peak if peak > 0 else out).astype(np.float32)


def demo_notes() -> list:
    """A short test piece: a melody over broken chords, then block chords and a fast run."""
    notes = []
    t = 0.0
    melody = [72, 74, 76, 77, 79, 77, 76, 74, 72, 71, 72]
    for i, p in enumerate(melody):
        notes.append(Note(t, t + 0.45, p, 90))
        for k, q in enumerate((48, 55, 60) if i % 2 == 0 else (43, 50, 55)):
            notes.append(Note(t + k * 0.15, t + k * 0.15 + 0.3, q, 60))
        t += 0.45
    for chord in ((60, 64, 67), (57, 60, 64), (53, 57, 60, 65), (55, 59, 62, 67)):
        notes += [Note(t, t + 0.6, p, 85) for p in chord]
        t += 0.6
    for i, p in enumerate((60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79, 81, 83, 84)):
        notes.append(Note(t + i * 0.09, t + i * 0.09 + 0.12, p, 75))
    return sorted(notes, key=lambda n: (n.start, n.pitch))
