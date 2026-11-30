# SPDX-License-Identifier: GPL-3.0-or-later
"""audio2midi: turn a recording of one instrument (piano first) into a MIDI file.

Made to feed the Marble Music Blender add-on, but the MIDI works anywhere.

    from audio2midi import convert
    notes = convert("song.mp3", "song.mid")
"""

from __future__ import annotations

import os
from typing import Optional

from . import audio, cleanup, midi, transcribe
from .midi import Note, read_midi, write_midi

__version__ = "1.0.0"
ENGINES = ("auto", "builtin", "neural")

__all__ = ["ENGINES", "Note", "audio", "cleanup", "convert", "midi", "read_midi", "transcribe", "transcribe_file",
           "write_midi", "__version__"]


def transcribe_file(path: str, *, engine: str = "builtin", instrument: str = "piano",
                    onset_threshold: float = 0.5, min_level: float = 0.2, low: int = 21, high: int = 108,
                    progress=None) -> list:
    """Notes heard in the audio file *path*.

    engine: "builtin" (numpy/scipy, always available), "neural" (Basic Pitch, if installed) or
    "auto" (neural when installed, else builtin).
    """
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    if instrument not in transcribe.INSTRUMENTS:
        raise ValueError(f"instrument must be one of {transcribe.INSTRUMENTS}")
    from . import neural

    if engine == "neural" or (engine == "auto" and neural.available()):
        if not os.path.isfile(path):
            raise audio.AudioError(f"no such file: {path}")
        return neural.transcribe_file(path, onset_threshold=onset_threshold, low=low, high=high)
    samples = audio.load(path, transcribe.RATE)
    settings = transcribe.Settings(onset_threshold=onset_threshold, min_level=min_level, low=low, high=high,
                                   instrument=instrument, progress=progress)
    return transcribe.transcribe(samples, transcribe.RATE, settings)


def convert(path: str, out: Optional[str] = None, *, melody: bool = False, max_notes: int = 0,
            fold: Optional[tuple] = None, transpose: int = 0, quantize: int = 0, bpm: Optional[float] = None,
            trim: bool = False, **options) -> list:
    """Transcribe *path*, tidy the notes, and write them to *out* (a .mid file) if given.

    melody: keep only the top note of each chord. max_notes: at most this many notes per chord.
    fold: (low, high) pitch range to fold notes into by octaves. quantize: grid steps per beat
    (0 = off). bpm: tempo for quantising and the file (default: estimated). Other keyword
    arguments go to transcribe_file().
    """
    if fold and fold[1] - fold[0] < 11:
        raise ValueError("fold needs a range of at least an octave")
    if max_notes < 0 or quantize < 0:
        raise ValueError("max_notes and quantize must not be negative")
    if bpm is not None and not 4.0 <= bpm <= 1000.0:
        raise ValueError("bpm must be between 4 and 1000")
    notes = transcribe_file(path, **options)
    if melody:
        notes = cleanup.melody(notes)
    elif max_notes:
        notes = cleanup.max_polyphony(notes, max_notes)
    if transpose:
        notes = cleanup.transpose(notes, transpose)
    if fold:
        notes = cleanup.fold_into_range(notes, *fold)
    tempo = bpm or cleanup.estimate_bpm(notes) or 120.0
    if quantize:
        notes = cleanup.quantize(notes, tempo, quantize)
    if trim:
        notes = cleanup.trim(notes)
    if out:
        write_midi(out, notes, bpm=tempo, name=os.path.splitext(os.path.basename(path))[0])
    return notes
