# SPDX-License-Identifier: GPL-3.0-or-later
"""Full songs: split out the vocals with an AI source separator, then write the sung melody.

Optional extra: ``pip install "audio-separator[gpu]"`` (or ``[cpu]``), and ``torchcrepe`` for the best
pitch tracking. Separation is slow on a CPU (minutes per song) and fast on a GPU (seconds), so the
Colab notebook in ``colab/`` is the easy way to run it.

The melody is the reliable part: a separated lead vocal is clean, and one voice is one note at a
time. The rest of the band (``accompaniment=True``) is transcribed from the instrumental stem with
the built-in engine; with drums and many instruments mixed together it is only a rough sketch, so
it goes on its own MIDI track that the Marble Music add-on can switch off.
"""

from __future__ import annotations

import logging
from dataclasses import replace
import os
import shutil
import tempfile
from typing import Optional

from . import audio, cleanup, melody, transcribe
from .midi import write_midi

# A Band-Split RoFormer vocal model (about 640 MB, downloaded once): among the best open models.
DEFAULT_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
MODEL_DIR = os.path.join(os.path.expanduser("~"), ".cache", "audio2midi", "models")


def available() -> bool:
    try:
        import audio_separator
    except Exception:
        return False
    return audio_separator is not None


def _gpu() -> bool:
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def separate(path: str, out_dir: str, model: str = DEFAULT_MODEL, model_dir: Optional[str] = None,
             fast: bool = False) -> dict:
    """Split *path* into {"vocals": wav path, "instrumental": wav path} inside *out_dir*.

    On a GPU it runs in half precision (twice as fast, same result to ~70 dB). *fast* also halves the
    overlap between chunks: twice as fast again, with a small (~35 dB below the vocal) difference.
    """
    try:
        from audio_separator.separator import Separator
    except Exception as exc:
        raise RuntimeError('full-song mode needs the source separator: pip install "audio-separator[gpu]" '
                           f'(or "[cpu]"; a GPU makes it minutes faster). Import failed with: {exc}') from exc
    if not os.path.isfile(path):
        raise audio.AudioError(f"no such file: {path}")
    os.makedirs(out_dir, exist_ok=True)
    options = {}
    if fast:
        options["mdxc_params"] = {"segment_size": 256, "override_model_segment_size": False,
                                  "batch_size": 1, "overlap": 2, "pitch_shift": 0}
    separator = Separator(output_dir=out_dir, model_file_dir=model_dir or MODEL_DIR, output_format="WAV",
                          log_level=logging.WARNING, use_autocast=_gpu(), **options)
    separator.load_model(model_filename=model)
    outputs = [os.path.join(out_dir, os.path.basename(p)) for p in separator.separate(path)]
    stems = {}
    for p in outputs:  # only this song's files, even in a folder shared with other songs
        low = os.path.basename(p).lower()
        if "(vocals)" in low and "vocals" not in stems:
            stems["vocals"] = p
        elif ("(instrumental)" in low or "(other)" in low) and "instrumental" not in stems:
            stems["instrumental"] = p
    if "vocals" not in stems:
        raise RuntimeError(f"the separator wrote no vocal stem (got {outputs})")
    return stems


def convert_song(path: str, out: Optional[str] = None, *, accompaniment: bool = False, max_notes: int = 3,
                 keep_stems: Optional[str] = None, model: str = DEFAULT_MODEL, tracker: str = "auto",
                 transpose: int = 0, fold: Optional[tuple] = None, bpm: Optional[float] = None,
                 quantize: int = 0, trim: bool = False, low: int = 0, high: int = 127,
                 stems: Optional[dict] = None, fast: bool = False, progress=None) -> dict:
    """Melody (and optionally a rough accompaniment) of a full song.

    Returns {"melody": notes, "accompaniment": notes}. With *out*, writes a MIDI file with a
    "Melody" track and, if asked, an "Accompaniment" track. *stems* skips separation (for files
    already split). *keep_stems* keeps the separated WAVs in that folder. *quantize* (steps per
    beat), *trim* and the *low*-*high* pitch range work as in :func:`audio2midi.convert`, on both tracks.
    """
    if max_notes < 0 or quantize < 0:
        raise ValueError("max_notes and quantize must not be negative")
    step = progress or (lambda f: None)
    work = keep_stems if keep_stems else tempfile.mkdtemp(prefix="audio2midi-stems-")
    try:
        if stems is None:
            step(0.05)
            stems = separate(path, work, model, fast=fast)
        step(0.6)
        voice = audio.load(stems["vocals"], melody.RATE)
        tune = melody.transcribe(voice, melody.RATE, melody.MelodySettings(tracker=tracker))
        step(0.75)
        backing = []
        if accompaniment and stems.get("instrumental"):
            music = audio.load(stems["instrumental"], transcribe.RATE)
            backing = transcribe.transcribe(music, transcribe.RATE, transcribe.Settings(onset_threshold=0.6))
            backing = cleanup.max_polyphony(backing, max_notes) if max_notes else backing
        step(0.95)
    finally:
        if not keep_stems:
            shutil.rmtree(work, ignore_errors=True)
    if transpose:
        tune, backing = cleanup.transpose(tune, transpose), cleanup.transpose(backing, transpose)
    if fold:
        tune, backing = cleanup.fold_into_range(tune, *fold), cleanup.fold_into_range(backing, *fold)
    if low > 0 or high < 127:
        tune = cleanup.filter_notes(tune, low=low, high=high)
        backing = cleanup.filter_notes(backing, low=low, high=high)
    tempo = bpm or cleanup.estimate_bpm(tune + backing) or 120.0
    if quantize:
        tune, backing = cleanup.quantize(tune, tempo, quantize), cleanup.quantize(backing, tempo, quantize)
    if trim and (tune or backing):
        first = min(n.start for n in tune + backing)  # one shift for both tracks keeps them in sync
        tune = [replace(n, start=n.start - first, end=n.end - first) for n in tune]
        backing = [replace(n, start=n.start - first, end=n.end - first) for n in backing]
    if out:
        tracks = [("Melody", tune, 0)]
        if accompaniment:
            tracks.append(("Accompaniment (rough)", backing, 0))
        write_midi(out, bpm=tempo, tracks=tracks)
    step(1.0)
    return {"melody": tune, "accompaniment": backing}
