# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line: audio2midi song.mp3 [-o song.mid] [options]"""

from __future__ import annotations

import argparse
import os
import sys
import time

from . import ENGINES, __version__, convert, transcribe
from .audio import AudioError


def _range(text):
    try:
        low, high = (int(v) for v in text.replace(":", "-").split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError("use LOW-HIGH MIDI pitches, e.g. 48-84")
    if not 0 <= low < high <= 127:
        raise argparse.ArgumentTypeError("need 0 <= LOW < HIGH <= 127")
    return low, high


def build_parser():
    ap = argparse.ArgumentParser(
        prog="audio2midi",
        description="Turn a recording of one instrument (solo piano works best) into a MIDI file, "
                    "e.g. for the Marble Music Blender add-on.")
    ap.add_argument("audio", nargs="+", help="audio files (WAV; MP3, FLAC, OGG, M4A... need ffmpeg)")
    ap.add_argument("-o", "--output", help="output .mid (one input) or folder (several); "
                                           "default: next to each input")
    ap.add_argument("--engine", choices=ENGINES, default="builtin",
                    help="builtin (default, numpy/scipy), neural (Basic Pitch, if installed), auto")
    ap.add_argument("--instrument", choices=transcribe.INSTRUMENTS, default="piano",
                    help="piano (default); harmonic: guitar, strings, voice, winds; mallet: marimba, vibraphone")
    ap.add_argument("--sensitivity", type=float, default=0.5,
                    help="0..1: higher finds more (and fainter) notes, lower only the sure ones (default 0.5)")
    ap.add_argument("--range", type=_range, metavar="LOW-HIGH", default=(21, 108),
                    help="pitches to listen for (default 21-108, the piano)")
    ap.add_argument("--full-song", action="store_true",
                    help="a normal song (vocals, band): split out the vocals with an AI separator and write "
                         "the sung melody (needs: pip install \"audio-separator[cpu]\", or [gpu])")
    ap.add_argument("--accompaniment", action="store_true",
                    help="with --full-song: add a rough second track from the instruments")
    ap.add_argument("--keep-stems", metavar="FOLDER", help="with --full-song: keep the separated WAVs here")
    ap.add_argument("--fast", action="store_true",
                    help="with --full-song: separate faster (about 1.6x overall), very slightly less cleanly")
    ap.add_argument("--melody", action="store_true", help="keep only the top note of each chord")
    ap.add_argument("--max-notes", type=int, metavar="N",
                    help="at most N notes per chord (default: no limit; 3 for the --full-song accompaniment)")
    ap.add_argument("--fold", type=_range, metavar="LOW-HIGH",
                    help="move notes by octaves into this range (e.g. a small xylophone: 60-84)")
    ap.add_argument("--transpose", type=int, default=0, metavar="SEMITONES")
    ap.add_argument("--quantize", type=int, default=0, metavar="STEPS",
                    help="snap onsets to STEPS per beat (4 = sixteenths; default off)")
    ap.add_argument("--bpm", type=float, help="tempo for --quantize and the file (default: estimated)")
    ap.add_argument("--trim", action="store_true", help="start the first note at 0 s")
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument("--version", action="version", version=f"audio2midi {__version__}")
    return ap


def _is_folder(output, many):
    return many or os.path.isdir(output) or output.endswith(("/", os.sep))


def _out_path(src, output, many):
    stem = os.path.splitext(os.path.basename(src))[0] + ".mid"
    if output is None:
        return os.path.join(os.path.dirname(os.path.abspath(src)), stem)
    if _is_folder(output, many):
        os.makedirs(output, exist_ok=True)
        return os.path.join(output, stem)
    return output


def _check(args):
    """Problems with the options, found before any (slow) transcription."""
    if not 0.0 <= args.sensitivity <= 1.0:
        return "--sensitivity must be between 0 and 1"
    if args.full_song:
        for flag, given in (("--melody", args.melody), ("--engine", args.engine != "builtin"),
                            ("--instrument", args.instrument != "piano"),
                            ("--sensitivity", args.sensitivity != 0.5)):
            if given:
                return f"{flag} is for one-instrument recordings and does nothing with --full-song"
    else:
        for flag, given in (("--accompaniment", args.accompaniment), ("--keep-stems", args.keep_stems),
                            ("--fast", args.fast)):
            if given:
                return f"{flag} only works with --full-song"
    if args.max_notes is not None and args.max_notes < 0:
        return "--max-notes must be 0 (no limit) or more"
    if args.quantize < 0:
        return "--quantize must be 0 (off) or more steps per beat"
    if args.bpm is not None and not 4.0 <= args.bpm <= 1000.0:
        return "--bpm must be between 4 and 1000"
    if args.fold and args.fold[1] - args.fold[0] < 11:
        return "--fold needs a range of at least an octave (e.g. 60-84)"
    if not -48 <= args.transpose <= 48:
        return "--transpose must be between -48 and 48 semitones"
    if args.range[1] < 21 or args.range[0] > 108:
        return "--range must overlap the piano's 21-108"
    if len(args.audio) > 1 and args.output and os.path.isfile(args.output):
        return "with several inputs, -o must be a folder, not an existing file"
    return None


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    problem = _check(args)
    if problem:
        print(f"audio2midi: {problem}", file=sys.stderr)
        return 2
    many = len(args.audio) > 1
    failed = 0
    shown = sys.stderr.isatty() and not args.quiet  # a progress line is on screen
    for src in args.audio:
        began = time.time()

        def progress(f, _name=os.path.basename(src)):
            if not args.quiet and sys.stderr.isatty():
                print(f"\r{_name}: {int(f * 100):3d}%", end="", file=sys.stderr, flush=True)

        try:
            out = _out_path(src, args.output, many)
            if args.full_song:
                from . import fullsong

                parts = fullsong.convert_song(
                    src, out, accompaniment=args.accompaniment,
                    max_notes=3 if args.max_notes is None else args.max_notes,
                    keep_stems=args.keep_stems, transpose=args.transpose, fold=args.fold, bpm=args.bpm,
                    quantize=args.quantize, trim=args.trim, low=args.range[0], high=args.range[1],
                    fast=args.fast, progress=progress)
                notes = parts["melody"] + parts["accompaniment"]
            else:
                notes = convert(
                    src, out, melody=args.melody, max_notes=args.max_notes or 0, fold=args.fold,
                    transpose=args.transpose, quantize=args.quantize, bpm=args.bpm, trim=args.trim,
                    engine=args.engine, instrument=args.instrument,
                    onset_threshold=1.0 - args.sensitivity, min_level=0.35 - 0.3 * args.sensitivity,
                    low=args.range[0], high=args.range[1], progress=progress)
        except (AudioError, RuntimeError, ValueError, OSError) as exc:
            print(f"{chr(10) if shown else ''}audio2midi: {src}: {exc}", file=sys.stderr)
            failed += 1
            continue
        if not args.quiet:
            span = f"{min(n.pitch for n in notes)}-{max(n.pitch for n in notes)}" if notes else "-"
            print(f"\r{os.path.basename(src)} -> {out}: {len(notes)} notes (pitches {span}) "
                  f"in {time.time() - began:.1f} s", file=sys.stderr)
    return 1 if failed else 0
