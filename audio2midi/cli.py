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
    ap.add_argument("--melody", action="store_true", help="keep only the top note of each chord")
    ap.add_argument("--max-notes", type=int, default=0, metavar="N", help="at most N notes per chord")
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


def _out_path(src, output, many):
    stem = os.path.splitext(os.path.basename(src))[0] + ".mid"
    if output is None:
        return os.path.join(os.path.dirname(os.path.abspath(src)), stem)
    if many or os.path.isdir(output):
        os.makedirs(output, exist_ok=True)
        return os.path.join(output, stem)
    return output


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not 0.0 <= args.sensitivity <= 1.0:
        print("audio2midi: --sensitivity must be between 0 and 1", file=sys.stderr)
        return 2
    many = len(args.audio) > 1
    failed = 0
    for src in args.audio:
        out = _out_path(src, args.output, many)
        began = time.time()

        def progress(f, _name=os.path.basename(src)):
            if not args.quiet and sys.stderr.isatty():
                print(f"\r{_name}: {int(f * 100):3d}%", end="", file=sys.stderr, flush=True)

        try:
            notes = convert(
                src, out, melody=args.melody, max_notes=args.max_notes, fold=args.fold,
                transpose=args.transpose, quantize=args.quantize, bpm=args.bpm, trim=args.trim,
                engine=args.engine, instrument=args.instrument,
                onset_threshold=1.0 - args.sensitivity, min_level=0.35 - 0.3 * args.sensitivity,
                low=args.range[0], high=args.range[1], progress=progress)
        except (AudioError, RuntimeError, ValueError, OSError) as exc:
            print(f"\naudio2midi: {src}: {exc}", file=sys.stderr)
            failed += 1
            continue
        if not args.quiet:
            span = f"{min(n.pitch for n in notes)}-{max(n.pitch for n in notes)}" if notes else "-"
            print(f"\r{os.path.basename(src)} -> {out}: {len(notes)} notes (pitches {span}) "
                  f"in {time.time() - began:.1f} s", file=sys.stderr)
    return 1 if failed else 0
