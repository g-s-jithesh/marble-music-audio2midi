"""Score the converter on real piano recordings (downloaded once from GitHub).

The two clips and their MIDI come from ByteDance's piano_transcription repository; that MIDI is
their (very accurate) model's transcription, used here as the reference.

    python tools/benchmark.py [--engine builtin|neural]
"""

import argparse
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audio2midi import evaluate, read_midi, transcribe_file  # noqa: E402

BASE = "https://raw.githubusercontent.com/bytedance/piano_transcription/master/resources/"
CLIPS = ("cut_bach", "cut_liszt")


def fetch(cache):
    os.makedirs(cache, exist_ok=True)
    for clip in CLIPS:
        for ext in (".mp3", ".mid"):
            path = os.path.join(cache, clip + ext)
            if not os.path.isfile(path):
                print("downloading", clip + ext)
                urllib.request.urlretrieve(BASE + clip + ext, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="builtin")
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "audio2midi-benchmark"))
    args = ap.parse_args()
    fetch(args.cache)
    for clip in CLIPS:
        ref = read_midi(os.path.join(args.cache, clip + ".mid"))
        began = time.time()
        notes = transcribe_file(os.path.join(args.cache, clip + ".mp3"), engine=args.engine)
        print(f"{clip:10s} {evaluate.score(notes, ref)}  [{time.time() - began:.1f} s]")


if __name__ == "__main__":
    main()
