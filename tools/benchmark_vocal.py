"""Score the sung-melody transcriber on real singing: the vocadito dataset (downloaded once).

vocadito (Bittner et al., Spotify / IRCAM, CC BY 4.0) has 40 solo singing excerpts, each with note
annotations by two musicians. We report note F1 (onset within 50 ms, exact MIDI pitch) averaged over
both annotators, next to how well the two annotators agree with each other (the realistic ceiling).

    python tools/benchmark_vocal.py [--tracker yin|crepe|auto]
"""

import argparse
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audio2midi import audio, evaluate, melody  # noqa: E402
from audio2midi.midi import Note  # noqa: E402

URL = "https://zenodo.org/records/5578807/files/vocadito.zip?download=1"


def fetch(cache):
    root = os.path.join(cache, "vocadito")
    if not os.path.isdir(os.path.join(root, "Audio")):
        os.makedirs(cache, exist_ok=True)
        archive = os.path.join(cache, "vocadito.zip")
        print("downloading vocadito (58 MB)")
        urllib.request.urlretrieve(URL, archive)
        zipfile.ZipFile(archive).extractall(root)
    return root


def notes(root, clip, annotator):
    rows = np.loadtxt(os.path.join(root, "Annotations", "Notes", f"vocadito_{clip}_notes{annotator}.csv"),
                      delimiter=",", ndmin=2)
    return [Note(float(s), float(s + d), int(round(69 + 12 * np.log2(f / 440.0))), 80) for s, f, d in rows if f > 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", default="yin", choices=("yin", "crepe", "auto"))
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "audio2midi", "bench"))
    args = ap.parse_args()
    root = fetch(args.cache)
    found_f1, human_f1 = [], []
    start = time.time()
    for clip in range(1, 41):
        x = audio.load(os.path.join(root, "Audio", f"vocadito_{clip}.wav"), melody.RATE)
        found = melody.transcribe(x, melody.RATE, melody.MelodySettings(tracker=args.tracker))
        a1, a2 = notes(root, clip, "A1"), notes(root, clip, "A2")
        found_f1.append((evaluate.score(found, a1).f1 + evaluate.score(found, a2).f1) / 2)
        human_f1.append(evaluate.score(a2, a1).f1)
    print(f"vocadito, tracker {args.tracker}: note F1 {np.mean(found_f1):.3f} "
          f"(annotators agree {np.mean(human_f1):.3f}) in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
