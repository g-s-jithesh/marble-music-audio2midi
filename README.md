# audio2midi for Marble Music

Turn a recording of **one instrument** (solo piano works best) into a MIDI
file, so you can animate any song you like with the
[Marble Music Blender add-on](https://github.com/g-s-jithesh/blender-marble-music).
The MIDI works in any other program too.

```bash
audio2midi "My favourite song.mp3"          # -> My favourite song.mid, next to it
```

Then in Blender: Marble Music panel > Source: MIDI File > pick the `.mid` > Generate.

It needs only Python 3.9+ with numpy and scipy. MP3, FLAC, OGG, M4A and
video files are read through [ffmpeg](https://ffmpeg.org/) (WAV needs nothing).

## Install

```bash
pip install git+https://github.com/g-s-jithesh/marble-music-audio2midi
```

or, from a checkout, `pip install .` (or just run `python -m audio2midi ...`
inside the folder).

## Use

```bash
audio2midi song.mp3 -o song.mid                     # choose the output
audio2midi *.mp3 -o midi/                           # many files into a folder
audio2midi song.mp3 --melody                        # only the tune (top note of each chord)
audio2midi song.mp3 --max-notes 3                   # at most 3 notes per chord
audio2midi song.mp3 --fold 60-84                    # fit everything into two octaves (small xylophone)
audio2midi song.mp3 --quantize 4                    # snap to sixteenth notes (tempo estimated, or --bpm)
audio2midi song.mp3 --sensitivity 0.7               # find more, fainter notes (0..1, default 0.5)
audio2midi guitar.wav --instrument harmonic         # guitar, strings, voice, winds
audio2midi marimba.wav --instrument mallet          # marimba, vibraphone
audio2midi song.mp3 --range 36-96 --trim            # keep only these keys; start at 0 s
```

From Python:

```python
from audio2midi import convert
notes = convert("song.mp3", "song.mid", melody=True)
for n in notes[:5]:
    print(n.start, n.pitch, n.velocity)
```

## Full songs (vocals and a band)

For a normal song, `--full-song` first splits out the singer with an AI source
separator (a Band-Split RoFormer model, among the best open ones), then writes
the **sung melody**, one note at a time, which suits The Ladder perfectly.

```bash
pip install ".[full]"                               # CPU; on an NVIDIA GPU: ".[full-gpu]"
audio2midi song.mp3 --full-song                     # melody track
audio2midi song.mp3 --full-song --accompaniment     # + a rough "Accompaniment" track from the band
audio2midi song.mp3 --full-song --keep-stems stems/ # also keep the vocal / instrumental WAVs
audio2midi song.mp3 --full-song --fast              # faster (about 1.6x), very slightly less clean
```

The model (about 640 MB) downloads once to `~/.cache/audio2midi/models`.
Separation needs a GPU to be quick: on a CPU it takes several minutes per
song. The easy way is the Colab notebook
[`colab/full_song.ipynb`](colab/full_song.ipynb): pick a T4 GPU, upload a
song, download the MIDI.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/g-s-jithesh/marble-music-audio2midi/blob/main/colab/full_song.ipynb)

Speed for a 2 min 13 s song on a Colab L4 GPU: 69 s (42 s with `--fast`), after a one-time
model download. On real singing (the [vocadito](https://zenodo.org/records/5578807) dataset,
`python tools/benchmark_vocal.py --tracker crepe`), the melody scores a note F1 of 0.54 with torchcrepe on a GPU
(0.48 with the built-in YIN tracker); two human musicians annotating the same clips agree on 0.72.
So expect most notes right and some a semitone off or split differently: worth a quick check in
the add-on.

The melody is the most dependable part. The accompaniment track is a sketch (drums,
bass and chords all mixed together), so it is on its own track that you can
switch off in the add-on.

## Tips for marble videos

- **Solo piano recordings** give the cleanest notes. For songs with singing,
  use `--full-song` (above), or look for a piano cover of the song (there are
  piano covers of almost everything).
- **`--melody`** is great for The Ladder (one marble), which looks best with one
  note at a time. `--max-notes 2` or `3` keeps some harmony without crowding the
  keys.
- **`--fold 48-84`** keeps every note on a three-octave xylophone.
- In the add-on, use the track list to switch off anything you don't want, and
  Start / End to cut long silences.

## How good is it?

Note-onset F1 (a note counts when its pitch is right and it starts within
50 ms), from `python tools/benchmark.py`:

| Recording | Built-in engine | Spotify Basic Pitch |
|---|---|---|
| Bach, real piano (20 s) | **0.77** | 0.71 |
| Liszt, fast virtuoso piano (40 s) | 0.44 | **0.56** |
| Synthetic piano arpeggios | 0.94 | |

The built-in engine is quick (about 10 s for a 3-minute song) and precise: what
it writes is nearly always right. It misses more in very fast, dense playing,
and a key struck again quickly while it still rings is often heard as one long
note. Pure, flute-like tones need `--instrument harmonic` (the piano preset
looks for several partials). If you can install it, the neural engine finds
more notes (with more wrong ones too) and is a good second opinion:

```bash
pip install basic-pitch        # needs Python 3.11 or older and numpy < 2 at the moment
audio2midi song.mp3 --engine neural
```

## How it works

1. A long-window spectrogram on a log-frequency axis is explained by harmonic
   templates, one per piano key, with non-negative matrix factorisation; the
   templates are then fitted to the recording's own timbre.
2. A short-window spectral flux (ignoring steady background noise) finds when
   notes start, to within a few milliseconds.
3. At each onset, a key counts as a new note if its activation jumps, the jump
   is its own (it explains most of the energy at its partials, those partials
   are real peaks and get sharply louder right then), and it is not a ghost of
   a louder note starting with it (a neighbouring key, a harmonic, a
   subharmonic, a "missing fundamental" in the deep bass).

## Develop

```bash
pip install -e ".[test]"
python -m pytest tests -q           # synthetic audio with known notes: accuracy, I/O, CLI
python tools/benchmark.py           # real piano recordings (downloads two short clips once)
```

`audio2midi.synth` renders notes as a piano-like or mallet sound and
`audio2midi.evaluate` scores a transcription, so changes can be measured.

## Copyright

Converting a recording you have for your own use is fine. If you publish a
video made from a copyrighted song, the music may still be claimed even
though the add-on synthesises its own sound. Classical and public-domain
pieces are safe.

## License

GPL-3.0-or-later, like the Marble Music add-on.
