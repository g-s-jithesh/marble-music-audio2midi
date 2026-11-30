# audio2midi for Marble Music

Recordings of one instrument (solo piano first) -> MIDI, for the Marble Music Blender add-on
(sibling repo `blender-marble-music`). Python 3.9+, numpy + scipy only; ffmpeg for non-WAV input.

## Layout
- `audio2midi/transcribe.py`: built-in engine. Log-frequency STFT (4096/256 at 22.05 kHz, 3 bins per
  semitone) -> harmonic KL-NMF with templates fitted per register -> onsets from a denoised short-window
  flux -> per-onset note selection (activation jump, dominance, partial peaks, own attack, ghost rules).
  Tuning constants sit at the top of the module; `_TRACE = []` records why candidates were dropped.
- `audio.py` (WAV reader, ffmpeg fallback, resample), `midi.py` (Note, SMF writer/reader, atomic write),
  `cleanup.py` (melody, max_polyphony, fold, quantize, estimate_bpm), `neural.py` (optional Basic Pitch),
  `melody.py` (YIN / torchcrepe pitch -> sung notes), `fullsong.py` (audio-separator
  BS-RoFormer vocals -> melody track + optional rough accompaniment track; `colab/full_song.ipynb`),
  `cli.py`, `__init__.py` (`convert`, `transcribe_file`), `synth.py` + `evaluate.py` (test audio, onset F1).

## Commands
- `python -m pytest tests -q`
- `python tools/benchmark.py` (real piano clips; reference F1: Bach 0.77, Liszt 0.44)
- `python tools/benchmark_vocal.py --tracker crepe|yin` (vocadito singing; reference F1: crepe 0.538,
  yin 0.476, annotators agree 0.723; downloads from Zenodo)
- `python -m audio2midi song.mp3 -o song.mid`

## Rules
- Any change to the engine: re-run the tests and the benchmark; do not trade real-recording accuracy for
  synthetic-test accuracy.
- Output MIDI must stay readable by the add-on's `marble_music.midi.read_midi` (tests check it when the
  sibling repo is present).
