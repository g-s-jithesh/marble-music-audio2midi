"""Accuracy of the built-in engine on audio with a known answer."""

import numpy as np
import pytest

from audio2midi import evaluate, synth, transcribe
from audio2midi.midi import Note
from audio2midi.transcribe import Settings


def arpeggios(bars=6, step=0.2):
    """Broken chords like Bach's C major prelude (a typical marble-music piece)."""
    shapes = [(48, 52, 55, 60, 64), (48, 50, 57, 62, 65), (47, 50, 55, 62, 65), (48, 52, 55, 60, 64),
              (48, 52, 57, 64, 69), (48, 50, 54, 57, 62)]
    notes, t = [], 0.0
    for bar in range(bars):
        a, b, c, d, e = shapes[bar % len(shapes)]
        for half in range(2):
            notes += [Note(t, t + 8 * step, a, 70), Note(t + step, t + 8 * step, b, 70)]
            for k, p in enumerate((c, d, e, c, d, e)):
                notes.append(Note(t + (2 + k) * step, t + (3 + k) * step, p, 80))
            t += 8 * step
    return notes


@pytest.fixture(scope="module")
def piano_demo():
    ref = synth.demo_notes()
    return ref, transcribe.transcribe(synth.render(ref, timbre="piano", seed=1))


def test_piano_piece_with_chords_and_runs(piano_demo):
    ref, found = piano_demo
    score = evaluate.score(found, ref)
    assert score.f1 >= 0.75, score
    assert score.timing_error < 0.025


def test_arpeggios_are_nearly_perfect():
    ref = arpeggios()
    score = evaluate.score(transcribe.transcribe(synth.render(ref, timbre="piano", seed=2)), ref)
    assert score.f1 >= 0.9, score


def test_mallet_preset():
    ref = arpeggios(bars=4)
    x = synth.render(ref, timbre="mallet", seed=3)
    score = evaluate.score(transcribe.transcribe(x, settings=Settings(instrument="mallet")), ref)
    assert score.f1 >= 0.9, score


@pytest.mark.parametrize("pitch", [33, 45, 57, 64, 72, 84, 96])
def test_single_notes_across_the_keyboard(pitch):
    ref = [Note(0.5, 1.2, pitch, 90), Note(1.6, 2.2, pitch, 70)]
    found = transcribe.transcribe(synth.render(ref, timbre="piano", seed=pitch))
    assert [n.pitch for n in found] == [pitch, pitch]
    for n, r in zip(found, ref):
        assert abs(n.start - r.start) < 0.03


def test_note_at_time_zero_is_found():
    ref = [Note(0.0, 0.5, 67, 100), Note(0.5, 1.0, 72, 100)]
    found = transcribe.transcribe(synth.render(ref, timbre="piano", reverb=0.0))
    assert evaluate.score(found, ref).recall == 1.0


def test_velocity_follows_loudness():
    ref = [Note(0.3 + i * 0.6, 0.8 + i * 0.6, 60, v) for i, v in enumerate((40, 70, 110))]
    found = [n for n in transcribe.transcribe(synth.render(ref, timbre="piano")) if n.pitch == 60]
    assert len(found) == 3
    # The recording is normalised, so only the order of loudness can be checked.
    assert found[0].velocity < found[1].velocity < found[2].velocity


def test_silence_and_tiny_input():
    assert transcribe.transcribe(np.zeros(22050 * 2, np.float32)) == []
    assert transcribe.transcribe(np.zeros(100, np.float32)) == []


def test_noise_alone_gives_few_notes():
    rng = np.random.default_rng(0)
    found = transcribe.transcribe((0.1 * rng.standard_normal(22050 * 4)).astype(np.float32))
    assert len(found) <= 6  # loud white noise and nothing else: a handful of stray notes at most


def test_background_hiss_is_tolerated():
    ref = arpeggios(bars=2)
    x = synth.render(ref, timbre="piano", noise=0.01, seed=4)
    assert evaluate.score(transcribe.transcribe(x), ref).f1 >= 0.85


def test_other_sample_rates(tmp_path):
    ref = arpeggios(bars=1)
    x = synth.render(ref, rate=44100, timbre="piano")
    score = evaluate.score(transcribe.transcribe(x, rate=44100), ref)
    assert score.f1 >= 0.9


def test_sensitivity_trades_precision_for_recall(piano_demo):
    ref, _ = piano_demo
    x = synth.render(ref, timbre="piano", seed=1)
    strict = transcribe.transcribe(x, settings=Settings(onset_threshold=0.9, min_level=0.3))
    loose = transcribe.transcribe(x, settings=Settings(onset_threshold=0.1, min_level=0.1))
    assert len(strict) <= len(loose)


def test_pitch_range_is_respected(piano_demo):
    ref, _ = piano_demo
    found = transcribe.transcribe(synth.render(ref, timbre="piano", seed=1), settings=Settings(low=60, high=84))
    assert found and all(60 <= n.pitch <= 84 for n in found)


def test_progress_reports_to_one():
    seen = []
    transcribe.transcribe(synth.render(arpeggios(bars=1)), settings=Settings(progress=seen.append))
    assert seen and seen[-1] == 1.0 and all(0.0 <= f <= 1.0 for f in seen)


def test_notes_are_well_formed(piano_demo):
    _, found = piano_demo
    for n in found:
        assert n.end > n.start >= 0.0 and 1 <= n.velocity <= 127 and 21 <= n.pitch <= 108
    same_key = {}
    for n in sorted(found, key=lambda n: n.start):
        last = same_key.get(n.pitch)
        assert last is None or n.start - last.start >= Settings().min_repeat - 1e-9
        assert last is None or last.end <= n.start + 1e-9
        same_key[n.pitch] = n
