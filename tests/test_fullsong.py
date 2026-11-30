import os
import sys
import types

import numpy as np
import pytest

from audio2midi import cli, fullsong, melody, read_midi, synth
from audio2midi.audio import write_wav
from audio2midi.evaluate import score
from audio2midi.midi import Note, midi_bytes


def test_melody_follows_a_sung_tune():
    notes = synth.demo_melody()
    voice = synth.render_voice(notes, melody.RATE, seed=1)
    found = melody.transcribe(voice, melody.RATE, melody.MelodySettings(tracker="yin"))
    assert score(found, notes).f1 >= 0.8


def test_melody_is_silent_on_silence_and_noise():
    rng = np.random.default_rng(0)
    assert melody.transcribe(np.zeros(melody.RATE * 2), melody.RATE) == []
    assert len(melody.transcribe(0.001 * rng.standard_normal(melody.RATE * 2), melody.RATE)) <= 1


def test_multi_track_midi_round_trip(tmp_path):
    a = [Note(0.0, 0.5, 60, 90), Note(0.5, 1.0, 62, 90)]
    b = [Note(0.0, 1.0, 48, 60)]
    path = tmp_path / "two.mid"
    path.write_bytes(midi_bytes(bpm=100, tracks=[("Melody", a, 0), ("Bass", b, 32)]))
    back = sorted(read_midi(str(path)), key=lambda n: (n.start, n.pitch))
    assert [(n.pitch, round(n.start, 3)) for n in back] == [(48, 0.0), (60, 0.0), (62, 0.5)]
    with pytest.raises(ValueError):
        midi_bytes(bpm=100, tracks=[("x", a, 0)] * 16)


def _fake_separator(monkeypatch, voice, band):
    """Install a stand-in audio_separator that 'splits' by writing two prepared stems."""
    class Separator:
        def __init__(self, output_dir, **kw):
            self.out = output_dir

        def load_model(self, model_filename):
            self.model = model_filename

        def separate(self, path):
            stem = os.path.splitext(os.path.basename(path))[0]
            names = [f"{stem}_(Vocals)_m.wav", f"{stem}_(Instrumental)_m.wav"]
            write_wav(os.path.join(self.out, names[0]), voice, melody.RATE)
            write_wav(os.path.join(self.out, names[1]), band, melody.RATE)
            return names

    pkg = types.ModuleType("audio_separator")
    mod = types.ModuleType("audio_separator.separator")
    mod.Separator = Separator
    pkg.separator = mod
    monkeypatch.setitem(sys.modules, "audio_separator", pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", mod)


def test_full_song_writes_melody_and_accompaniment(tmp_path, monkeypatch):
    tune = synth.demo_melody()
    voice = synth.render_voice(tune, melody.RATE, seed=2)
    chords = [Note(i * 1.0, i * 1.0 + 0.9, p, 80) for i in range(4) for p in (48, 55)]
    band = synth.render(chords, melody.RATE)
    n = max(len(voice), len(band))
    voice, band = np.pad(voice, (0, n - len(voice))), np.pad(band, (0, n - len(band)))
    _fake_separator(monkeypatch, voice, band)
    song = tmp_path / "song.wav"
    write_wav(str(song), 0.5 * (voice + band), melody.RATE)
    out = tmp_path / "song.mid"
    keep = tmp_path / "stems"
    assert cli.main([str(song), "-o", str(out), "--full-song", "--accompaniment", "--keep-stems", str(keep)]) == 0
    assert len(os.listdir(keep)) == 2
    data = out.read_bytes()
    assert data.count(b"MTrk") == 3 and b"Melody" in data and b"Accompaniment" in data
    parts = fullsong.convert_song(str(song), tracker="yin")
    assert score(parts["melody"], tune).f1 >= 0.8 and parts["accompaniment"] == []


def test_full_song_cleans_up_and_explains_missing_separator(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "audio_separator", None)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", None)
    assert not fullsong.available()
    song = tmp_path / "s.wav"
    write_wav(str(song), np.zeros(melody.RATE), melody.RATE)
    with pytest.raises(RuntimeError, match="audio-separator"):
        fullsong.convert_song(str(song))
