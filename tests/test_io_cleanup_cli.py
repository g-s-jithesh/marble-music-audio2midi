"""MIDI files, audio files, clean-up options and the command line."""

import os
import shutil
import subprocess
import sys
import wave

import numpy as np
import pytest

import audio2midi
from audio2midi import audio, cleanup, cli, evaluate, synth
from audio2midi.midi import Note, midi_bytes, read_midi, write_midi

NOTES = [Note(0.0, 0.5, 60, 100), Note(0.0, 0.5, 64, 90), Note(0.25, 1.0, 67, 80), Note(1.0, 1.25, 72, 30)]
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.mark.parametrize("bpm", [60.0, 120.0, 97.3])
def test_midi_round_trip(tmp_path, bpm):
    path = tmp_path / "x.mid"
    write_midi(str(path), NOTES, bpm=bpm)
    back = read_midi(str(path))
    assert [(n.pitch, n.velocity) for n in back] == [(n.pitch, n.velocity) for n in NOTES]
    tick = 60.0 / bpm / 480
    for a, b in zip(back, NOTES):
        assert abs(a.start - b.start) <= tick and abs(a.end - b.end) <= tick


def test_midi_same_key_back_to_back_and_bad_input(tmp_path):
    notes = [Note(0.0, 0.5, 60), Note(0.5, 1.0, 60)]
    path = tmp_path / "y.mid"
    write_midi(str(path), notes)
    assert [round(n.start, 3) for n in read_midi(str(path))] == [0.0, 0.5]
    with pytest.raises(ValueError):
        midi_bytes([Note(0, 1, 200)])
    with pytest.raises(ValueError):
        midi_bytes(NOTES, bpm=0)


def test_failed_write_keeps_the_old_file(tmp_path):
    path = tmp_path / "keep.mid"
    write_midi(str(path), NOTES)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        write_midi(str(path), [Note(0, 1, 300)])
    assert path.read_bytes() == before
    assert sorted(os.listdir(tmp_path)) == ["keep.mid"]


def test_marble_music_reads_our_files(tmp_path):
    marble = pytest.importorskip("marble_music.midi")
    path = tmp_path / "m.mid"
    write_midi(str(path), NOTES, bpm=90)
    data = marble.read_midi(str(path))
    got = sorted((round(n.start, 3), n.pitch) for t in data.tracks for n in t.notes)
    assert got == sorted((round(n.start, 3), n.pitch) for n in NOTES)


def _wav(path, samples, rate, width=2, channels=1):
    data = np.clip(samples, -1, 1)
    if channels == 2:
        data = np.stack([data, data * 0.5], axis=1).reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        if width == 2:
            wf.writeframes((data * 32767).astype("<i2").tobytes())
        elif width == 3:
            ints = (data * 8388607).astype("<i4")
            wf.writeframes(np.stack([ints & 255, (ints >> 8) & 255, (ints >> 16) & 255], 1).astype(np.uint8).tobytes())
        else:
            wf.writeframes(((data * 127) + 128).astype(np.uint8).tobytes())


@pytest.mark.parametrize("width,channels,rate", [(2, 1, 22050), (2, 2, 44100), (3, 1, 48000), (1, 1, 11025)])
def test_wav_reading(tmp_path, width, channels, rate):
    t = np.arange(rate) / rate
    path = tmp_path / "s.wav"
    _wav(path, 0.5 * np.sin(2 * np.pi * 440 * t), rate, width, channels)
    x = audio.load(str(path), 22050)
    assert abs(len(x) - 22050) <= 2
    spectrum = np.abs(np.fft.rfft(x))
    assert abs(np.argmax(spectrum) * 22050 / len(x) - 440) < 3


@needs_ffmpeg
def test_mp3_through_ffmpeg(tmp_path):
    ref = [Note(0.2, 0.7, 60, 90), Note(0.8, 1.3, 67, 90)]
    wav = tmp_path / "a.wav"
    audio.write_wav(str(wav), synth.render(ref), 22050)
    mp3 = tmp_path / "a.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), str(mp3)], check=True)
    notes = audio2midi.convert(str(mp3))
    assert evaluate.score(notes, ref, tolerance=0.06).recall == 1.0


def test_audio_errors(tmp_path):
    with pytest.raises(audio.AudioError):
        audio.load(str(tmp_path / "missing.wav"))
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all")
    if shutil.which("ffmpeg"):
        with pytest.raises(audio.AudioError):
            audio.load(str(bad))


def test_cleanup_tools():
    chord = [Note(0.0, 1, 48, 50), Note(0.01, 1, 60, 90), Note(0.02, 1, 64, 70), Note(0.5, 1, 62, 80)]
    assert [n.pitch for n in cleanup.melody(chord)] == [64, 62]
    assert [n.pitch for n in cleanup.max_polyphony(chord, 2)] == [60, 64, 62]
    folded = cleanup.fold_into_range([Note(0, 1, 36), Note(0, 1, 96), Note(0, 1, 60), Note(0, 1, 48)], 60, 84)
    assert sorted(n.pitch for n in folded) == [60, 84]  # 36, 48 and 60 all land on 60: one note
    assert [n.pitch for n in cleanup.transpose(chord, 12)][:1] == [60]
    assert cleanup.trim([Note(2.0, 3.0, 60)])[0].start == 0.0
    with pytest.raises(ValueError):
        cleanup.fold_into_range(chord, 60, 65)


@pytest.mark.parametrize("bpm", [72.0, 100.0, 132.0])
def test_tempo_estimate_and_quantize(bpm):
    beat = 60.0 / bpm
    rng = np.random.default_rng(1)
    notes = [Note(i * beat / 2 + rng.uniform(-0.015, 0.015), i * beat / 2 + 0.2, 60 + i % 5)
             for i in range(40)]
    est = cleanup.estimate_bpm(notes)
    assert est is not None and min(abs(est - bpm), abs(est - 2 * bpm), abs(est - bpm / 2)) < 0.03 * bpm
    snapped = cleanup.quantize(notes, bpm, 2)
    for n in snapped:
        steps = n.start / (beat / 2)
        assert abs(steps - round(steps)) < 1e-4
    half = cleanup.quantize(notes, bpm, 2, strength=0.5)
    assert all(abs(h.start - n.start) <= 0.0076 for h, n in zip(half, notes))
    assert cleanup.estimate_bpm(notes[:3]) is None


def test_command_line(tmp_path, capsys):
    ref = [Note(0.3, 0.8, 60, 90), Note(0.3, 0.8, 64, 80), Note(0.9, 1.4, 67, 90)]
    wav = tmp_path / "song.wav"
    audio.write_wav(str(wav), synth.render(ref), 22050)
    assert cli.main([str(wav), "-q"]) == 0
    out = tmp_path / "song.mid"
    assert evaluate.score(read_midi(str(out)), ref, tolerance=0.06).f1 == 1.0
    melody = tmp_path / "melody.mid"
    assert cli.main([str(wav), "-o", str(melody), "--melody", "--trim", "-q"]) == 0
    notes = read_midi(str(melody))
    assert [n.pitch for n in notes] == [64, 67] and notes[0].start == pytest.approx(0.0, abs=0.002)
    folder = tmp_path / "out"
    assert cli.main([str(wav), str(wav), "-o", str(folder), "-q"]) == 0
    assert os.listdir(folder) == ["song.mid"]
    assert cli.main([str(tmp_path / "nope.wav"), "-q"]) == 1
    assert "nope.wav" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main([str(wav), "--range", "90-30"])
    assert cli.main([str(wav), "--sensitivity", "2"]) == 2


def test_python_dash_m(tmp_path):
    wav = tmp_path / "m.wav"
    audio.write_wav(str(wav), synth.render([Note(0.2, 0.7, 69, 90)]), 22050)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run([sys.executable, "-m", "audio2midi", str(wav)], cwd=root, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "1 notes" in proc.stderr
    assert read_midi(str(tmp_path / "m.mid"))[0].pitch == 69


def test_engine_choices(tmp_path):
    wav = tmp_path / "e.wav"
    audio.write_wav(str(wav), synth.render([Note(0.2, 0.7, 69, 90)]), 22050)
    with pytest.raises(ValueError):
        audio2midi.transcribe_file(str(wav), engine="magic")
    with pytest.raises(ValueError):
        audio2midi.transcribe_file(str(wav), instrument="kazoo")
    from audio2midi import neural

    if not neural.available():
        with pytest.raises(RuntimeError, match="basic-pitch"):
            audio2midi.transcribe_file(str(wav), engine="neural")
        assert [n.pitch for n in audio2midi.transcribe_file(str(wav), engine="auto")] == [69]


def test_score_matching_rules():
    ref = [Note(1.0, 2, 60), Note(1.0, 2, 64), Note(2.0, 3, 67)]
    s = evaluate.score([Note(1.02, 2, 60), Note(1.2, 2, 64), Note(2.0, 3, 79)], ref)
    assert (s.matched, s.found, s.expected) == (1, 3, 3)
    assert evaluate.score([Note(2.0, 3, 79)], ref, octave_ok=True).matched == 1
    assert evaluate.score([], []).f1 == 0.0 or evaluate.score([], []).recall == 1.0


def test_neural_engine_when_installed(tmp_path):
    from audio2midi import neural

    if not neural.available():
        pytest.skip("Basic Pitch is not installed")
    ref = [Note(0.3, 0.9, 60, 90), Note(1.0, 1.6, 64, 90), Note(1.7, 2.3, 67, 90)]
    wav = tmp_path / "n.wav"
    audio.write_wav(str(wav), synth.render(ref), 22050)
    notes = audio2midi.transcribe_file(str(wav), engine="neural")
    assert evaluate.score(notes, ref, tolerance=0.06).recall == 1.0


def test_streamed_and_truncated_wavs(tmp_path):
    t = np.arange(22050 * 2) / 22050
    path = tmp_path / "s.wav"
    _wav(path, 0.5 * np.sin(2 * np.pi * 440 * t), 22050)
    data = bytearray(path.read_bytes())
    streamed = tmp_path / "streamed.wav"  # sizes as written by ffmpeg/sox to a pipe
    data2 = bytearray(data)
    data2[4:8] = b"\xff\xff\xff\xff"
    data2[40:44] = b"\xff\xff\xff\xff"
    streamed.write_bytes(bytes(data2))
    assert abs(len(audio.load(str(streamed))) - 44100) <= 2
    cut = tmp_path / "cut.wav"  # ends in the middle of a sample
    cut.write_bytes(bytes(data[:-1]))
    assert abs(len(audio.load(str(cut))) - 44100) <= 2


def test_nan_and_inf_samples_are_ignored():
    from audio2midi import transcribe

    x = synth.render([Note(0.3, 0.9, 64, 90)])
    x[1000] = np.nan
    x[2000] = np.inf
    assert [n.pitch for n in transcribe.transcribe(x)] == [64]
    with pytest.raises(ValueError):
        transcribe.transcribe(np.stack([x, x]))


def test_writer_keeps_one_key_one_note_at_a_time(tmp_path):
    path = tmp_path / "o.mid"
    write_midi(str(path), [Note(3.0, 5.0, 60, 80), Note(3.5, 4.0, 60, 90), Note(3.5004, 4.0, 60, 70)])
    back = read_midi(str(path))
    assert [(round(n.start, 3), round(n.end, 3)) for n in back] == [(3.0, 3.5), (3.5, 4.0)]
    marble = pytest.importorskip("marble_music.midi")
    theirs = [(round(n.start, 3), round(n.end, 3)) for t in marble.read_midi(str(path)).tracks for n in t.notes]
    assert theirs == [(3.0, 3.5), (3.5, 4.0)]
    with pytest.raises(ValueError):
        midi_bytes([Note(1.0, 0.5, 60)])
    with pytest.raises(ValueError):
        midi_bytes(NOTES, bpm=2)


def test_long_files_keep_exact_times(tmp_path):
    notes = [Note(600.0 + i * 0.37, 600.2 + i * 0.37, 60 + i % 12) for i in range(20)]
    path = tmp_path / "long.mid"
    write_midi(str(path), notes, bpm=97.3)
    for a, b in zip(read_midi(str(path)), notes):
        assert abs(a.start - b.start) < 60 / 97.3 / 480 / 2 + 1e-9


def test_output_file_mode_follows_umask(tmp_path):
    path = tmp_path / "m.mid"
    old = os.umask(0o022)
    try:
        write_midi(str(path), NOTES)
    finally:
        os.umask(old)
    assert path.stat().st_mode & 0o777 == 0o644


def test_cli_rejects_bad_options_before_work(tmp_path, capsys):
    wav = tmp_path / "w.wav"
    audio.write_wav(str(wav), synth.render([Note(0.2, 0.7, 69, 90)]), 22050)
    for bad in (["--bpm", "2"], ["--fold", "60-65"], ["--max-notes", "-2"], ["--quantize", "-1"],
                ["--transpose", "200"], ["--range", "110-120"]):
        assert cli.main([str(wav), *bad]) == 2, bad
    existing = tmp_path / "x.mid"
    existing.write_bytes(b"")
    assert cli.main([str(wav), str(wav), "-o", str(existing)]) == 2
    folder = str(tmp_path / "newdir") + os.sep  # a trailing slash means a folder
    assert cli.main([str(wav), "-o", folder, "-q"]) == 0
    assert os.listdir(folder) == ["w.mid"]


def test_transpose_drops_notes_off_the_keyboard():
    assert [n.pitch for n in cleanup.transpose([Note(0, 1, 120), Note(0, 1, 60)], 10)] == [70]


def test_range_only_filters():
    from audio2midi import transcribe

    ref = synth.demo_notes()
    x = synth.render(ref, seed=1)
    full = transcribe.transcribe(x)
    part = transcribe.transcribe(x, settings=transcribe.Settings(low=60, high=84))
    assert part == [n for n in full if 60 <= n.pitch <= 84]
    assert transcribe.transcribe(x, settings=transcribe.Settings(low=90, high=108)) == \
        [n for n in full if n.pitch >= 90]
