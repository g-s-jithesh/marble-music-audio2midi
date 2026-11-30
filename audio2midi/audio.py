# SPDX-License-Identifier: GPL-3.0-or-later
"""Read audio files as mono float32 at a chosen sample rate.

WAV files are read directly; everything else (MP3, FLAC, OGG, M4A, video
files...) goes through ffmpeg, which must be on PATH for those.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import wave
from math import gcd

import numpy as np

MAX_SECONDS = 30 * 60  # longer than any song; protects memory


class AudioError(RuntimeError):
    """The file could not be read as audio."""


def _read_wav(path: str):
    with wave.open(path, "rb") as wf:
        channels, width, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        # Trust the file size, not the header: WAVs streamed through a pipe say 0xFFFFFFFF frames.
        frames = min(wf.getnframes(), os.path.getsize(path) // max(1, channels * width))
        if frames > MAX_SECONDS * rate:
            raise AudioError(f"{os.path.basename(path)} is longer than {MAX_SECONDS // 60} minutes")
        raw = wf.readframes(frames)
    raw = raw[:len(raw) - len(raw) % (channels * width)]  # a truncated file may end mid-frame
    if not raw:
        raise AudioError(f"{os.path.basename(path)} contains no audio")
    if width == 1:
        data = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        data = ints.astype(np.float32) / float(1 << 23)
    elif width == 4:
        data = np.frombuffer(raw, "<i4").astype(np.float32) / float(1 << 31)
    else:
        raise AudioError(f"unsupported WAV sample width {width}")
    return data.reshape(-1, channels).mean(axis=1), rate


def _read_ffmpeg(path: str, rate: int):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioError("reading this kind of file needs ffmpeg on PATH (or convert it to WAV first)")
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", path, "-t", str(MAX_SECONDS + 1), "-vn", "-ac", "1",
           "-ar", str(rate), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        message = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise AudioError(f"ffmpeg could not read {os.path.basename(path)}: {message[-1] if message else 'error'}")
    samples = np.frombuffer(proc.stdout, "<f4").astype(np.float32)
    if samples.size > MAX_SECONDS * rate:
        raise AudioError(f"{os.path.basename(path)} is longer than {MAX_SECONDS // 60} minutes")
    return samples, rate


def resample(samples: np.ndarray, rate: int, target: int) -> np.ndarray:
    if rate == target:
        return samples.astype(np.float32, copy=False)
    from scipy.signal import resample_poly

    g = gcd(int(rate), int(target))
    return resample_poly(samples, target // g, rate // g).astype(np.float32)


def load(path: str, rate: int = 22050) -> np.ndarray:
    """Mono float32 samples of *path* at *rate* Hz."""
    if not os.path.isfile(path):
        raise AudioError(f"no such file: {path}")
    if path.lower().endswith((".wav", ".wave")):
        try:
            samples, file_rate = _read_wav(path)
        except (wave.Error, EOFError):  # e.g. float or extensible WAV: let ffmpeg handle it
            samples, file_rate = _read_ffmpeg(path, rate)
    else:
        samples, file_rate = _read_ffmpeg(path, rate)
    if samples.size == 0:
        raise AudioError(f"{os.path.basename(path)} contains no audio")
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)  # float files can hold NaN/inf
    return resample(samples, file_rate, rate)


def write_wav(path: str, samples: np.ndarray, rate: int) -> None:
    """16-bit mono WAV (used by the tests and the demo tool)."""
    data = np.clip(np.asarray(samples, np.float64), -1.0, 1.0)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(rate))
        wf.writeframes((data * 32767.0).astype("<i2").tobytes())
