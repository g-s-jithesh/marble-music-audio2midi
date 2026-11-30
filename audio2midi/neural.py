# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional engine: Spotify's Basic Pitch neural network, when it is installed.

``pip install basic-pitch`` (it brings TensorFlow or ONNX Runtime; at the time of writing it
needs Python 3.11 or older and numpy < 2). The built-in engine needs none of that.
"""

from __future__ import annotations

from .midi import Note


def available() -> bool:
    try:
        import basic_pitch  # noqa: F401
    except Exception:  # not installed, or installed but broken (e.g. numpy 2 with old TensorFlow)
        return False
    return True


def transcribe_file(path: str, onset_threshold: float = 0.5, min_note: float = 0.05,
                    low: int = 21, high: int = 108) -> list:
    """Notes from an audio file with Basic Pitch."""
    try:
        from basic_pitch.inference import predict
    except Exception as exc:
        raise RuntimeError(
            "the neural engine needs Basic Pitch: pip install basic-pitch "
            f"(Python 3.11 or older, numpy < 2). Import failed with: {exc}") from exc
    hz = lambda pitch: 440.0 * 2.0 ** ((pitch - 69) / 12.0)  # noqa: E731
    _, pm, _ = predict(
        path,
        onset_threshold=max(0.05, min(0.95, onset_threshold)),
        minimum_note_length=max(10.0, min_note * 1000.0),
        minimum_frequency=hz(low) * 0.97,
        maximum_frequency=hz(high) * 1.03,
    )
    notes = [Note(float(n.start), float(n.end), int(n.pitch), int(n.velocity))
             for inst in pm.instruments for n in inst.notes if low <= n.pitch <= high]
    return sorted(notes, key=lambda n: (n.start, n.pitch))
