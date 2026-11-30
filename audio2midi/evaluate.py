# SPDX-License-Identifier: GPL-3.0-or-later
"""Score a transcription against the right answer (note onsets, like mir_eval's onset-only metric)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Score:
    precision: float
    recall: float
    f1: float
    matched: int
    found: int
    expected: int
    timing_error: float  # mean |onset error| of the matched notes, seconds

    def __str__(self):
        return (f"F1 {self.f1:.3f} (precision {self.precision:.3f}, recall {self.recall:.3f}; "
                f"{self.matched}/{self.expected} notes, {self.found} found, "
                f"timing {self.timing_error * 1000:.1f} ms)")


def score(found, expected, tolerance: float = 0.05, octave_ok: bool = False) -> Score:
    """Greedy one-to-one matching of notes with the same pitch whose onsets are within *tolerance*."""
    found = sorted(found, key=lambda n: n.start)
    expected = sorted(expected, key=lambda n: n.start)
    used = [False] * len(found)
    matched, errors = 0, []
    lo = 0
    for ref in expected:
        while lo < len(found) and found[lo].start < ref.start - tolerance:
            lo += 1
        best, best_err = None, None
        j = lo
        while j < len(found) and found[j].start <= ref.start + tolerance:
            same = found[j].pitch == ref.pitch or (octave_ok and (found[j].pitch - ref.pitch) % 12 == 0)
            if not used[j] and same:
                err = abs(found[j].start - ref.start)
                if best is None or err < best_err:
                    best, best_err = j, err
            j += 1
        if best is not None:
            used[best] = True
            matched += 1
            errors.append(best_err)
    precision = matched / len(found) if found else (1.0 if not expected else 0.0)
    recall = matched / len(expected) if expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Score(precision, recall, f1, matched, len(found), len(expected),
                 sum(errors) / len(errors) if errors else 0.0)
