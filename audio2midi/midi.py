# SPDX-License-Identifier: GPL-3.0-or-later
"""Notes and a small Standard MIDI File writer and reader (no dependencies)."""

from __future__ import annotations

import os
import struct
import tempfile
from dataclasses import dataclass
from typing import Iterable, List

TICKS_PER_BEAT = 480


@dataclass(frozen=True)
class Note:
    """One note: start and end in seconds, MIDI pitch (60 = middle C) and velocity 1-127."""

    start: float
    end: float
    pitch: int
    velocity: int = 80

    @property
    def duration(self) -> float:
        return self.end - self.start


def _vlq(value: int) -> bytes:
    value = int(value)
    if value < 0:
        raise ValueError("negative delta time")
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def _text_event(kind: int, text: str) -> bytes:
    raw = text.encode("utf-8")
    return b"\x00\xff" + bytes([kind]) + _vlq(len(raw)) + raw


def _track_body(notes, ticks_per_second, name, program, channel):
    notes = sorted(notes, key=lambda n: (n.pitch, n.start))
    for note in notes:
        if not (isinstance(note.pitch, int) and 0 <= note.pitch <= 127):
            raise ValueError(f"pitch {note.pitch!r} is not a MIDI pitch (0-127)")
        if not (note.start >= 0.0 and note.end >= note.start):
            raise ValueError(f"note {note} has a negative or reversed time")
    # One key cannot sound twice at once in MIDI (readers pair note-offs first in, first out):
    # end a note where the next one on the same key begins.
    tidy = []
    for note in notes:
        if tidy and tidy[-1].pitch == note.pitch and note.start - tidy[-1].start < 0.002:
            last = tidy[-1]  # the same note twice: keep one, the louder and longer
            tidy[-1] = Note(last.start, max(last.end, note.end), last.pitch, max(last.velocity, note.velocity))
            continue
        if tidy and tidy[-1].pitch == note.pitch and tidy[-1].end > note.start:
            last = tidy[-1]
            tidy[-1] = Note(last.start, note.start, last.pitch, last.velocity)
        tidy.append(note)
    events = []  # (tick, order, bytes): note-offs before note-ons at the same tick
    for note in tidy:
        on = max(0, int(round(note.start * ticks_per_second)))
        off = max(on + 1, int(round(note.end * ticks_per_second)))
        vel = max(1, min(127, int(note.velocity)))
        events.append((on, 1, bytes([0x90 | channel, note.pitch, vel])))
        events.append((off, 0, bytes([0x80 | channel, note.pitch, 0])))
    events.sort(key=lambda e: (e[0], e[1]))
    body = _text_event(0x03, name) + b"\x00" + bytes([0xC0 | channel, program & 0x7F])
    last = 0
    for tick, _, data in events:
        body += _vlq(tick - last) + data
        last = tick
    return body + b"\x00\xff\x2f\x00"


def midi_bytes(notes: Iterable[Note] = (), *, bpm: float = 120.0, name: str = "Transcription",
               program: int = 0, tracks=None) -> bytes:
    """A type-1 MIDI file: a tempo track, then one track holding *notes*, or one per entry of
    *tracks*, a list of (name, notes, program) (each on its own channel)."""
    if not 4.0 <= bpm <= 1000.0:
        raise ValueError("bpm must be between 4 and 1000")
    tempo = int(round(60_000_000 / bpm))  # microseconds per beat, as stored in the file
    ticks_per_second = TICKS_PER_BEAT * 1e6 / tempo  # from the stored tempo, so times read back exactly

    meta = _text_event(0x03, "Tempo") + b"\x00\xff\x51\x03" + tempo.to_bytes(3, "big")
    meta += b"\x00\xff\x58\x04\x04\x02\x18\x08"  # 4/4
    meta += b"\x00\xff\x2f\x00"
    if tracks is None:
        tracks = [(name, notes, program)]
    if not 1 <= len(tracks) <= 15:
        raise ValueError("between 1 and 15 tracks")
    bodies = [_track_body(list(t_notes), ticks_per_second, t_name, t_program, channel if channel < 9 else channel + 1)
              for channel, (t_name, t_notes, t_program) in enumerate(tracks)]  # skip the drum channel

    def chunk(cid, payload):
        return cid + struct.pack(">I", len(payload)) + payload

    header = struct.pack(">HHH", 1, 1 + len(bodies), TICKS_PER_BEAT)
    return chunk(b"MThd", header) + chunk(b"MTrk", meta) + b"".join(chunk(b"MTrk", b) for b in bodies)


def write_midi(path: str, notes: Iterable[Note] = (), **kwargs) -> None:
    """Write *notes* to *path* atomically (a half-written file never replaces a good one)."""
    data = midi_bytes(notes, **kwargs)
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".audio2midi-", suffix=".mid", dir=folder)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        try:  # mkstemp makes the file private; give it the mode a normal new file would get
            mode = os.stat(path).st_mode & 0o777
        except OSError:
            umask = os.umask(0)
            os.umask(umask)
            mode = 0o666 & ~umask
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_midi(path: str) -> List[Note]:
    """Notes of a MIDI file (tempo changes honoured). Enough to check our own output and simple files."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] != b"MThd":
        raise ValueError("not a MIDI file")
    fmt, ntracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE time division is not supported")
    pos = 8 + struct.unpack(">I", data[4:8])[0]
    raw_events = []  # (tick, kind, payload)
    for track in range(ntracks):
        if data[pos:pos + 4] != b"MTrk":
            raise ValueError("bad track chunk")
        length = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        p, end = pos + 8, pos + 8 + length
        tick, status = 0, 0
        while p < end:
            delta = 0
            while True:
                byte = data[p]
                p += 1
                delta = (delta << 7) | (byte & 0x7F)
                if not byte & 0x80:
                    break
            tick += delta
            byte = data[p]
            if byte & 0x80:
                status = byte
                p += 1
            if status == 0xFF:
                kind = data[p]
                p += 1
                n = 0
                while True:
                    b = data[p]
                    p += 1
                    n = (n << 7) | (b & 0x7F)
                    if not b & 0x80:
                        break
                if kind == 0x51:
                    raw_events.append((tick, "tempo", int.from_bytes(data[p:p + 3], "big")))
                p += n
            elif status in (0xF0, 0xF7):
                n = 0
                while True:
                    b = data[p]
                    p += 1
                    n = (n << 7) | (b & 0x7F)
                    if not b & 0x80:
                        break
                p += n
            else:
                size = 1 if status & 0xF0 in (0xC0, 0xD0) else 2
                payload = data[p:p + size]
                p += size
                if status & 0xF0 in (0x80, 0x90):
                    on = status & 0xF0 == 0x90 and payload[1] > 0
                    raw_events.append((tick, "on" if on else "off", (status & 0x0F, payload[0], payload[1])))
        pos = end
    raw_events.sort(key=lambda e: (e[0], e[1] != "tempo", e[1] == "on"))
    seconds, last_tick, tempo = 0.0, 0, 500_000
    open_notes, notes = {}, []
    for tick, kind, value in raw_events:
        seconds += (tick - last_tick) * tempo / 1e6 / division
        last_tick = tick
        if kind == "tempo":
            tempo = value
        elif kind == "on":
            open_notes.setdefault(value[:2], []).append((seconds, value[2]))
        elif open_notes.get(value[:2]):
            start, vel = open_notes[value[:2]].pop(0)
            notes.append(Note(start, seconds, value[1], vel))
    return sorted(notes, key=lambda n: (n.start, n.pitch))
