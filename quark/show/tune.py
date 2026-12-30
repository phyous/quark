"""The duck's own tune: written and synthesised here, nobody else's notes, nothing recorded.

    uv run python -m quark.show.tune --bpm 90 107 125 --to FOLDER        # tune_90.wav ... and tune_90.json with the times of the beats
    uv run python -m quark.show.tune --check                             # can a plain beat finder hear the beat that the list of times claims?

A small grave robot hums to itself. Four voices, all of the kind its other sounds have (quark/voice.py: a sine with two soft overtones, a soft start, a tail, a little air):

    hum     the melody, closed mouth, each note scooped up to from just below
    under   a second, lower hum that moves twice a bar
    pm      a short "pm" from the lips on every beat, the first of the bar a little firmer: this is what one bobs to. No drums
    tk      a dry little click of the beak on some half beats while it walks, where its other foot comes down

In D, the old church mode with the bright sixth: solemn, not sad. 56 beats, so 37 s at 90 a minute, 31 at 107, 27 at 125. The parts of the tune are the parts of the dance (``FORM``)."""

from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np

RATE = 44100
LOW, HIGH = 85.0, 130.0  # beats a minute that it is meant for
HEAD = 0.20  # s of quiet before the first beat
TAIL = 0.9  # s after the last one, for the note to die away
EARLY = 0.010  # s: a hummed note starts so much before its beat, because it is heard as starting when it is half way up
FORM = dict(listen=(0, 4), circle=(4, 20), plant=(20, 24), sway=(24, 36), back=(36, 52), pose=(52, 56))  # from beat, to beat
BEATS = 56

# one line a bar: note, how many beats; "-" is a rest
HUM = """
A3 1.5 - .5  D4 1 - 1
D4 1 D4 .5 E4 .5 F4 1 D4 1
G4 1 F4 .5 E4 .5 F4 1 - 1
A4 1 G4 .5 F4 .5 E4 1 C4 1
D4 .5 E4 .5 F4 .5 E4 .5 D4 1.5 - .5
- 2 A3 .5 C4 .5 D4 .75 - .25
A4 .5 - .5 A4 .5 G4 .5 F4 .5 - .5 F4 .5 E4 .5
G4 .5 - .5 G4 .5 F4 .5 E4 .5 - .5 C4 .75 - .25
F4 .5 E4 .5 D4 .5 C4 .5 D4 1 - 1
D4 1 D4 .5 E4 .5 F4 1 D4 1
G4 1 F4 .5 E4 .5 F4 1 - 1
A4 1 C5 .5 A4 .5 G4 1 E4 1
F4 .5 E4 .5 D4 .5 C4 .5 D4 1.5 - .5
A3 .5 C4 .5 D4 3
"""
UNDER = """
- 4
A3 2 A3 2
B3 2 B3 2
C4 2 G3 2
A3 2 A3 2
- 2 F3 1 A3 1
C4 2 A3 2
B3 2 G3 2
A3 2 A3 2
A3 2 A3 2
B3 2 B3 2
C4 2 B3 2
A3 2 A3 2
F3 1 A3 3
"""
ROOTS = ["D3", "D3", "G3", "A3", "D3", "D3", "D3", "G3", "D3", "D3", "G3", "A3", "D3", "D3"]  # the "pm" of each bar
CLICKS = [4, 6, 8, 10, 12, 14, 16, 18, 36, 38, 40, 42, 44, 46, 48, 50]  # half a beat after these: a click


def beats(bpm: float, bars=None) -> np.ndarray:
    """When each of the 56 beats (four for each of ``bars``) falls, s from the start of the sound file."""
    return HEAD + np.arange(BEATS if bars is None else 4 * len(bars)) * 60.0 / bpm


def hertz(note: str) -> float:
    return 440.0 * 2 ** ((dict(C=-9, D=-7, E=-5, F=-4, G=-2, A=0, B=2)[note[0]] + 12 * (int(note[1]) - 4)) / 12)


def _score(text: str, bars=None):
    """(from which beat, how many beats, Hz). ``bars``: only these lines, in this order."""
    out, at, lines = [], 0.0, text.strip().splitlines()
    for k, line in enumerate(lines if bars is None else [lines[i] for i in bars]):
        w = line.split()
        for note, long in zip(w[::2], w[1::2]):
            if note != "-":
                out.append((at, float(long), hertz(note)))
            at += float(long)
        if abs(at - 4 * (k + 1)) > 1e-9:
            raise ValueError(f"bar {k} has {at - 4 * k} beats")
    return out


def _air(rng, n: int) -> np.ndarray:
    return np.convolve(rng.standard_normal(n + 24), np.ones(25) / 25.0, mode="valid")[:n] * 5.0


def _hum(f: float, s: float, rng, breath: float, start: float = 0.022, wobble: float = 0.004, fall: float = 0.35) -> np.ndarray:
    """One hummed note of ``s`` seconds."""
    t = np.arange(int(RATE * s)) / RATE
    glide = 1.0 - 0.030 * np.exp(-t / 0.028) - 0.010 * np.clip((t - s + 0.10) / 0.10, 0.0, 1.0)  # up to the note from half a tone below, and off it again at the end
    shake = 1.0 + wobble * np.clip((t - 0.18) / 0.3, 0.0, 1.0) * np.sin(2 * math.pi * 5.1 * t + rng.uniform(0, 6.28))
    a = 2 * math.pi * np.cumsum(f * glide * shake) / RATE
    tone = np.sin(a) + 0.30 * np.sin(2 * a) + 0.10 * np.sin(3 * a) + 0.035 * np.sin(5 * a)  # the fifth: a little tin
    tone = (1.0 - breath) * tone + breath * _air(rng, len(t)) * (0.6 + 0.4 * np.sin(a))
    return tone * np.minimum(t / start, 1.0) ** 1.5 * (fall + (1 - fall) * np.exp(-t / 0.35)) * np.clip((s - t) / 0.06, 0.0, 1.0)


def _pm(f: float, firm: float, rng) -> np.ndarray:
    """Lips that part: a short low note with a puff at its start."""
    s = 0.17
    t = np.arange(int(RATE * s)) / RATE
    a = 2 * math.pi * np.cumsum(f * (1.0 + 0.35 * np.exp(-t / 0.012))) / RATE
    tone = np.sin(a) + 0.65 * np.sin(2 * a) + 0.35 * np.sin(3 * a) + 0.12 * np.sin(4 * a)  # (a loudspeaker of this size gives little below 200 Hz: the overtones carry it)
    puff = _air(rng, len(t)) * np.exp(-t / 0.012)
    return firm * (tone * np.exp(-t / 0.055) + 0.35 * puff) * np.minimum(t / 0.004, 1.0) * np.clip((s - t) / 0.03, 0.0, 1.0)


def _tk(rng) -> np.ndarray:
    s = 0.030
    t = np.arange(int(RATE * s)) / RATE
    return (np.sin(2 * math.pi * 1450 * t) * np.exp(-t / 0.005) + 0.5 * np.sin(2 * math.pi * 2300 * t) * np.exp(-t / 0.003)) * np.minimum(t / 0.0008, 1.0)


def tune(bpm: float = 107.0, bars=None) -> tuple[np.ndarray, np.ndarray]:
    """(the sound, mono, -1 to 1, 44100 a second; the times of its beats, s from its start). The same every time. ``bars``: a shorter one, of these of its 14 bars (quark/show/act.py)."""
    if not LOW - 1e-9 <= bpm <= HIGH + 1e-9:
        raise ValueError(f"{bpm} beats a minute: it is written for {LOW:.0f} to {HIGH:.0f}")
    b, at, rng = 60.0 / bpm, beats(bpm, bars), np.random.default_rng(21)
    roots, n = ROOTS if bars is None else [ROOTS[i] for i in bars], len(at)
    clicks = CLICKS if bars is None else [k for k in range(4, n - 4, 2)]
    out = np.zeros(int(RATE * (at[-1] + b + TAIL)))

    def put(x, when, loud):
        i = int(round(RATE * when))
        if i < 0:
            x, i = x[-i:], 0
        n = min(len(x), len(out) - i)
        out[i:i + n] += loud * x[:n]

    for q, long, f in _score(HUM, bars):
        # (no two notes quite alike, but never out of time)
        last = q + long >= n - 1e-9
        put(_hum(f, long * b * 0.93 + (0.6 if last else 0.0), rng, breath=0.10, fall=0.5 if long > 1 else 0.35), HEAD + q * b - EARLY, 0.30 * rng.uniform(0.92, 1.05))
    for q, long, f in _score(UNDER, bars):
        put(_hum(f, long * b * 0.95, rng, breath=0.16, start=0.045, wobble=0.003, fall=0.55), HEAD + q * b - 1.5 * EARLY, 0.115)
    for k in range(n - 3):  # (the last note is hummed alone)
        put(_pm(hertz(roots[k // 4]), 1.0 if k % 4 == 0 else 0.72, rng), at[k] - 0.003, 0.30)
    for k in clicks:
        put(_tk(rng), at[k] + 0.5 * b, 0.055)
    dry = out.copy()
    for ms, g in ((7, 0.16), (13, 0.09)):  # as from inside a plastic shell (quark/voice.py MACHINE)
        d = int(RATE * ms / 1000)
        out[d:] += g * dry[:-d]
    return (0.85 * out / np.abs(out).max()).astype(np.float32), at


def write(path, bpm: float, bars=None) -> np.ndarray:
    """The tune as a wav file, and beside it a .json with the times of its beats and its parts. Gives the times."""
    x, at = tune(bpm, bars)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    Path(path).with_suffix(".json").write_text(json.dumps(dict(bpm=bpm, seconds=round(len(x) / RATE, 3), beats=[round(float(t), 4) for t in at], form=FORM)))
    return at


def heard(x: np.ndarray, lo: float = 80.0, hi: float = 160.0) -> tuple[float, np.ndarray]:
    """What a plain beat finder makes of it, knowing nothing: (beats a minute, the times at which it would tap)."""
    n, h = 1024, 220  # 5 ms
    k = np.arange(0, len(x) - n, h)
    S = np.log1p(40 * np.abs(np.fft.rfft(np.stack([x[i:i + n] for i in k]) * np.hanning(n), axis=1)))
    on = np.maximum(np.diff(S, axis=0), 0).sum(axis=1)
    on = np.maximum(on - np.convolve(on, np.ones(80) / 80, mode="same"), 0)
    _dt, best = h / RATE, (-1.0, 0.0, 0.0)
    t = (k[1:] + n / 2) / RATE  # the middle of the later window: where the rise has been seen
    for bpm in np.arange(lo, hi, 0.25):
        z = (on * np.exp(-2j * math.pi * t * bpm / 60)).sum()
        z2 = (on * np.exp(-2j * math.pi * t * 2 * bpm / 60)).sum()
        score = abs(z) + 0.5 * abs(z2)
        if score > best[0]:
            best = (score, bpm, float(np.angle(z)))
    _, bpm, a = best
    first = (-a / (2 * math.pi)) % 1.0 * 60 / bpm
    return float(bpm), np.arange(first, len(x) / RATE, 60 / bpm)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bpm", type=float, nargs="+", default=[90.0, 107.0, 125.0])
    p.add_argument("--to", type=Path, default=Path("."))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        for bpm in (85, 90, 95, 100, 107, 113, 120, 125, 130):
            x, at = tune(bpm)
            got, taps = heard(x)
            off = np.array([taps[np.argmin(np.abs(taps - t))] - t for t in at])
            print(f"{bpm} a minute, {len(x) / RATE:.1f} s: heard {got:.1f}; its taps lie {1e3 * np.median(off):+.0f} ms from the listed beats, {100 * np.mean(np.abs(off) < 0.05):.0f}% within 50 ms; "
                  f"loudest {np.abs(x).max():.2f}, mean {20 * math.log10(np.sqrt(np.mean(x ** 2))):.0f} dB")
        return
    a.to.mkdir(parents=True, exist_ok=True)
    for bpm in a.bpm:
        f = a.to / f"tune_{bpm:g}.wav"
        write(f, bpm)
        print(f)


if __name__ == "__main__":
    main()
