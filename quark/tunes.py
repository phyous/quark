"""Its own tunes beside the one it dances to: five short ones in different moods, written and synthesised here with the voices of quark/show/tune.py (hum, under, pm, tk). Nobody else's notes, nothing recorded.

    uv run python -m quark.tunes FOLDER        # all of them as wav files, to listen to

A bar a line: note, how many beats; "-" is a rest."""

from __future__ import annotations

import math

import numpy as np

from .show import tune as T

RATE = T.RATE
#        title                 mood words that ask for it                                       beats a minute, in a bar, times, how hard its lips (0: not at all), the root of each bar, clicks (beats of the whole)
TUNES = {
    "Under the Sofa": dict(moods="quiet slow calm soft gentle sleepy bedtime night lullaby peaceful", bpm=66, bar=3, form="ABA", pm=0.0, roots="", clicks=(), A="""
G3 2 B3 1       | D3 3
D4 2 B3 1       | G3 3
C4 2 A3 1       | E3 3
B3 2.5 - .5     | G3 3
G3 2 B3 1       | D3 3
D4 2 E4 1       | G3 3
D4 1 B3 1 A3 1  | F#3 3
G3 2.5 - .5     | D3 3""", B="""
E4 2 D4 1       | G3 3
C4 2 B3 1       | E3 3
C4 1 D4 1 E4 1  | A3 3
D4 2.5 - .5     | G3 3
E4 2 D4 1       | G3 3
C4 2 A3 1       | E3 3
B3 1 A3 1 F#3 1 | D3 3
G3 2.5 - .5     | D3 3"""),
    "Raisins": dict(moods="cheerful happy jolly fun silly lively party quick", bpm=120, bar=4, form="ABA", pm=0.8, roots="C3 D3 G3 C3 C3 F3 G3 C3 F3 D3 D3 G3 C3 D3 G3 C3 C3 F3 G3 C3", clicks=(1.5, 3.5), A="""
C4 .5 - .5 E4 .5 - .5 G4 .5 E4 .5 C4 .5 - .5   | E3 2 G3 2
D4 .5 - .5 F4 .5 - .5 A4 .5 F4 .5 D4 .5 - .5   | F3 2 A3 2
E4 .5 F4 .5 G4 .5 E4 .5 F4 .5 D4 .5 B3 .5 - .5 | G3 2 G3 2
C4 1 E4 .5 D4 .5 C4 1 - 1                      | E3 2 G3 2
G4 .5 - .5 G4 .5 A4 .5 G4 .5 E4 .5 C4 .5 - .5  | E3 2 G3 2
F4 .5 - .5 F4 .5 G4 .5 F4 .5 D4 .5 B3 .5 - .5  | A3 2 G3 2
C4 .5 D4 .5 E4 .5 F4 .5 G4 .5 - .5 B3 .5 - .5  | G3 4
C4 1.5 - 2.5                                   | E3 2 - 2""", B="""
A4 1 G4 .5 F4 .5 E4 1 - 1                      | F3 2 G3 2
F4 1 E4 .5 D4 .5 C4 1 - 1                      | A3 2 E3 2
D4 .5 E4 .5 F4 .5 D4 .5 E4 .5 F4 .5 G4 .5 E4 .5 | F3 2 G3 2
F4 .5 D4 .5 B3 .5 D4 .5 C4 1 G4 1              | G3 2 E3 2"""),
    "The Border": dict(moods="march marching proud brave solemn grand", bpm=92, bar=4, form="AA", pm=1.0, roots="D3 D3 F3 G3 F3 C3 A3 D3 " * 2, clicks=(), A="""
D4 1 D4 .75 D4 .25 F4 1 D4 1       | A3 2 A3 2
A3 1 A3 .75 A3 .25 D4 1 - 1        | F3 2 F3 2
F4 1 F4 .75 G4 .25 A4 1 F4 1       | A3 2 C4 2
E4 1 D4 .5 C4 .5 D4 1 - 1          | G3 2 F3 2
A4 1 A4 .75 G4 .25 F4 1 A4 1       | C4 2 C4 2
G4 1 G4 .75 F4 .25 E4 1 - 1        | C4 2 G3 2
F4 .5 E4 .5 D4 .5 C4 .5 A3 1 C4 1  | A3 2 F3 1 E3 1
D4 2 - 2                           | A3 2 - 2"""),
    "Rain on the Step": dict(moods="sad rain rainy wistful thoughtful lonely grey", bpm=72, bar=4, form="AA", pm=0.0, roots="", clicks=(0.5, 1.25, 2.75, 3.5), A="""
A3 1 C4 1 E4 2        | E3 4
D4 1 C4 1 B3 2        | G3 4
A3 1 C4 1 F4 1.5 E4 .5 | F3 4
E4 3 - 1              | G#3 4
F4 1 E4 1 D4 2        | A3 4
E4 1 D4 1 C4 2        | G3 4
B3 1 C4 1 D4 1 B3 1   | G#3 4
A3 3 - 1              | E3 4"""),
    "Good Morning, Pipes": dict(moods="morning bright wake sunny breakfast fresh", bpm=104, bar=4, form="AA", pm=0.6, roots="G3 C3 G3 D3 G3 C3 C3 G3 " * 2, clicks=(2.5,), A="""
D4 .5 G4 .5 A4 .5 B4 .5 A4 1 G4 1          | B3 2 D4 2
E4 .5 G4 .5 A4 .5 G4 .5 E4 1 D4 1          | C4 2 B3 2
D4 .5 E4 .5 G4 .5 A4 .5 B4 1 A4 .5 G4 .5   | B3 2 D4 2
A4 3 - 1                                   | D4 3 - 1
B4 .5 A4 .5 G4 .5 A4 .5 B4 1 D4 1          | D4 2 B3 2
G4 .5 E4 .5 D4 .5 E4 .5 G4 1 - 1           | C4 2 B3 2
E4 .5 G4 .5 A4 .5 B4 .5 A4 .5 G4 .5 E4 .5 D4 .5 | C4 2 C4 2
G4 3 - 1                                   | B3 3 - 1"""),
}
DANCE = "The One I Dance To"


def hertz(note: str) -> float:
    return T.hertz(note.replace("#", "")) * (2 ** (1 / 12) if "#" in note else 1.0)


def score(name: str) -> tuple[list, list, int]:
    """(the melody, the voice under it: (from which beat, how many beats, Hz); how many beats in all)."""
    q = TUNES[name]
    bars, voices = [r.split("|") for part in q["form"] for r in q[part].strip().splitlines()], ([], [])
    for k, bar in enumerate(bars):
        for voice, text in zip(voices, bar):
            at, w = k * q["bar"], text.split()
            for note, long in zip(w[::2], w[1::2]):
                if note != "-":
                    voice.append((at, float(long), hertz(note)))
                at += float(long)
            if abs(at - (k + 1) * q["bar"]) > 1e-9:
                raise ValueError(f"{name}, bar {k + 1}: {at - k * q['bar']} beats")
    return *voices, len(bars) * q["bar"]


def seconds(name: str) -> float:
    return len(T.beats(107.0)) * 60 / 107.0 + 1.1 if name == DANCE else score(name)[2] * 60.0 / TUNES[name]["bpm"] + T.HEAD + T.TAIL


def make(name: str) -> np.ndarray:
    """The tune, mono, 44 100 a second, as loud as the one it dances to. The same every time."""
    if name == DANCE:
        return T.tune(107.0)[0]
    q, (hum, under, n), rng = TUNES[name], score(name), np.random.default_rng(sum(map(ord, name)))
    b, out = 60.0 / q["bpm"], np.zeros(int(RATE * (n * 60.0 / q["bpm"] + T.HEAD + T.TAIL)))

    def put(x, beat, loud):
        i = int(RATE * max(T.HEAD + beat * b - T.EARLY, 0.0))
        out[i:i + len(x)] += loud * x[:len(out) - i]

    for at, long, f in hum:
        put(T._hum(f, long * b * 0.95 + (0.5 if at + long >= n - 1 else 0.0), rng, breath=0.10, start=0.022 if q["pm"] else 0.05, fall=0.5 if long > 1 else 0.35), at, 0.30 * rng.uniform(0.92, 1.05))
    for at, long, f in under:
        put(T._hum(f, long * b * 0.95, rng, breath=0.16, start=0.06, wobble=0.003, fall=0.55), at, 0.12)
    for k, root in enumerate(q["roots"].split()):
        for i in range(q["bar"]):
            put(q["pm"] * T._pm(hertz(root), 1.0 if i == 0 else 0.7, rng), k * q["bar"] + i, 0.26)
    for k in range(n // q["bar"]):
        for c in q["clicks"]:
            put(T._tk(rng), k * q["bar"] + c, 0.05 * rng.uniform(0.6, 1.2))
    dry = out.copy()
    for ms, g in ((7, 0.16), (13, 0.09)):  # as from inside a plastic shell
        out[int(RATE * ms / 1000):] += g * dry[:-int(RATE * ms / 1000)]
    return (0.85 * out / np.abs(out).max()).astype(np.float32)


if __name__ == "__main__":
    import sys
    import wave
    from pathlib import Path

    to = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    to.mkdir(parents=True, exist_ok=True)
    for name in (*TUNES, DANCE):
        x = make(name)
        with wave.open(str(to / f"{name}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes((x * 32767).astype("<i2").tobytes())
        print(f"{name}: {len(x) / RATE:.0f} s, {20 * math.log10(float(np.sqrt(np.mean(x ** 2)))):.0f} dB")
