"""What the duck's ears make of what is said to it, from generation 20 on: words are taken for other words, as speech recognisers do, and nothing marks them.

Until then the simulated ear lost a word here and there, wrote "..." where it had, and never misheard. The figures here are from an experiment (work/gen20, tables in quark/lists/heard.json):
169 lines from the errands list, six synthetic voices, a room's echo, noise like the duck's own gears and a television at several levels, read by Whisper large-v3-turbo, a better
recogniser than runs on the duck and about as good as what it can reach over the network. Real people mumble, and real children are worse: on a real duck expect more, not less.

    level   somebody talking to the duck: 62 dB at a metre; in a living room it falls by only 4 dB to three metres, because the echo does not fall
    noise   the duck standing: next to none. Its gears, 10 cm from the microphones: 52 dB (a guess: no servo has been measured). A television 58 dB at a metre
    errors  by how far the voice is above the noise, for grown-ups and children; six in seven are another word, one in seven is gone without a trace; now and then the whole line is
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

VOICE, GEARS, TV, ROOM = 62.0, 52.0, 58.0, 1.6  # dB, dB, dB; m: from here on the echo is louder than the voice itself
_table: dict | None = None


def table() -> dict:
    global _table
    if _table is None:
        _table = json.loads((Path(__file__).parent / "lists" / "heard.json").read_text())
    return _table


def level(at_1_m: float, far: float) -> float:
    return at_1_m + 10 * math.log10((1.0 / max(far, 0.3) ** 2 + 1.0 / ROOM**2) / (1.0 + 1.0 / ROOM**2))


def _rate(who: str, what: str, above: float, k: str) -> float:
    """From the table, between its columns: how often a word goes wrong ("words"), or a whole line ("lines")."""
    t = table()[who]
    x = sorted((float(a), v[k]) for a, v in t[what].items())
    x.append((30.0, t["quiet"][k]))
    return float(np.interp(above, [a for a, _ in x], [b for _, b in x]))


def misheard(word: str, rng) -> str:
    """Another word that sounds like it."""
    w = word.strip(",.!?;:'\"").lower()
    t = table()
    pick = t["pairs"].get(w) if rng.random() < 0.5 else None
    pick = pick or t["near"].get(w) or t["near"].get(w.rstrip("s")) or t["pairs"].get(w)
    if not pick:
        return ""
    x = pick[int(rng.integers(len(pick)))]
    return (x.capitalize() if word[:1].isupper() else x) + (word[-1] if word[-1] in ",.!?" else "")


def hear(text: str, rng, child: bool, far: float, busy: float, tv: float | None = None) -> tuple[str, float]:
    """(what it understands, how sure of it the recogniser is, 0 to 1). ``busy``: for how much of the line its own gears were going. ``tv``: how far off a television talks (m), or None."""
    who = "child" if child else "adult"
    voice = level(VOICE, far)
    quiet = table()[who]["quiet"]
    p = [quiet["words"] + 0.02 * max(far - 3.0, 0.0)]
    line = quiet["lines"]
    gears = _rate(who, "motors", voice - GEARS, "words")
    if tv is not None:
        p[0] = max(p[0], _rate(who, "tv", voice - level(TV, tv), "words"))
        line = max(line, _rate(who, "tv", voice - level(TV, tv), "lines"))
    line = max(line, busy * _rate(who, "motors", voice - GEARS, "lines"))
    if rng.random() < line:
        return "...", 0.0
    out, wrong = [], 0
    for w in text.split():
        q = max(p[0], gears) if rng.random() < busy else p[0]
        if rng.random() < q:
            wrong += 1
            x = "" if rng.random() < 0.15 else misheard(w, rng)
            if x:
                out.append(x)
        else:
            out.append(w)
    n = max(len(text.split()), 1)
    return " ".join(out) or "...", 0.0 if not out else 1.0 - 0.5 * wrong / n  # (a recogniser suspects about half of its mistakes)
