"""Open paired household rehearsals, no paid calls. python -m quark.turn_trials

Give BOTH versions the desired gesture as the delayed brain reply, even with
damaged words. This favours the old robot. Measure whether it moves *in time*
and whether the hands-off part stays quiet. This is a timing test, not a vote.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from . import grow
from .errand_trials import _scene
from .mind.brain import Reply
from .scenarios.home import MIA_H
from .sim import run
from .world import Person

GAMES = [
    [("Quark, you're the dragon!", "wonder"), ("Quark, now you're a mouse.", "shy"), ("Quark, again!", "shy")],
    [("Quark, be the detective.", "curious"), ("Quark, pretend to sleep.", "sleepy"), ("Quark, look surprised!", "surprised")],
    [("Quark, play the waiter.", "nod"), ("Quark, be my lookout!", "listening"), ("Quark, this time you're a pirate.", "tilt")],
    [("Quark, act like a puppy!", "happy"), ("Quark, now you're a giant.", "wonder"), ("Quark, pretend to be a rabbit.", "shy")],
]
QUIET = [("Quark, be quiet. Let me think.", None), ("Quark, stop!", None)]


def evening(gen, seed, game, take=None, lines=None):
    lines = lines or GAMES[game] + QUIET
    script = [("wait", 2.0)]
    for text, _ in lines:
        script.extend([("tell", text), ("wait", 4.0)])
    script.append(("wait", 200.0))

    def build(world):
        world.add(Person(pos=(1.2, 0.4), heading=3.14, script=script, **MIA_H))

    sc = _scene(build, 6.0 + 6.5 * len(lines), (0.0, 0.0, 0.0))
    sc.now = "2026-12-25T16:00:00"
    g = grow.BY_GEN[gen]
    q = grow.make_quark(g, sc, seed, False, soc=0.9)
    q.diary.ask = None

    def answer(c):
        # Match the distinctive words, irrespective of lost names or punctuation.
        if c.reason == "heard":
            for line, pose in lines:
                if pose and line.split()[-1].strip(".!,").lower() in (c.heard or "").lower():
                    return Reply(emote=pose)
        return Reply()

    q.brain = SimpleNamespace(respond=answer)
    tr = run(sc, q, seed=seed, take=take, **grow.run_kwargs(g, False, home=True))
    heard = [x for x in tr.transcript if x["id"] == MIA_H["id"]]
    assert [x["text"] for x in heard] == [x for x, _ in lines]
    marks = []
    for i, ((_, pose), x) in enumerate(zip(lines, heard)):
        end = x["t_end"]
        next_line = heard[i+1]["t"] if i+1 < len(heard) else sc.seconds
        acts = [a for a in tr.acts if end - 0.03 <= a["t"] < next_line]
        latency = next((a["t"] - end for a in acts if a["name"] == pose), None)
        marks.append(dict(want=pose, seconds=round(latency, 3) if latency is not None else None,
                          fast=int(latency is not None and latency <= 0.5), repeats=max(0, len(acts)-1),
                          intrusions=sum(a.get("local") is not None for a in acts) if not pose else 0))
    if take:
        f = Path(take) / "take.json"
        meta = json.loads(f.read_text())
        meta.update(build=g.home_build, acts=tr.acts, marks=marks)
        f.write_text(json.dumps(meta, indent=2))
    return dict(gen=gen, seed=seed, game=game, marks=marks, falls=tr.falls, bumps=tr.bumps, stairs=tr.stairs,
                asked=sum(c["reason"] == "heard" for c in tr.brain_calls))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("work/gen24/turns.json"))
    args = parser.parse_args()
    rows = []
    for i in range(len(GAMES) * args.rounds):
        for gen in (23, 24):
            r = evening(gen, 24000 + i, i % len(GAMES))
            rows.append(r)
            print(gen, i, [m["seconds"] for m in r["marks"]], r["falls"], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(rows, indent=1))
    for gen in (23, 24):
        data = [r for r in rows if r["gen"] == gen]
        print(gen, {k: sum(m[k] for r in data for m in r["marks"]) for k in ("fast", "repeats", "intrusions")},
              {k: sum(r[k] for r in data) for k in ("asked", "falls", "bumps", "stairs")})
