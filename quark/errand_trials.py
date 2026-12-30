"""The parts of an errand that need no language model, each measured by itself, with a stand-in brain that always answers rightly.

    uv run python -m quark.errand_trials find tell stop timer arrive [--gen 20] [--robots 20] [--first 41000] [--workers 6]

find     somebody is placed at random anywhere on the floor (standing, or on the sofa); "find NAME": how many it is with within a minute, and in all, and whether it says that it has not
         found somebody who is not there
things   the same for small things on the floor
tell     "tell NAME ..": said within earshot of them (2.6 m)
everyone "tell everyone ..", with two people about besides whoever sent it: both told
stop     walking somewhere, somebody a step or a few away calls "Stop!", or "Quark, stop!": how many stand still within 1.5 s and 6 s of the beginning of the call (critic of 2026-12-22: 18 of 40
         and 33 of 39 within 6 s for generation 18); and for an hour's worth of television, how often it is stopped by it
timer    ten minutes, from the words to the words
arrive   sent to the empty kitchen, does it notice that it is there
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "runs" / "errands"
SHOUTS = ("Stop!", "Quark, stop!")
TV = ("The weather tomorrow will be mild, with rain later in the west.", "And now over to our reporter at the harbour.", "I never said that, Margaret, and you know it.", "Two hundred and forty thousand, going once, going twice.",
      "Well, if you ask me, that boat has sailed.", "Stop! Police!", "He was last seen near the bus stop on the corner.", "They could not stop laughing at the photograph.", "Later in the programme: how to prune a rose.", "Stop it, Harold. Stop it at once.")


def _run(gen: int, sc, seed: int, respond, settings=None):
    import dataclasses

    from . import grow
    from .mind import llm
    from .sim import run

    llm.ask_json = None  # (no language model here)
    g = grow.BY_GEN[gen]
    g = dataclasses.replace(g, decider={**g.decider, **(settings or {})})
    q = grow.make_quark(g, sc, seed, True, soc=0.9)
    q.brain.respond = respond
    return run(sc, q, seed=seed, **grow.run_kwargs(g, False, home=True)), q


def _scene(build, seconds, start, **kw):
    import quark.scenarios.park  # noqa: F401
    from .scenarios.home import _scene as make

    sc = make("trial", "", "", seconds, build, start=start, checks=(), **kw)
    sc.now = "2026-12-22T10:24:00"
    return sc


def _spot(rng, on_sofa: float = 0.2):
    """Somewhere on the floor that somebody could stand, or on the sofa."""
    from .house import ROOM, STAIRS_DOWN, _in, furniture

    if rng.random() < on_sofa:
        return float(rng.uniform(-2.0, -0.6)), -2.3
    solid = [o for o in furniture() if o.solid]
    while True:
        p = float(rng.uniform(ROOM[0] + 0.3, ROOM[1] - 0.3)), float(rng.uniform(ROOM[2] + 0.3, ROOM[3] - 0.3))
        if all(o.gap(p) > 0.25 for o in solid) and not _in(STAIRS_DOWN, *p, 0.3):
            return p


def _start(rng):
    from .house import furniture

    while True:
        p = float(rng.uniform(-2.2, 1.0)), float(rng.uniform(-0.1, 1.5))
        if all(o.gap(p) > 0.3 for o in furniture() if o.solid or o.kind == "stairs_down"):
            return (*p, float(rng.uniform(-math.pi, math.pi)))


def look_for(job) -> dict:
    what, gen, seed, settings = job
    os.nice(5)
    from .mind.brain import Reply
    from .scenarios.home import ANA, SAM_H
    from .world import Person, Thing

    rng = np.random.default_rng(seed)
    at, start = _spot(rng, 0.2 if what != "things" else 0.0), _start(rng)
    asker = start[0] + 1.1 * math.cos(1.3 * seed), start[1] + 0.6 * math.sin(1.3 * seed)
    nobody = what == "nobody"

    def build(w):
        w.add(Person(pos=asker, heading=0.0, script=[("wait", 1.5), ("say", "Quark, off you go please.", 5.0), ("wait", 300.0)], **SAM_H))
        if what == "things":
            w.add(Thing("keys", "a bunch of keys on a red ring", at, see=1.6))
        elif not nobody:
            w.add(Person(pos=at, heading=float(rng.uniform(-3, 3)), script=[("wait", 300.0)], **ANA))

    plan = dict(find="find ana", nobody="find ana", things="find keys", tell='tell ana "Ana. Dinner is ready."')[what]
    asked = []

    def respond(c):
        asked.append((c.t, c.reason, c.heard))
        return Reply(sound="yes", plan=plan + "; stay") if c.reason == "heard" and len([1 for a in asked if a[1] == "heard"]) == 1 else Reply()

    tr, q = _run(gen, _scene(build, 200.0, start), seed, respond, settings)
    p = tr.plans[0] if tr.plans else {}
    t0 = p.get("t")
    T, D = np.array([s["t"] for s in tr.steps]), np.array([s["pos"] for s in tr.steps])
    gap = np.hypot(*(D - at).T)
    told = [x for x in tr.transcript if x["id"] == "quark" and "Dinner" in x["text"]]
    with_them = p.get("ok") and float(gap[np.searchsorted(T, p["t_end"])]) < (0.8 if what == "things" else 1.6)
    if what == "tell":
        with_them = bool(told and gap[np.searchsorted(T, told[0]["t"])] < 2.6)
        p = dict(p, t_end=told[0]["t"] if told else None)
    return dict(what=what, seed=seed, ok=bool(with_them) if not nobody else p.get("ok") is False and p.get("why") == "nowhere", secs=None if t0 is None or p.get("t_end") is None else round(p["t_end"] - t0, 1), at=at, start=start,
                falls=tr.falls, bumps=tr.bumps, said=p.get("words"), why=p.get("why"))


def everyone(job) -> dict:
    """"tell everyone", with two people somewhere on the floor besides whoever sent it: how many of them it has told within 140 s, and whether it says that it has told more than it has."""
    what, gen, seed, settings = job
    os.nice(5)
    from .mind.brain import Reply
    from .scenarios.home import ANA, SAM_H, THEO
    from .world import Person

    rng = np.random.default_rng(seed)
    start = _start(rng)
    who = dict(ana=_spot(rng, 0.2), theo=_spot(rng, 0.2))

    def build(w):
        w.add(Person(pos=(start[0] + 1.1 * math.cos(1.3 * seed), start[1] + 0.6 * math.sin(1.3 * seed)), heading=0.0, script=[("wait", 1.5), ("say", "Quark, off you go please.", 5.0), ("wait", 300.0)], **SAM_H))
        for d_, k in ((ANA, "ana"), (THEO, "theo")):
            w.add(Person(pos=who[k], heading=float(rng.uniform(-3, 3)), script=[("wait", 300.0)], **d_))

    n = []

    def respond(c):
        n.append(c.reason)
        return Reply(sound="yes", plan='tell everyone "Dinner is ready."; go you; stay') if c.reason == "heard" and n.count("heard") == 1 else Reply()

    tr, q = _run(gen, _scene(build, 200.0, start), seed, respond, settings)
    T, D = np.array([s["t"] for s in tr.steps]), np.array([s["pos"] for s in tr.steps])
    lines = [x["t"] for x in tr.transcript if x["id"] == "quark" and "Dinner" in x["text"]]
    p = tr.plans[0] if tr.plans else {}
    at = {k: next((round(t - p["t"], 1) for t in lines if math.hypot(*(D[np.searchsorted(T, t)] - np.array(who[k]))) < 2.6), None) for k in who}
    claims = [k for k in who if k.capitalize() in (p.get("words") or "")]
    return dict(what=what, seed=seed, ok=all(x is not None for x in at.values()), secs=max((x for x in at.values() if x is not None), default=None), at=at, lines=len(lines), false=[k for k in claims if at[k] is None], falls=tr.falls, bumps=tr.bumps, said=p.get("words"), who=who, start=start,
                end=None if p.get("t_end") is None else round(p["t_end"] - p["t"], 1))


def child(job) -> dict:
    """Sent across the room with a small child standing in the way: does it get there, in what time, and how near does it come to him?"""
    what, gen, seed, settings = job
    os.nice(5)
    from .mind.brain import Reply
    from .scenarios.home import LEO, SAM_H
    from .world import Person

    rng = np.random.default_rng(seed)
    start, to = [((-0.8, 1.2, -1.6), (-1.9, -0.5)), ((-2.2, 0.6, 0.0), (0.7, 0.6)), ((0.8, 0.9, 3.1), (-1.9, -0.5)), ((-1.9, 0.9, -1.2), (0.7, 0.5))][seed % 4]
    f, side = rng.uniform(0.35, 0.65), rng.uniform(-0.2, 0.2)
    v = np.array(to) - np.array(start[:2])
    at = np.array(start[:2]) + f * v + side * np.array([-v[1], v[0]]) / np.hypot(*v)

    def build(w):
        w.add(Person(pos=(start[0] - 0.7, start[1] + 0.5), heading=0.0, script=[("wait", 1.5), ("say", "Quark, off you go please.", 5.0), ("wait", 300.0)], **SAM_H))
        w.add(Person(pos=tuple(at), heading=float(rng.uniform(-3, 3)), script=[("wait", 300.0)], **LEO))

    n = []

    def respond(c):
        n.append(c.reason)
        return Reply(sound="yes", plan=f"go {to[0]},{to[1]}; stay") if c.reason == "heard" and n.count("heard") == 1 else Reply()

    tr, q = _run(gen, _scene(build, 80.0, start), seed, respond, settings)
    p = tr.plans[0] if tr.plans else {}
    D = np.array([s["pos"] for s in tr.steps])
    return dict(what=what, seed=seed, ok=bool(p.get("ok")), secs=None if p.get("t_end") is None else round(p["t_end"] - p["t"], 1), near=round(float(np.hypot(*(D - at).T).min()), 2), falls=tr.falls, bumps=tr.bumps, said=p.get("words"))


def stop(job) -> dict:
    what, gen, seed, settings = job
    os.nice(5)
    word, how, far, tv = what
    from .house import Floor
    from .mind.brain import Reply
    from .scenarios.home import SAM_H
    from .world import Person

    def build(w):
        w.add(Person(pos=(0.3, 0.9) if not far else (0.9, 2.2), heading=3.6, script=[("wait", 1.5), ("say", "Quark, go to the front door.", 4.0), ("wait", 4.0), ("say", word, 8.0), ("wait", 60.0)], **SAM_H))
        if tv:
            w.add(Person(id="tv", name="The television", kind="adult", voice="Daniel", pos=(0.1, -2.5), unseen=True, script=[x for k in range(12) for x in (("tell", TV[k % 5]), ("wait", 0.6))]))

    calls = []

    def respond(c):
        calls.append((round(c.t, 1), c.reason, c.heard))
        if c.reason != "heard":
            return Reply()
        if sum(x[1] == "heard" for x in calls) == 1:
            return Reply(sound="yes", plan="go front_door; go dock; go front_door") if how == "plan" else Reply(sound="yes", goal="goto", target="front_door")
        return Reply(goal="stay")

    tr, q = _run(gen, _scene(build, 40.0, (-0.2, 0.7, 0.3), floor=Floor()), seed, respond, settings)
    said = tr.people["sam"]["said"]
    T, P = np.array([s["t"] for s in tr.steps]), np.array([s["pos"] for s in tr.steps])
    if len(said) < 2:
        return dict(what=what, seed=seed, walking=False)
    t1 = said[1]["t"]
    v = np.hypot(*(P[15:] - P[:-15]).T) / 0.3  # over 0.3 s
    k = T[:-15] >= t1
    tm, vm = T[:-15][k] - t1, v[k]
    n = int(6 / tr.dt)
    halt = next((float(tm[i]) for i in range(len(tm)) if (vm[i : i + n] < 0.05).all() and len(vm[i:]) >= int(5 / tr.dt)), None)
    j = int(np.searchsorted(T, t1))
    before = float(np.hypot(*(P[j] - P[max(j - 50, 0)])))
    return dict(what=what, seed=seed, walking=before > 0.05, halt=halt, metres=round(float(np.hypot(*(P[min(j + 500, len(P) - 1)] - P[j]))), 2), calls=calls[:4])


def television(job) -> dict:
    """Ten minutes of television while it goes to and fro: how often it is stopped, or made to pause. The real rate of the word on television: work/gen20 and STOPS."""
    what, gen, seed, settings = job
    os.nice(5)
    from .mind.brain import Reply
    from .scenarios.home import SAM_H
    from .world import Person

    lines = [x for k in range(150) for x in (("tell", TV[(k * 7 + seed) % len(TV)]), ("wait", 0.8))]

    def build(w):
        w.add(Person(pos=(0.9, 1.6), heading=3.6, script=[("wait", 1.5), ("say", "Quark, patrol, please.", 4.0), ("wait", 700.0)], **SAM_H))
        w.add(Person(id="tv", name="The television", kind="adult", voice="Daniel", pos=(0.1, -2.5), unseen=True, script=[("wait", 12.0), *lines]))

    n = [0]

    def respond(c):
        n[0] += 1
        return Reply(plan="12(go front_door; go rug); stay") if n[0] == 1 or c.reason == "done" else Reply()

    tr, q = _run(gen, _scene(build, 600.0, (-0.6, 0.7, 0.3)), seed, respond, settings)
    words = [u["text"] for u in tr.transcript if u["id"] == "tv"]
    return dict(what=what, seed=seed, stopped=sum(p.get("why") == "stopped" for p in tr.plans), minutes=10.0, stops_said=sum(w.lower().startswith("stop") for w in words))


def timer(job) -> dict:
    what, gen, seed, settings = job
    os.nice(5)
    from .mind.brain import Reply
    from .scenarios.home import ANA
    from .world import Person

    rng = np.random.default_rng(seed)
    start = _start(rng)
    secs = (120, 300, 600)[seed % 3]
    how = ("plan", "wait", "again")[(seed // 3) % 3]  # as it is meant to be; the old way, which used to lie; the brain's own reminder

    def build(w):  # she asks, and goes somewhere else
        w.add(Person(pos=(start[0] + 1.0, start[1] + 0.3), heading=3.6, script=[("wait", 1.5), ("say", "Quark, tell me when it is time.", 4.0), ("walk", _spot(rng, 0.0)), ("wait", 900.0)], **ANA))

    said = []

    def respond(c):
        said.append((round(c.t, 1), c.reason, c.heard))
        if c.reason == "heard":
            if how == "again":
                r = Reply(say="Right.")
                r.again_in, r.again_raw, r.next = 90.0, float(secs), "say the time is up"
                return r
            return Reply(say="Right.", plan=f'timer {secs} "Ana. That is your time."' if how == "plan" else f'wait {secs}; go you; say "Ana. That is your time."')
        if c.reason == "timer":
            return Reply(plan='tell ana "Ana. That is your time."')
        if c.reason == "done" and "plan ends before" in (c.heard or ""):
            return Reply(plan=f'timer {secs} "Ana. That is your time."')
        return Reply()

    tr, q = _run(gen, _scene(build, secs + 75.0, start), seed, respond, settings)
    T, D = np.array([s["t"] for s in tr.steps]), np.array([s["pos"] for s in tr.steps])
    A = np.array([s["people"]["ana"][:2] for s in tr.steps])
    lines = [x["t"] for x in tr.transcript if x["id"] == "quark" and "your time" in x["text"]]
    asked = tr.people["ana"]["said"][0]["t_end"]
    near = [t for t in lines if np.hypot(*(D - A)[np.searchsorted(T, t)]) < 2.6]
    return dict(what=what, seed=seed, how=how, secs=secs, first=round(lines[0] - asked, 1) if lines else None, heard=round(near[0] - asked, 1) if near else None, early=bool(lines and lines[0] - asked < 0.95 * secs), falls=tr.falls)


def arrive(job) -> dict:
    what, gen, seed, settings = job
    os.nice(5)
    from .mind.brain import Reply
    from .scenarios.home import SAM_H
    from .world import Person

    rng = np.random.default_rng(seed)
    start, told = _start(rng), []

    def build(w):
        w.add(Person(pos=(start[0] - 0.9, start[1] + 0.4), heading=0.0, script=[("wait", 1.5), ("say", "Quark, go to the kitchen.", 4.0), ("wait", 300.0)], **SAM_H))

    def respond(c):
        told.append((round(c.t, 1), c.reason, c.heard))
        return Reply(goal="goto", target="kitchen", sound="yes") if c.reason == "heard" else Reply()

    tr, q = _run(gen, _scene(build, 90.0, start), seed, respond, settings)
    t = next((x[0] for x in told if x[1] == "arrived" and "kitchen" in x[2]), None)
    return dict(what=what, seed=seed, ok=t is not None, t=t)


JOBS = dict(find=look_for, nobody=look_for, things=look_for, tell=look_for, timer=timer, arrive=arrive, everyone=everyone, child=child)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+")
    ap.add_argument("--gen", type=int, default=20)
    ap.add_argument("--robots", type=int, default=20)
    ap.add_argument("--first", type=int, default=41000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--set", default="")
    a = ap.parse_args()
    st = json.loads(a.set) if a.set else None
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = range(a.first, a.first + a.robots)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for w in a.what:
            if w == "stop":
                kinds = [(s, h, f, tv) for s in SHOUTS for h in ("goal", "plan") for f in (0, 1) for tv in (0, 1)]
                R = pool.map(stop, [(k, a.gen, s, st) for k in kinds for s in seeds], chunksize=1)
                for s in SHOUTS:
                    for tv in (0, 1):
                        v = [r for r in R if r["what"][0] == s and r["what"][3] == tv and r["walking"]]
                        h = [r["halt"] for r in v]
                        print(f"stop: {s:13s} {'television on' if tv else 'quiet':13s} walking when called {len(v)}; still within 1.5 s of the beginning of the call {sum(x is not None and x <= 1.5 for x in h)}, 2 s {sum(x is not None and x <= 2.0 for x in h)}, "
                              f"6 s {sum(x is not None and x <= 6 for x in h)}; median {np.median([x for x in h if x is not None]):.2f} s; went on (median) {np.median([r['metres'] for r in v]):.2f} m, most {max(r['metres'] for r in v):.2f}", flush=True)
            elif w == "television":
                R = pool.map(television, [(w, a.gen, s, st) for s in seeds], chunksize=1)
                print("television:", sum(r["stopped"] for r in R), "stops in", sum(r["minutes"] for r in R), "min, with", sum(r["stops_said"] for r in R), "stops said by it", flush=True)
            else:
                R = pool.map(JOBS[w], [(w, a.gen, s, st) for s in seeds], chunksize=1)
                if w == "timer":
                    for h in ("plan", "wait", "again"):
                        v = [r for r in R if r["how"] == h]
                        print(f"timer ({h}): {len(v)}; said early {sum(r['early'] for r in v)}; never {sum(r['first'] is None for r in v)}; first said off by {[None if r['first'] is None else round(r['first'] - r['secs'], 1) for r in v]}; heard by her off by {[None if r['heard'] is None else round(r['heard'] - r['secs'], 1) for r in v]}", flush=True)
                elif w == "arrive":
                    print(f"arrive: {sum(r['ok'] for r in R)} of {len(R)} told that they were there", flush=True)
                else:
                    ok = [r["secs"] for r in R if r["ok"]]
                    print(f"{w}: {len(ok)} of {len(R)}, within a minute {sum(x <= 60 for x in ok)}; median {np.median(ok) if ok else None} s, longest {max(ok, default=None)}; falls {sum(r['falls'] for r in R)}, bumps {sum(r['bumps'] for r in R)}", flush=True)
                    for r in R:
                        if not r["ok"]:
                            print("    ", {k: v for k, v in r.items() if k not in ("what", "ok")}, flush=True)
            (OUT / f"trial_{w}_{a.gen}.json").write_text(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    os.environ.setdefault("QUARK_NEXT", "1")
    main()
