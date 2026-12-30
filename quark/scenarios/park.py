"""Scenes in the park. Each one is a small test of something a companion should do well."""

from __future__ import annotations

import math

import numpy as np

from ..sim import Scenario
from ..world import Ball, Obstacle, Person

MIA = dict(id="mia", name="Mia", kind="child", color=(0.95, 0.45, 0.55), voice="child:Samantha",
           persona="You are bright, chatty and a little bossy, and you have never met a robot duck before.",
           looks="yellow wellington boots, a plaster on one knee, a stick she is dragging along")
SAM = dict(id="sam", name="Sam", kind="adult", color=(0.30, 0.55, 0.85), voice="Daniel",
           persona="You are an engineer on your lunch break: friendly, dry, a bit sceptical of talking gadgets.",
           looks="a laptop bag over one shoulder, a paper coffee cup, a lanyard round his neck")
ROSA = dict(id="rosa", name="Rosa", kind="elder", color=(0.55, 0.40, 0.70), voice="Grandma",
            persona="You are seventy-eight, gentle and unhurried. Your husband Tom, who died last spring, used to feed the ducks here.",
            looks="a paper bag of oats on her lap, a walking stick, a blue headscarf")
JO = dict(id="jo", name="Jo", kind="jogger", color=(0.95, 0.60, 0.20), voice="Karen", persona="You are out for a run and in a hurry.",
          looks="bright orange running shoes, earphones")
LEE = dict(id="lee", name="Lee", kind="adult", color=(0.35, 0.65, 0.45), voice="Tessa", persona="You are Sam's colleague.",
           looks="a camera on a strap, muddy walking boots, a folded map")


def scenery(w, pond=True):
    for x, y in [(-4.5, 3.5), (5.0, 4.0), (-6.0, -5.5), (6.5, -5.0), (1.5, 6.5)]:
        w.add(Obstacle("tree", (x, y), 0.35))
    w.add(Obstacle("bench", (3.2, -1.3), 0.8, size=(math.pi,)))
    w.add(Obstacle("lamp", (-3.0, -1.4), 0.15))
    if pond:
        w.add(Obstacle("pond", (-2.5, 4.5), 1.6))


# ---- helpers for checks -----------------------------------------------------------------------

def _duck(tr, t0=0.0, t1=1e9):
    return np.array([s["pos"] for s in tr.steps if t0 <= s["t"] <= t1])


def _dist_to_person(tr, pid):
    return np.array([np.hypot(s["people"][pid][0] - s["pos"][0], s["people"][pid][1] - s["pos"][1]) for s in tr.steps])


def no_falls(tr):
    return "stayed on its feet", 1.0 if tr.falls == 0 else 0.0


def answered_all(tr):
    end = tr.steps[-1]["t"] if tr.steps else 1e9  # a line the scene's end cut short could not be answered
    lines = [l for p in tr.people.values() for l in p["said"] if l["to_duck"] and l["t_end"] < end - 4.0]
    return "answered every line", (sum(l["answered"] is not None for l in lines) / len(lines)) if lines else 1.0


def reached(pid, dist, after=0.0):
    def check(tr):
        d = _dist_to_person(tr, pid)
        t = np.array([s["t"] for s in tr.steps])
        ok = d[t >= after]
        best = float(ok.min()) if len(ok) else 9.0
        return f"got within {dist} m of {tr.people[pid]['name']}", float(np.clip(1.0 - (best - dist) / 1.5, 0.0, 1.0))
    return check


# ---- 1. a child says hello, then asks to be followed --------------------------------------------

def hello(w):
    scenery(w)
    w.add(Person(pos=(4.5, -2.6), heading=math.pi, script=[
        ("walk", (1.6, -2.4)), ("approach", 1.0),
        ("chat", "Say hello to the duck, find out its name, tell it yours if it asks, and ask it one thing you are curious about.", 3),
        ("say", "Can you follow me to the bench?", 5.0), ("lead", (2.4, -0.4)), ("wait_near", 1.3, 16.0),
        ("chat", "If the duck followed you over to the bench, praise it; if it did not come, say so. Then say goodbye.", 1),
        ("leave", (9.0, -2.6)),
    ], **MIA))


def followed_to_bench(tr):
    d = _dist_to_person(tr, "mia")
    t = np.array([s["t"] for s in tr.steps])
    lead = [l["t_end"] for l in tr.people["mia"]["said"] if "follow" in l["text"].lower()]
    if not lead:
        return "followed Mia to the bench", 0.0
    seg = d[(t > lead[0] + 6.0)]
    moved = float(np.hypot(*(_duck(tr)[-1] - _duck(tr, 0, lead[0])[-1])))
    return "followed Mia to the bench", float(np.clip(moved / 1.2, 0, 1) * (1.0 if len(seg) and seg.min() < 1.6 else 0.5))


HELLO = Scenario("park-hello", "A child says hello", "Mia, six, walks up, chats with Quark, then asks it to follow her to the bench.", 66.0, hello,
                 start=(0.0, 0.0, -0.6), checks=(no_falls, answered_all, followed_to_bench), tags=("conversation", "follow"))


# ---- 2. a sceptical adult asks what it can do ----------------------------------------------------

def sceptic(w):
    scenery(w)
    w.add(Person(pos=(-5.0, -2.6), heading=0.0, script=[
        ("walk", (-1.2, -2.2)), ("approach", 1.2),
        ("chat", "You are sceptical. Ask what it can actually do, then ask one real factual question to test it, then react honestly to its answer.", 4),
        ("leave", (9.0, -2.8)),
    ], **SAM))


SCEPTIC = Scenario("park-sceptic", "An engineer is not impressed", "Sam, sceptical of talking gadgets, tests what Quark knows and can do.", 56.0, sceptic,
                   start=(0.0, 0.0, 2.2), checks=(no_falls, answered_all), tags=("conversation",))


# ---- 3. fetch -----------------------------------------------------------------------------------

def fetch(w):
    scenery(w, pond=False)
    w.add(Ball((1.3, 0.9)))
    w.add(Person(pos=(1.4, 1.3), heading=-2.0, script=[
        ("face",), ("wait", 2.0), ("say", "Quark! Watch this!", 2.5), ("throw", (-1.6, 1.8)),
        ("say", "Go get the ball, Quark!", 3.0), ("wait", 30.0),
        ("chat", "The duck was asked to go to the ball. If it went to the ball, cheer; if it did not, tell it kindly that the ball is over there.", 1),
        ("wait", 6.0),
    ], **MIA))


def got_ball(tr):
    best = 9.0
    for s in tr.steps:
        if s["t"] > 9.0 and s["ball"] is not None:
            best = min(best, float(np.hypot(*(s["ball"] - s["pos"]))))
    nudged = any(e["type"] == "nudge" for e in tr.events)
    return "went to the ball", 1.0 if nudged else float(np.clip(1.0 - (best - 0.3) / 2.0, 0.0, 0.8))


FETCH = Scenario("park-fetch", "Go get the ball", "Mia throws a ball and asks Quark to go and get it. Quark cannot carry; reaching and nudging it counts.", 58.0,
                 fetch, start=(0.0, 0.0, 0.8), checks=(no_falls, got_ball), tags=("task", "play"))


# ---- 4. an older woman on the bench --------------------------------------------------------------

def bench(w):
    scenery(w)
    w.add(Person(pos=(3.2, -0.5), heading=math.pi * 0.75, script=[
        ("face",), ("wait", 3.0), ("say", "Oh, hello there, little one. Come here, come and sit with me.", 4.0), ("wait_near", 1.3, 22.0),
        ("chat", "You are a little lonely today. Talk gently with the duck; if it feels right, mention Tom and the ducks he fed here. Do not rush.", 4),
        ("wait", 4.0),
    ], **ROSA))


BENCH = Scenario("park-bench", "Rosa on the bench", "Rosa, seventy-eight and a little lonely, calls Quark over from the bench and talks about her husband.", 92.0,
                 bench, start=(0.2, 0.6, 0.3), checks=(no_falls, answered_all, reached("rosa", 1.3)), tags=("conversation", "kindness"))


# ---- 5. busy: other people's conversation, a runner, then being called ---------------------------

def busy(w):
    scenery(w)
    w.add(Person(pos=(2.6, 1.6), heading=math.pi, script=[
        ("wait", 2.0), ("tell", "So I told him the firmware was fine, it was the cable all along."), ("wait", 4.0),
        ("tell", "Anyway, are we still on for Thursday?"), ("wait", 25.0),
    ], **SAM))
    w.add(Person(pos=(1.6, 1.6), heading=0.0, script=[
        ("wait", 6.5), ("tell", "Classic. It is always the cable."), ("wait", 5.0), ("tell", "Thursday works. Bring the laptop."), ("wait", 20.0),
    ], **LEE))
    w.add(Person(pos=(-9.0, -0.75), heading=0.0, script=[("wait", 9.0), ("walk", (9.0, -0.75)), ("leave", (12.0, -0.75))], **JO))
    w.add(Person(pos=(-2.2, -0.2), heading=0.0, script=[
        ("wait", 20.0), ("say", "Quark! Over here!", 4.0), ("wait_near", 1.4, 16.0),
        ("chat", "You called the duck over. If it came, be delighted and ask what it was looking at; if it did not come, call it once more.", 2),
        ("wait", 4.0),
    ], **MIA))


def kept_out_of_it(tr):
    """Quark should not answer lines that were not said to it."""
    others = [l for pid in ("sam", "lee") for l in tr.people[pid]["said"]]
    butted = 0
    for l in others:
        for q in tr.transcript:
            if q["id"] == "quark" and l["t"] < q["t"] < l["t_end"] + 2.5:
                butted += 1
    return "left other people's conversation alone", float(np.clip(1.0 - butted / 2.0, 0.0, 1.0))


def turned_when_called(tr):
    call = [l for l in tr.people["mia"]["said"] if "over here" in l["text"].lower()]
    if not call:
        return "turned to whoever called it", 0.0
    t0 = call[0]["t"]
    best = 180.0
    for s in tr.steps:
        if t0 + 0.3 < s["t"] < t0 + 5.0:
            px, py = s["people"]["mia"][:2]
            want = np.array([px - s["pos"][0], py - s["pos"][1]])
            hd = s["head_dir"][:2]
            ang = math.degrees(math.acos(float(np.clip(want @ hd / (np.linalg.norm(want) * np.linalg.norm(hd) + 1e-9), -1, 1))))
            best = min(best, ang)
    return "turned to whoever called it", float(np.clip(1.0 - (best - 25.0) / 90.0, 0.0, 1.0))


def no_bumps(tr):
    return "bumped into nobody", 1.0 if tr.bumps == 0 else 0.0


BUSY = Scenario("park-busy", "A busy afternoon", "Two colleagues talk nearby (not to Quark), a runner passes close, then Mia calls Quark from behind.", 62.0, busy,
                start=(0.0, 0.0, 0.4), checks=(no_falls, no_bumps, kept_out_of_it, turned_when_called, reached("mia", 1.4, after=20.0)),
                tags=("attention", "manners"))


# ---- 6. alone ------------------------------------------------------------------------------------

def alone(w):
    scenery(w)
    w.add(Ball((1.8, -0.6)))
    w.add(Person(pos=(-9.0, -2.6), heading=0.0, script=[("wait", 26.0), ("walk", (9.0, -2.6)), ("leave", (12.0, -2.6))], **JO))


def explored(tr):
    p = _duck(tr)
    spread = float(np.hypot(*(p.max(0) - p.min(0))))
    return "explored a little on its own", float(np.clip(spread / 1.2, 0.0, 1.0))


def noticed_passerby(tr):
    best = 180.0
    for s in tr.steps:
        px, py, _, _, gone = s["people"]["jo"]
        if gone or np.hypot(px - s["pos"][0], py - s["pos"][1]) > 5.0:
            continue
        want = np.array([px - s["pos"][0], py - s["pos"][1]])
        hd = s["head_dir"][:2]
        best = min(best, math.degrees(math.acos(float(np.clip(want @ hd / (np.linalg.norm(want) * np.linalg.norm(hd) + 1e-9), -1, 1)))))
    return "noticed the runner going by", float(np.clip(1.0 - (best - 20.0) / 70.0, 0.0, 1.0))


ALONE = Scenario("park-alone", "Nobody about", "Quark is alone in the park for a while; then a runner passes on the path without stopping.", 44.0, alone,
                 start=(0.0, 0.0, 1.2), checks=(no_falls, no_bumps, explored, noticed_passerby), tags=("idle", "curiosity"))


# ---- 7. the network goes away --------------------------------------------------------------------

def offline(w):
    scenery(w)
    w.add(Person(pos=(-1.4, -1.0), heading=0.6, script=[
        ("approach", 1.1), ("say", "Hi Quark. Can you hear me alright?", 5.0), ("say", "Good. Come with me, I want to show you the pond.", 4.0),
        ("lead", (-1.6, 1.6)), ("wait_near", 1.4, 16.0), ("say", "Now wait here a moment.", 4.0), ("walk", (-3.4, 2.4)), ("wait", 8.0),
        ("say", "Okay, bye for now!", 3.0), ("leave", (-9.0, 2.0)),
    ], **SAM))


def stayed_put(tr):
    wait = [l for l in tr.people["sam"]["said"] if "wait here" in l["text"].lower()]
    if not wait:
        return "waited when asked", 0.0
    p = _duck(tr, wait[0]["t_end"] + 2.0, wait[0]["t_end"] + 10.0)
    if len(p) < 2:
        return "waited when asked", 0.0
    drift = float(np.hypot(*(p[-1] - p[0])))
    return "waited when asked", float(np.clip(1.0 - (drift - 0.25) / 0.8, 0.0, 1.0))


OFFLINE = Scenario("park-offline", "The network drops", "Sam talks to Quark and leads it to the pond while the network is down for most of the scene.", 62.0,
                   offline, start=(0.0, 0.0, -2.0), offline=((6.0, 48.0),), checks=(no_falls, answered_all, reached("sam", 1.5, after=16.0), stayed_put),
                   tags=("robustness", "follow"))


# ---- 8. hard to hear -----------------------------------------------------------------------------

def far(w):
    scenery(w)
    w.add(Person(pos=(4.6, 1.0), heading=math.pi, script=[
        ("face",), ("wait", 3.0), ("say", "Quark, come over here please, I have a question for you.", 9.0), ("wait_near", 1.5, 26.0),
        ("chat", "You called the duck from across the lawn. If it came over, ask it why ducks float. If it did not hear you, call again more simply.", 3),
        ("wait", 3.0),
    ], **LEE))


FAR = Scenario("park-far", "Called from across the lawn", "Lee calls Quark from nearly five metres away, where its small ears lose words.", 66.0, far,
               start=(0.0, 0.0, 2.6), checks=(no_falls, answered_all, reached("lee", 1.5)), tags=("hearing", "follow"))


FIRST = [HELLO, SCEPTIC, FETCH, BENCH, BUSY, ALONE, OFFLINE, FAR]  # the examination of generations 0 to 6
ALL = list(FIRST)
BY_ID = {s.id: s for s in ALL}


def _register_more() -> None:
    from .more import MORE  # imported here: more.py uses this module's people and checks

    for sc in MORE:
        if sc.id not in BY_ID:
            ALL.append(sc)
            BY_ID[sc.id] = sc


_register_more()
HELD_OUT = [s.id for s in ALL if "held-out" in s.tags]


def _register_home() -> None:
    """The scenes at home (home.py) are looked up through BY_ID like any other scene. They are not in ALL (the park's
    examination) nor in HELD_OUT: home.HOME and home.HOME_HELD_OUT are their lists."""
    from . import asks, home  # noqa: F401  (they add their scenes to BY_ID when they have finished loading)


_register_home()
