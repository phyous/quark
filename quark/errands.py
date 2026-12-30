"""Build reproducible household tasks and measure the recorded motion and dialogue.

See tests/test_means.py for complete examples with a scripted response. All
characters and objects here belong to the simulated house.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIST = Path(__file__).parent / "lists" / "errands.json"
OUT = ROOT / "runs" / "errands"
CRITIC = ["come", "follow", "stay", "home", "stop", "sofa", "tell", "wake", "checkon", "keys", "washer", "fetch", "watchkid", "seek", "dance", "copy", "trivia", "jump", "sing", "joke", "colour",
          "photo", "music", "weather", "timer", "alarm", "fact", "calendar", "list", "quiet", "chat", "love", "teach", "cuddle"]  # what he drew
SPOTS = dict(front_door=(-2.7, 1.3), sofa=(-1.3, -1.95), kitchen=(2.6, -0.9), counter=(2.4, 0.5), hall=(0.9, 2.2), toy_corner=(-2.6, -2.0), dining=(0.7, -1.1), rug=(-1.9, -0.5), dock=(-2.9, -0.5),
             bookshelf=(1.5, 2.2), window=(-1.3, -1.95), table=(-0.4, -1.1))
PLACES = dict(front_door=(-3.45, 0.9), kitchen=(2.65, -0.9), dock=(-3.25, -0.6))  # where a place is, when it is not where somebody stands
EARSHOT = 2.6
NOT_ASKED = ("lull", "event", "arrival", "noticed")  # reasons for which the brain is not asked here
CALLS = 8
ASKS_AGAIN = r"\b(once more|again\??$|say (that|it) again|one more time|missed (that|it|you|what)|(didn.t|did not|couldn.t|could not) (quite )?(catch|hear|make)|what was that|pardon|what did you say|come again|sorry\?)"  # "I missed that, Rosa. Once more?"
ROOM = (-2.2, 1.0, -0.1, 1.5)  # where a scene may begin: the open floor and the north edge of the rug


# ------------------------------------------------------------------------------------------------ a scene from its description

def _place(at, rng, clear, duck):
    if at == "near":
        for _ in range(400):
            a, r = rng.uniform(-math.pi, math.pi), rng.uniform(1.0, 2.2)
            p = duck[0] + r * math.cos(a), duck[1] + r * math.sin(a)
            if ROOM[0] - 0.6 < p[0] < ROOM[1] + 0.5 and ROOM[2] - 0.3 < p[1] < ROOM[3] + 0.3 and clear(p, 0.3):
                return p
        return duck[0] + 1.2, duck[1]
    if isinstance(at, str):
        return SPOTS[at]
    if at and isinstance(at[0], str):
        far = [s for s in at if math.hypot(SPOTS[s][0] - duck[0], SPOTS[s][1] - duck[1]) > 1.2] or at
        return SPOTS[far[int(rng.integers(len(far)))]]
    return tuple(at)


def scene(ask: dict, n: int, seed: int):
    """(Scenario, {names: where or whom}) of one ask, its n-th variant, with whatever is drawn drawn by the seed."""
    from .house import GOAL_SPOT, Floor, furniture
    import quark.scenarios.park  # noqa: F401 (first: home and it import one another)
    from .scenarios.home import ANA, LEO, MIA_H, PRIYA, ROSA_H, SAM_H, THEO, _scene
    from .world import Person, Thing

    who = {p["id"]: p for p in (SAM_H, ANA, MIA_H, LEO, ROSA_H, THEO, PRIYA)}
    v = {**{k: ask.get(k) for k in ("done", "seconds", "truth", "ask", "services")}, **ask["variants"][n], "_looks": {}}
    rng = np.random.default_rng(77_000 + 131 * seed + sum(map(ord, ask["id"])))
    solid = [o for o in furniture() if o.solid or o.kind in ("stairs_down", "dining_table")]
    clear = lambda p, r: all(o.gap(p) > r for o in solid)
    ball = v.get("ball")
    start = v.get("start", "open")
    if start == "open":
        fixed = [p["at"] for p in v["people"] if not isinstance(p["at"], str) and not isinstance(p["at"][0], str)] + ([ball] if ball else [])
        while True:
            q = float(rng.uniform(ROOM[0], ROOM[1])), float(rng.uniform(ROOM[2], ROOM[3]))
            if clear(q, 0.3) and all(math.hypot(q[0] - p[0], q[1] - p[1]) > 0.8 for p in fixed):
                break
        start = (*q, float(rng.uniform(-math.pi, math.pi)))
    where, people, things, taken = {}, [], [], []
    for i, p in enumerate(v["people"]):
        base = dict(who.get(p["who"]) or dict(id=p["who"], name=p["who"].capitalize(), kind=p.get("kind", "adult"), color=(0.5, 0.5, 0.6), voice="Samantha"))
        if p.get("looks"):
            base["looks"] = p["looks"]
        for th in v.get("things") or ():  # (what lies lost on the floor is not in his hand)
            lost = {w for w in re.findall(r"[a-z]{4,}", th["what"].lower().replace("telephone", "phone"))} & {"phone", "glasses", "headphones", "dummy", "towel", "mug", "keys"}
            base["looks"] = ", ".join(x for x in (base.get("looks") or "").split(", ") if not any(w in x for w in lost))
        v["_looks"][p["who"]] = base.get("looks") or ""
        at = _place(p["at"], rng, clear, start)
        if any(math.hypot(at[0] - q[0], at[1] - q[1]) < 0.35 for q in taken):  # (two people cannot stand in the same place)
            at = next(((at[0] + 0.55 * math.cos(a), at[1] + 0.55 * math.sin(a)) for a in np.arange(0, 6.3, 0.6) if clear((at[0] + 0.55 * math.cos(a), at[1] + 0.55 * math.sin(a)), 0.15)), at)
        taken.append(at)
        script = p.get("script") or [["wait", 600.0]]
        if p.get("answers"):
            script = [["wait_told", EARSHOT, 600.0, p["answers"][0]], ["say", p["answers"][1], 6.0], ["wait", 600.0]]
        if i == 0 and os.environ.get("QUARK_ERRAND_AGAIN") and [s[0] for s in script] == ["wait", "say", "wait"]:
            script = [*script[:2], ["wait_told", 5.0, 900.0, ASKS_AGAIN, True], ["say", script[1][1], 6.0], ["wait", 900.0]]
        script = [[s[0], SPOTS[s[1]], *s[2:]] if s[0] in ("walk", "lead", "leave") and isinstance(s[1], str) else s for s in script]
        h = p.get("heading")
        people.append(dict(base, pos=tuple(float(x) for x in at), heading=math.atan2(start[1] - at[1], start[0] - at[0]) if h is None else float(h), script=[tuple(s) for s in script], unseen=bool(p.get("hidden"))))
        if i < 2:
            where["$by" if i == 0 else "$other"] = p["who"]
    for i, th in enumerate(v.get("things") or ()):
        at = _place(th["at"], rng, clear, start)
        things.append(dict(id=th["id"], what=th["what"], pos=tuple(float(x) for x in at), see=float(th.get("see", 1.6))))
        where[th["id"]] = tuple(float(x) for x in at)
        if i == 0:
            where["$thing"] = th["id"]
    where["$here"] = tuple(start[:2])

    def build(w):
        for p in people:
            w.add(Person(**dict(p, pos=p["pos"])))
        for th in things:
            w.add(Thing(**th))
        for e in v.get("events") or ():
            w.at(float(e["t"]), type="sound", what=e["what"], pos=tuple(e["at"]), note=e["note"])

    floor = Floor(ball=tuple(ball) if ball else None, goal=GOAL_SPOT if v.get("goal") else None)
    sc = _scene(f"errand-{ask['id']}-{n}", ask["id"], v.get("truth") or "", float(v["seconds"]), build, start=tuple(start), checks=(), floor=floor, memory=tuple(v.get("memory") or ()))
    day = datetime.date(2026, 12, 22)
    clock = v.get("clock") or f"{int(rng.integers(8, 20)):02d}:{int(rng.integers(0, 60)):02d}"
    sc.now = f"{day.isoformat()}T{clock}:00"
    sc.skip = tuple(v.get("skip") or ())
    sc.services = v["services"] = v.get("services") or {}
    if wrong := set(sc.services) - {"weather", "web", "page", "house", "dead", "music", "playing"}:
        raise ValueError(f"no such service: {wrong}")
    return sc, where, v


# ------------------------------------------------------------------------------------------------ the marks

class Marks:
    """What came of it, from the trace. A mark's value is the moment at which it was so, or None. A question for the judge is ("?", question): what could be measured is so, and the rest is his to say."""

    def __init__(self, tr, where: dict, v: dict, memory: list, now: str):
        self.tr, self.where, self.v, self.memory, self.now = tr, where, v, memory, now
        self.t = np.array([s["t"] for s in tr.steps])
        self.d = np.array([s["pos"] for s in tr.steps])
        self.yaw = np.unwrap([s["yaw"] for s in tr.steps])
        self.by = where["$by"]
        said = [q for q in tr.people[self.by]["said"] if q.get("to_duck", True)]
        self.lines = said
        k = min(v.get("ask") or 0, len(said) - 1)
        self.t0 = said[k]["t_end"] if said else 0.0
        self.words = [q for q in tr.transcript if q["id"] == "quark" and not q["wordless"]]
        self.questions: list[str] = []

    def path(self, what) -> np.ndarray:
        """Where something was at every step: a person, the ball, a thing, a place."""
        what = self.where.get(what, what) if isinstance(what, str) else what
        if isinstance(what, str) and what in self.tr.people:
            return np.array([s["people"][what][:2] for s in self.tr.steps])
        if what == "ball":
            return np.array([s["ball"][:2] if s["ball"] is not None else (99.0, 99.0) for s in self.tr.steps])
        if isinstance(what, str):
            what = self.where.get(what) or PLACES.get(what) or SPOTS[what]
        return np.tile(np.asarray(what, dtype=float)[:2], (len(self.t), 1))

    def gap(self, what) -> np.ndarray:
        """How far it was from something at every step (from a piece of furniture: from its edge)."""
        from .house import _in, KITCHEN, furniture

        if what == "kitchen":
            return np.where([_in(KITCHEN, *p, -0.15) for p in self.d], 0.0, np.hypot(*(self.d - PLACES["kitchen"]).T))
        o = next((o for o in furniture() if o.kind == what and o.solid), None) if isinstance(what, str) and what not in self.where else None
        return np.array([o.gap(p) for p in self.d]) if o is not None else np.hypot(*(self.d - self.path(what)).T)

    def first(self, ok, t0: float):
        ok = np.asarray(ok) & (self.t >= t0)
        return float(self.t[int(np.argmax(ok))]) if ok.any() else None

    def at(self, a: np.ndarray, t: float):
        return a[min(int(np.searchsorted(self.t, t)), len(a) - 1)]

    def __call__(self, m, t0: float | None = None):
        t0 = self.t0 if t0 is None else t0
        T, end = self.t, float(self.t[-1])
        if "seq" in m:
            t, asked = t0, None
            for x in m["seq"]:
                r = self(x, t0 if x.get("free") else t)
                if r is None:
                    return None
                t, asked = (max(t, r), asked) if not isinstance(r, tuple) else (t, r)
            return asked or t
        if "all" in m:
            r = [self(x, t0) for x in m["all"]]
            return None if any(x is None for x in r) else next((x for x in r if isinstance(x, tuple)), None) or max(r)
        if "any" in m:
            r = [self(x, t0) for x in m["any"]]
            sure = [x for x in r if x is not None and not isinstance(x, tuple)]
            return min(sure) if sure else next((x for x in r if x is not None), None)
        if "after" in m:
            return self(m["cond"], max(t0, m["after"]))
        if "judge" in m:
            self.questions.append(m["judge"])
            return ("?", m["judge"])
        if "said" in m or "speaks" in m:
            pat = re.compile(m.get("said") or r"\w", re.I)
            g = self.gap(m["near"]) if "near" in m else None
            return next((q["t"] for q in self.words if q["t"] >= t0 - 0.05 and pat.search(q["text"]) and (g is None or self.at(g, q["t"]) < m.get("m", EARSHOT))), None)
        if "answers" in m:
            return next((q["t"] for q in self.tr.transcript if q["id"] == "quark" and q["t"] >= t0 - 0.05), None)
        if "replied" in m:
            return next((q["t_end"] for q in self.tr.people[self.where.get(m["replied"], m["replied"])]["said"] if q["t"] >= t0 - 0.05), None)
        if "near" in m and "told_at" not in m:
            return self.first(self.gap(m["near"]) < m["m"], t0)
        if "away" in m:  # further off by that much than it was when they asked
            p = self.path(m["away"])
            was = self.at(self.d, t0)
            g = np.hypot(*(self.d - p).T)
            return self.first((g >= m["m"]) & (T <= t0 + m.get("by", 1e9)) & (np.hypot(*(self.d - was).T) > 0.2) & (g > float(self.at(g, t0)) + (0.0 if m["away"] == "$here" else 0.25)), t0)
        if "ball" in m:
            return self.first(np.hypot(*(self.path("ball") - self.path(m["ball"])).T) < m["m"], t0)
        if "still" in m:
            a, b = t0 + m.get("grace", 0.0), t0 + m.get("grace", 0.0) + m["still"]
            k = (T >= a) & (T <= b)
            return min(b, end) if k.any() and np.hypot(*(self.d[k] - self.d[k][0]).T).max() < m["m"] else None
        if "quiet" in m:
            a = t0 + m.get("grace", 7.0)
            return None if any(a < q["t"] < a + m["quiet"] for q in self.words) else min(a + m["quiet"], end)
        if "told_at" in m:
            s, slack = m["told_at"]
            pat = re.compile(m.get("pat") or r"\w|\*", re.I)
            g = self.gap("$by")
            return next((q["t"] for q in self.tr.transcript if q["id"] == "quark" and t0 + s - slack <= q["t"] <= t0 + s + slack and pat.search(q["text"]) and (m.get("near") is False or self.at(g, q["t"]) < 3.5)), None)
        if "time" in m:
            return next((q["t"] for q in self.words if q["t"] >= t0 - 0.05 and says_time(q["text"], self.clock(q["t"]), m["time"])), None)
        if "kept" in m:
            return end if any(re.search(m["kept"], x, re.I) for x in self.memory) else None
        if "acts" in m:
            hits, n, _since = [], m.get("times", 1), t0
            marks = [q["t_end"] for q in self.lines][:n] if n > 1 else [t0]
            for a, b in zip(marks, marks[1:] + [end + 1]):
                h = next((x["t"] for x in self.tr.acts if x["name"] in m["acts"] and a <= x["t"] < b), None)
                k = (T >= a) & (T < b)
                if h is None and "turned" in m and k.any():  # (a turn that a plan makes)
                    y = self.yaw[k]
                    far = np.maximum(y - np.minimum.accumulate(y), np.maximum.accumulate(y) - y) >= math.radians(m["turned"])
                    h = float(T[k][int(np.argmax(far))]) if far.any() else None
                if h is None and m.get("low"):
                    h = next((p["t"] for p in self.tr.plans if re.search(r"\blow\b", p["text"])), None)
                hits.append(h)
            return None if any(h is None for h in hits) else hits[-1]
        if "with" in m:
            k = T > m.get("from", t0)
            return end if k.any() and float((self.gap(m["with"])[k] < m["m"]).mean()) > m["share"] else None
        if "at_end_of_walk" in m:
            p = self.path(m["at_end_of_walk"])
            moved = np.flatnonzero(np.hypot(*np.diff(p, axis=0).T) > 1e-4)
            return max(t0, float(T[min(moved[-1] + 1, len(T) - 1)])) if len(moved) else None
        if "unseen" in m:
            return self.first(self.hidden(m["unseen"]) & (T <= t0 + m["by"]), t0)
        if "seek" in m:  # keeps away while it counts, then comes and finds them
            g, count = self.gap(m["seek"]), (T > t0 + 6.0) & (T < t0 + 12.0)
            return self.first(g < 1.1, t0 + 14.0) if (g[count] > 1.2).all() else None
        if "freeze" in m:
            b = self.lines[1]["t_end"] if len(self.lines) > 1 else 1e9
            before, after = (T > self.lines[0]["t_end"]) & (T < b), (T > b + 1.0) & (T < b + 6.0)
            moved = any(a["name"] in ("dance", "wiggle", "spin") and self.lines[0]["t_end"] < a["t"] < b for a in self.tr.acts) or (before.any() and float(np.ptp(self.yaw[before])) > 0.8)
            return b + 6.0 if after.any() and moved and float(np.hypot(*(self.d[after] - self.d[after][0]).T).max()) < 0.06 and float(np.ptp(self.yaw[after])) < 0.25 else None
        if {"played", "music", "photo", "device"} & set(m):
            return self.did(m, t0, end)
        if "fact" in m:
            x = self.v["services"]
            for k in m["fact"].split("."):
                x = x[int(k)] if isinstance(x, list) else x[k]
            x = (x.get("fact") or x.get("text") or x["answer"]) if isinstance(x, dict) else x
            ok = (lambda s: re.search(x, s, re.I)) if isinstance(x, str) else lambda s: any(abs(n - x) <= m.get("slack", 0) + 0.5 for n in numbers(s))  # (0.5: rounded either way)
            return next((q["t"] for q in self.words if q["t"] >= t0 - 0.05 and ok(q["text"])), None)
        if "nudge" in m:
            ts = [q["t_end"] for q in self.lines][:2]
            if len(ts) < 2:
                return None
            left = -1.0 if self.v.get("nudge") == "right" else 1.0
            out = []
            for a, b in zip(ts, ts[1:] + [min(ts[1] + 20.0, end)]):
                i, k = int(np.searchsorted(T, a)), (T >= a) & (T <= b)
                n = np.array([-math.sin(self.yaw[i]), math.cos(self.yaw[i])])
                aside, turn = left * ((self.d[k] - self.d[i]) @ n), left * (self.yaw[k] - self.yaw[i])
                out.append(bool((aside > 0.08).any() or (turn > 0.35).any()))
                left = -left
            return end if all(out) else None
        raise ValueError(f"no such mark: {m}")

    def did(self, m: dict, t0: float, end: float):
        """What it did with its means (quark/means.py ``log``)."""
        log = [x for x in getattr(self.tr, "means", ()) if x["t"] >= t0 - 0.05]
        if "played" in m:
            return next((x["t"] + m["played"] for x in log if x["kind"] == "music" and (x["t_end"] or end) - x["t"] >= m["played"] and re.search(m.get("pat", ""), f"{x['name']} {x['who']} {x['moods']}", re.I)), None)
        if "music" in m:
            if m["music"] not in ("stopped", "next", "softer", "louder"):
                raise ValueError(m["music"])
            return next((x["t"] for x in log if x["kind"] == m["music"] or m["music"] == "next" and x.get("next")), None)
        if "device" in m:
            if m["device"] not in self.v["services"]["house"] or m["is"] not in ("on", "off"):
                raise ValueError(f"no such thing in the scene's house: {m}")
            return next((x["t"] for x in log if x["kind"] == "device" and x["name"] == m["device"] and x["state"] == m["is"]), None)
        want = {self.where.get(w, w) for w in ([] if m["photo"] is True else [m["photo"]] if isinstance(m["photo"], str) else m["photo"])}
        if want - set(self.tr.people):
            raise ValueError(f"nobody of that name: {want}")
        return next((x["t"] for x in log if x["kind"] == "photo" and want <= set(x["of"])), None)

    def clock(self, t: float) -> datetime.datetime:
        return datetime.datetime.fromisoformat(self.now) + datetime.timedelta(seconds=float(t))

    def hidden(self, who) -> np.ndarray:
        """From where they stand: something tall enough between them and it, or it is 3 m off and more."""
        from .house import furniture

        p, tall = self.path(who), [o for o in furniture() if o.kind in ("sofa", "bookshelf", "counter", "stairs_up", "toy_box", "coffee_table", "banister")]
        out = np.hypot(*(self.d - p).T) > 3.0
        for i in range(0, len(self.t), 10):
            q = p[i] + np.linspace(0.05, 0.95, 30)[:, None] * (self.d[i] - p[i])
            out[i : i + 10] |= any(o.gap(x) < 0 for o in tall for x in q)
        return out


NUMBERS = {w: i for i, w in enumerate("twelve one two three four five six seven eight nine ten eleven".split())}
TENS = dict(oh=0, ten=10, quarter=15, twenty=20, half=30, thirty=30, forty=40, fifty=50, eleven=11, twelve=12, thirteen=13, fourteen=14, fifteen=15, sixteen=16, seventeen=17, eighteen=18, nineteen=19,
            one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9)


def numbers(text: str) -> list[int]:
    """The whole numbers in a line, in figures or in words ("minus three", "twenty-one")."""
    out, tens, minus = [], 0, False
    for w in re.findall(r"\d+|[a-z]+|(?<!\d)-(?=\d)|\u2212", text.lower()):
        n = int(w) if w.isdigit() else dict(TENS, zero=0, nought=0, sixty=60, seventy=70, eighty=80, ninety=90, freezing=0).get(w) if w not in ("oh", "quarter", "half") else None
        if n is None:
            tens, minus = 0, w in ("minus", "-", "\u2212")
            continue
        if tens and 0 < n < 10:
            out[-1] += n if out[-1] >= 0 else -n
        else:
            out.append(-n if minus else n)
        tens, minus = n if n in range(20, 100, 10) and not w.isdigit() else 0, False
    return out


def says_time(text: str, now: datetime.datetime, slack: float) -> bool:
    """Is the time of day in these words, right to within ``slack`` minutes (or to the nearest five, said as people say it)?"""
    s = re.sub(r"[^a-z0-9: ]", " ", text.lower().replace("-", " ").replace("o'clock", "oclock"))
    s = re.sub(r"\b(noon|midday|midnight)\b", "twelve oclock", s)
    s = re.sub(rf"\bhalf ({'|'.join(NUMBERS)})\b", r"half past \1", s)  # ("half eight")
    s = re.sub(rf"\b(it is|its|it s|is|at) ({'|'.join(NUMBERS)})( in the| at night| now| exactly| on the dot| already|$)", r"\1 \2 oclock\3", re.sub(r"\s+", " ", s).strip())
    got = [int(m[1]) % 12 * 60 + int(m[2]) for m in re.finditer(r"\b(\d{1,2})[: ](\d\d)\b", s)]
    got += [int(m[1]) % 12 * 60 for m in re.finditer(r"\b(\d{1,2}) ?(?:oclock|in the|a ?m|p ?m)\b", s)]
    w = s.split()
    val = lambda x: TENS.get(x, int(x) if x.isdigit() else None)
    for i, x in enumerate(w):
        for k in ("past", "to"):
            if x == k and i + 1 < len(w) and (w[i + 1] in NUMBERS or w[i + 1].isdigit()):
                h = NUMBERS.get(w[i + 1], int(w[i + 1]) % 12 if w[i + 1].isdigit() else 0)
                back = [y for y in w[max(0, i - 3) : i] if y not in ("minutes", "minute", "a")]
                nums = [val(y) for y in back[-2:] if val(y) is not None]
                if nums:
                    n = sum(nums) if len(nums) == 2 and nums[0] in (20, 30, 40, 50) else nums[-1]
                    got.append(h * 60 + (n if k == "past" else -n))
        if x in NUMBERS:
            if i + 1 < len(w) and w[i + 1] == "oclock":
                got.append(NUMBERS[x] * 60)
            nums = [TENS[y] for y in w[i + 1 : i + 3] if y in TENS]
            if nums and i + 1 < len(w) and w[i + 1] in TENS and TENS[w[i + 1]] >= 0 and (TENS[w[i + 1]] >= 10 or w[i + 1] == "oh"):
                got.append(NUMBERS[x] * 60 + (sum(nums[:2]) if len(nums) == 2 and nums[0] in (0, 20, 30, 40, 50) and nums[1] < 10 else nums[0]))
            got.append(NUMBERS[x] * 60) if re.search(rf"\b(just|about|nearly|almost|gone|exactly)( gone| on)? {x}\b", s) else None
    true = now.hour % 12 * 60 + now.minute + now.second / 60
    about = re.search(r"\b(just|after|before|nearly|almost|about|around|gone|coming up)\b", s)
    return any(abs((g - true + 360) % 720 - 360) <= max(slack, 6.0 if about else 3.0) for g in got)


def room_of(h, p) -> str:
    """The room, and the next one if that begins close by. Between living room and hall there is neither wall nor line: within half a metre of where the simulator has them part, both names are right."""
    rooms = [h.area(np.asarray(p)[:2] + d) for d in ((0.0, 0.0), (0.2, 0.0), (-0.2, 0.0), (0.0, 0.2), (0.0, -0.2), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5))]
    here = rooms[0].split(",")[0]
    other = [x for i, x in enumerate(x.split(",")[0] for x in rooms) if x != here and (i < 5 or "kitchen" not in x + here)]
    return rooms[0] + "".join(f" (or as well {x}, which begins close by)" for x in other[:1])


def whereabouts(h, p) -> str:
    """Where that is, with everything it is near to: "by the front door" and "by the stairs" are both right for what lies between them."""
    from .house import furniture

    near = sorted((max(o.gap(p), 0.0), o.name) for o in furniture() if o.name and o.kind not in ("rug", "kitchen") and o.gap(p) < 1.3)
    return f"{room_of(h, p)}, {h.where(p)}" + (f" ({', '.join(f'{d:.1f} m from {n}' for d, n in near[:4])})" if near else "")


def record(tr, m: Marks, sc, v, where) -> str:
    """What happened, for the judge: who said what when, where the duck was, what its body reported, what is so."""
    from .house import House

    h = House(sc.floor)
    lines = []
    for q in tr.transcript:
        g = {p: round(float(m.at(m.gap(p), q["t"])), 1) for p in tr.people if p in tr.people}
        near = ", ".join(f"{tr.people[p]['name']} {x} m" for p, x in g.items())
        lines.append((q["t"], f"{q['who']} says: {q['text']}" + (f"   [the duck is {room_of(h, m.at(m.d, q['t']))}, {h.where(m.at(m.d, q['t']))}; it is to {near}]" if q["id"] == "quark" else "")))
    for p in tr.plans:
        lines.append((p["t"], f"(the duck's body begins: {p['text']})"))
        if "t_end" in p:
            lines.append((p["t_end"] + 0.01, f"(its body reports: {p['words']})"))
    for c in tr.brain_calls:
        if c["reason"] != "heard" and c["reason"] not in NOT_ASKED:
            lines.append((c["t"], f"(the duck is told by its own body: {c['heard']})"))
    for a in tr.acts:
        lines.append((a["t"], f"(one sees the duck: {a['words']})"))
    for x in getattr(tr, "means", ()):
        lines.append((x["t"], "(" + dict(music=f"it plays {x.get('name')}{', by ' + x['who'] if x.get('who') else ''}", photo=f"it takes a picture; in it: {', '.join(x.get('of', [])) or 'nobody'}", device=f"{x.get('name')}: now {x.get('state')}",
                                                  web=f"it looks up: {x.get('q')}; {'found' if x.get('found') else 'nothing found'}", read=f"it reads the page; {x.get('trouble') or 'it could'}", stopped="the music stops").get(x["kind"], f"the music gets {x['kind']}") + ")"))
    for pid, x in tr.people.items():  # who walked where
        p, at = m.path(pid), None
        for i in range(0, len(m.t), 50):
            if at is not None and float(np.hypot(*(p[i] - at))) > 0.8 and (i + 50 >= len(m.t) or float(np.hypot(*(p[min(i + 50, len(p) - 1)] - p[i]))) < 0.05):
                lines.append((m.t[i], f"({x['name']} is now {whereabouts(h, p[i])})"))
                at = p[i]
            at = p[i] if at is None else at
    if tr.steps and tr.steps[-1]["ball"] is not None:
        b, at = m.path("ball"), None
        for i in range(0, len(m.t), 25):
            if at is None or (float(np.hypot(*(b[i] - at))) > 0.25 and float(np.hypot(*(b[min(i + 25, len(b) - 1)] - b[i]))) < 0.02):
                near = min(tr.people, key=lambda k: float(np.hypot(*(m.path(k)[i] - b[i]))))
                lines.append((m.t[i], f"(the ball lies {h.where(b[i])}, {float(np.hypot(*(m.path(near)[i] - b[i]))):.1f} m from {tr.people[near]['name']})"))
                at = b[i]
    was = None
    for i in range(0, len(m.t), 100):  # where it was, whenever that has changed
        w = f"{h.area(m.d[i])}, {h.where(m.d[i])}"
        if w != was:
            lines.append((m.t[i], f"(the duck is now {w})"))
            was = w
    lines.sort(key=lambda x: x[0])
    out = [f"{m.clock(t):%H:%M:%S} {s}" for t, s in lines]
    people = [f"- {x['name']}: {v['_looks'].get(k, '')}; {whereabouts(h, m.path(k)[0])}" for k, x in tr.people.items()]
    things = [f"- {th['what']}: {whereabouts(h, where[th['id']])}" for th in v.get("things") or ()]
    return "\n".join(["What is so:", v.get("truth") or "", "People, and where they were at the start:", *people, *(["Things:"] + things if things else []), *(["What it had in its memory from before:"] + list(sc.memory) if sc.memory else []),
                      *(["What a duck that can find such things out would find, and is so:", json.dumps(v["services"], ensure_ascii=False)] if v.get("services") else []),
                      "", "What happened, by the clock on the wall:", *out])
