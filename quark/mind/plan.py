"""Plans: a few moves, one after the other, that the brain writes after its words and the body carries out (generation 18).

    go sofa; ring coffee_table 2 left; 4(ahead 0.6; turn 90); say "Done."; stay

The owner asked for a walk round the coffee table and nothing happened, because the brain could only choose among nine goals. A goal
for every request would never end. So there are a few dependable moves, a floor plan the brain can reason with, and this language to
put them together. The brain never steers: it writes the whole plan, the body checks it, carries it out and reports once.

The parser follows the Playground plan language. Run its synthetic cases in tests/fixtures/plans.json
or try a plan in the simulated house.

    uv run --frozen python -m quark.mind.plan
    uv run --frozen python -m quark.mind.plan "go open; 4(ahead 0.6; turn 90)"

``Runner`` is the executor: it lives in the decider, works out from what the robot knows where each place is, and walks with
quark/mind/skills.py. Its report: ok or not, which step, why (blocked stuck fell lost time cannot unknown long), and the same in plain words.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .. import means as M
from ..house import THRESHOLD
from ..senses import wrap
from .skills import Aim, Spot, near_name

WINDOW = (-1.3, -3.0, 1.4)  # where the window is (quark/sim.py looks there too)

ACTS = ["nod", "shake", "tilt", "wiggle", "bow", "wonder", "droop", "perk", "peck", "dance", "curious", "listening", "happy", "shy", "sad", "surprised", "thinking", "sleepy"]
NOISES = ["hello", "yes", "no", "happy", "sad", "curious", "uhoh", "sleepy", "thanks"]
WHEN = ["you_move", "you_speak", "you_near", "ball_still", "ball_in"]
AFTER = ["stay", "free", "follow", "explore", "rest", "fetch"]
GAZE = ["up", "down", "left", "right", "around"]
WAYS = dict(left="left", right="right", other="other", anticlockwise="left", counterclockwise="left", clockwise="right")
TIMES = dict(once=1, twice=2, thrice=3)
WRITTEN, COUNTED = 24, 60  # (the sheet says twelve; a figure that grows takes more, and is not to lose its end)

_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)$")
_PLACE = re.compile(r"^(?:([a-z][a-z0-9_]*)(?:([+-])([+-]?[\d.]+),([+-]?[\d.]+))?|([+-]?[\d.]+),([+-]?[\d.]+))$")


# ------------------------------------------------------------------------------------------- the Playground plan language

def _num(s: str) -> float:
    return float(s) if _NUM.match(s) else math.nan


def _tidy(v: float):
    """A number as it is written in the JSON: whole ones without a point."""
    return int(v) if float(v).is_integer() else float(v)


def _plain(v: float) -> str:
    return str(_tidy(math.floor(v * 100 + 0.5) / 100 + 0.0))


def place(word: str, known=lambda i: True) -> str:
    """A place as it is always written: an id, "x,y", "id+x,y", "behind:id" or "between:id,id"; "" if it is none."""
    named = re.match(r"^(behind|between)[:_](\w+)(?:,(\w+))?$", word.lower())
    if named:
        a, b = (place(x, known) if x else "" for x in (named[2], named[3]))
        return (f"behind:{a}" if a and not b else "") if named[1] == "behind" else f"between:{a},{b}" if a and b else ""
    m = _PLACE.match(word.lower())
    if not m:
        return ""
    if m[5] is not None:
        x, y = _num(m[5]), _num(m[6])
        return "" if math.isnan(x + y) else f"{_plain(x)},{_plain(y)}"
    i = m[1]
    if i not in ("you", "here", "start") and not known(i):
        if not known(f"room_{i}"):
            return ""
        i = f"room_{i}"
    if m[3] is None:
        return i
    x, y = _num(m[3]) * (-1 if m[2] == "-" else 1), _num(m[4])
    if math.isnan(x + y):
        return ""
    return f"{i}+{_plain(x)},{_plain(y)}" if x or y else i


def _pieces(text: str) -> list[str]:
    out, depth, quoted, start = [], 0, False, 0
    for i in range(len(text) + 1):
        c = text[i] if i < len(text) else None
        if c == '"':
            quoted = not quoted
        elif quoted and c is not None:
            continue
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        if c is None or (c in ";\n" and depth <= 0 and not quoted):
            s = text[start:i].strip()
            if s:
                out.append(s)
            start = i + 1
    return out


# The most that can be asked of a step (from generation 20 on). More is never cut to this in silence ("wait 600; say ..." once said "That's your ten
# minutes" after twenty seconds): the plan ends before it, and the brain is told ("over").
MOST = dict(wait=100, look=100, low=100, until=60, repeat=12, ring=5, turn=1800, ahead=5, back=5, side=3, say=160, timer=86400, steps=COUNTED)


def _named(s: str) -> str:
    """Whoever is meant, as an id would be written: "Uncle Theo" is uncle_theo."""
    return re.sub(r"^_|_$", "", re.sub(r"[\W_]+", "_", re.sub(r"^the ", "", s.strip().lower())))[:40]


def _length(x: str) -> float:
    m = re.match(r"^(\d+\.?\d*|\.\d+)(s|secs?|m|mins?|h)?$", x)
    return math.nan if not m else float(m[1]) * (60 if (m[2] or "").startswith("m") else 3600 if m[2] == "h" else 1)


def parse(text: str, known=lambda i: True, acts=ACTS, noises=NOISES, strict: bool = False, means: bool = False) -> dict:
    """The plan's steps and what made no sense: dict(steps=[...], bad=[...]). ``strict`` (generation 20 on; ROOM's parser is always so): a number that is
    too much ends the plan before that step, with over="wait 100"; and there are timer, find and tell. Without it such a number is cut down, as until then. ``means`` (generation 22 on): and
    what stands in quark/means.py."""
    bad: list[str] = []
    written = [0]
    over = [""]

    def clamp(v, a, b, word=""):
        if strict and word and abs(v) > MOST[word]:
            over[0] = over[0] or f"{word} {MOST[word]}"
        return _tidy(min(b, max(a, v)))

    def one(raw: str, depth: int, last: bool):
        g = re.match(r"^(?:(\d+)\s*x?|(slow)|repeat\s+(\d+))\s*\(([\s\S]*)\)?$", re.sub(r"\)\s*$", ")", raw), re.I)
        if g and "(" in raw:
            if depth >= 2:
                return None
            steps = many(re.sub(r"\)$", "", g[4]), depth + 1)
            if not steps:
                return None
            return dict(m="slow", steps=steps) if g[2] else dict(m="repeat", n=clamp(int(g[1] or g[3]), 1, 12, "repeat"), steps=steps)
        if means and (step := M.step_of(raw)) is not None:
            return step
        said = re.match(r"^say\s+[\"“']?([\s\S]*?)[\"”']?$", raw, re.I)
        if said and strict:
            clamp(len(said[1].strip()), 0, 999, "say")
            return dict(m="say", text=said[1].strip()) if said[1].strip() else None
        if said:
            return dict(m="say", text=said[1].strip()[:140]) if said[1].strip() else None
        later = re.match(r"^(timer|tell)\s+([^\"“]*?)\s*(?:[\"“]([\s\S]*?)[\"”]?)?$", raw, re.I) if strict else None
        if later:
            what, words = later[2].strip(), (later[3] or "").strip()
            at_ = re.match(r"^(\d{1,2})[:.](\d\d)$", what)
            clamp(len(words), 0, 999, "say")
            if later[1].lower() == "tell":
                return dict(m="tell", p=_named(what), text=words) if what and words else None
            if at_:
                return dict(m="timer", at=f"{int(at_[1]):02d}:{at_[2]}", text=words) if int(at_[1]) < 24 and int(at_[2]) < 60 and words else None
            v = _length(what.lower())
            return dict(m="timer", s=0, text="") if v == 0 else dict(m="timer", s=clamp(v, 1, 86400, "timer"), text=words) if v > 0 and words else None
        w = [x for x in re.split(r"\s+", re.sub(r"[()]", " ", re.sub(r"(between:\w+),\s+", r"\1,", re.sub(r",\s+(?=[+-]?[\d.])", ",", raw.lower())))) if x]
        verb, w = (w[0] if w else ""), w[1:]
        n = [_num(x) for x in w]
        first = w[0] if w else ""
        at = lambda i: place(w[i], known) if i < len(w) else ""

        def secs(i, lo, hi, word=""):
            v = math.nan if i >= len(w) else _length(w[i]) if strict else _num(re.sub(r"s$", "", w[i]))
            return {} if math.isnan(v) else dict(s=clamp(v, lo, MOST[word] if strict else hi, word))

        if verb in ("go", "goto", "walk", "face"):
            p = at(1 if first == "to" else 0)
            return dict(m="face" if verb == "face" else "go", p=p, **(dict(close=True) if strict and verb != "face" and "close" in w[1:] else {})) if p else None
        if verb == "come":
            return dict(m="go", p="you")
        if verb == "path":
            p = [at(i) for i in range(len(w))]
            return dict(m="path", p=p) if p and all(p) else None
        if verb in ("ring", "circle"):
            p = at(0)
            if not p:
                return None
            o = dict(m="ring", p=p)
            for x in w[1:]:
                m, v = re.match(r"^([\d.]+)m$", x), _num(re.sub(r"^x|x$", "", x))
                if m:
                    o["r"] = clamp(float(m[1]), 0, 3)
                elif x in WAYS:
                    o["way"] = WAYS[x]
                elif v == 0:
                    continue
                elif x in ("back", "backwards"):
                    o["back"] = True
                elif x in TIMES or v > 0:
                    o["n"] = clamp(TIMES.get(x) or v, 0.25, 5, "ring")
                else:
                    return None
            return o
        if verb in ("turn", "spin"):
            way = -1 if "right" in w or "clockwise" in w else 1
            d = next((v for v in n if not math.isnan(v)), 180 if first == "around" else 90 if first in WAYS else math.nan)
            return None if math.isnan(d) else dict(m="turn", deg=clamp(way * d, -1800, 1800, "turn"))
        if verb in ("ahead", "forward", "back", "side"):
            d = _num(re.sub(r"m$", "", first))
            if math.isnan(d) or not d:
                return None
            if verb == "side":
                return dict(m="side", d=clamp(d, -3, 3, "side"))
            m = "back" if (verb == "back") == (d > 0) else "ahead"
            return dict(m=m, d=clamp(abs(d), 0.05, 5, m))
        if verb == "look":
            p = first if first in GAZE else at(1 if first == "at" else 0)
            return dict(m="look", p=p, **secs(2 if first == "at" else 1, 0.3, 20, "look")) if p else None
        if verb == "low":
            return dict(m="low", **secs(0, 0.3, 20, "low"))
        if verb == "tall":
            return dict(m="tall")
        if verb in ("push", "kick"):
            about = next((i for i, x in enumerate(w) if x.startswith("round")), -1)
            if verb == "push" and about >= 0:
                own = w[about][6:]
                p, i = place(own, known) if own else at(about + 1), about + (1 if own else 2)
                way = WAYS.get(w[i]) if i < len(w) else None
                return dict(m="push", p=f"round:{p}", **(dict(way=way) if way else {})) if p else None
            p = at(1 if first == "to" or (first == "ball" and at(1)) else 0)
            how = next((x for x in w if x in ("soft", "hard")), None)
            if p == "ball":  # "push the ball" and nothing more: up to it; a kick: into the open
                if verb == "push":
                    return dict(m="go", p=p)
                p = "open"
            if not p:
                return None
            return dict(m="push", p=p) if verb == "push" else dict(m="kick", p=p, **(dict(how=how) if how else {}))
        if verb == "act":
            return dict(m="act", name=first) if first in acts else None
        if verb == "sound":
            return dict(m="sound", name=first) if first in noises else None
        if verb == "wait" and first == "until" and len(w) > 1 and w[1] in WHEN:
            return dict(m="until", c=w[1], **secs(2, 1, 60, "until"))
        if verb == "wait":
            s = secs(0, 0.2, 20, "wait")
            return dict(m="wait", s=s.get("s", 2)) if s or not w else None
        if verb == "until":
            return dict(m="until", c=first, **secs(1, 1, 60, "until")) if first in WHEN else None
        if verb == "play" and strict:  # a game, played through: play statues with mia; play hunt with mia toy_box
            from .play import GAMES

            w = [x for x in w if x not in ("with", "at", "by", "a", "the", "and")]
            if w[:2] == ["hide", "seek"]:
                w = w[1:]
            game, w = GAMES.get(w[0] if w else ""), w[1:]
            return dict(m="play", name=game, **({"p": _named(w[0])} if w else {}), **({"c": place(w[1], known) or _named(w[1])} if len(w) > 1 and game == "hunt" else {})) if game else None
        if verb == "find" and strict:
            near = "close" in w[1:]
            w = [x for x in w if x != "close"] if near else w
            return dict(m="find", p="anything" if w == ["any"] else _named(" ".join(w)), **(dict(close=True) if near else {})) if w else None
        if verb in AFTER:
            return dict(m=verb) if last and not depth else dict(m="turn", deg=0) if verb == "stay" else dict(m="go", p="ball") if verb == "fetch" else None  # ("stay" before other steps: it stands there anyway)
        return dict(m="act", name=verb) if verb in acts and not w else None

    def many(s: str, depth: int) -> list[dict]:
        every, out = [], []
        for x in _pieces(s):
            if re.match(r"^path\b", every[-1] if every else "", re.I) and re.match(r"^\(?[+-]?[\d.]+\s*,\s*[+-]?[\d.]+\)?$", x):
                every[-1] += f" {x}"
            else:
                every.append(x)
        for i, raw in enumerate(every):
            if over[0]:  # behind a step that is too much nothing is done
                bad.append(raw[:60])
                continue
            before, step = len(bad), one(raw, depth, i == len(every) - 1)
            if over[0]:
                del bad[before:]
                bad.append(raw[:60])
                continue
            if step and step["m"] == "turn" and not step["deg"]:
                continue
            if step:
                written[0] += 1
                if written[0] <= WRITTEN:
                    out.append(step)
                    continue
            else:
                del bad[before:]
            bad.append(raw[:60])
        return out

    steps = many(re.sub(r"^do\b\s*:?", "", text.strip(), flags=re.I), 0)
    if strict and count(steps) > COUNTED:
        over[0] = over[0] or f"steps {COUNTED}"
    while steps and count(steps) > COUNTED:
        bad.insert(0, write([steps.pop()])) if strict else bad.append(write([steps.pop()]))
    return dict(steps=steps, bad=bad, **(dict(over=over[0]) if over[0] else {}))


def count(steps: list[dict]) -> int:
    return sum(s["n"] * count(s["steps"]) if s["m"] == "repeat" else count(s["steps"]) if s["m"] == "slow" else 1 for s in steps)


def write(steps: list[dict]) -> str:
    """A plan as text again."""
    def one(s):
        m = s["m"]
        if m in M.MOVES:
            return M.write(s)
        if m == "path":
            return "path " + " ".join(s["p"])
        if m == "ring":
            return " ".join(str(x) for x in ("ring", s["p"], s.get("n", ""), s.get("way", ""), "backwards" if s.get("back") else "", f"{s['r']}m" if "r" in s else "") if x != "")
        if m == "say":
            return f"say \"{s['text']}\""
        if m == "tell":
            return f"tell {s['p']} \"{s['text']}\""
        if m == "timer":
            return f"timer {s['at']} \"{s['text']}\"" if "at" in s else f"timer {s['s']} \"{s['text']}\"" if s["s"] else "timer 0"
        if m in ("repeat", "slow"):
            return f"{s['n'] if m == 'repeat' else 'slow'}({write(s['steps'])})"
        if m == "play":
            return " ".join(x for x in (m, s["name"], f"with {s['p']}" if s.get("p") else "", s.get("c", "")) if x)
        if s.get("close"):
            return f"{m} {s['p']} close"
        return " ".join(str(x) for x in (m, *(s[k] for k in ("p", "deg", "d", "name", "c", "how", "way", "s") if k in s)))

    return "; ".join(one(s) for s in steps)


# ------------------------------------------------------------------------------------------- carrying it out

LIMIT = dict(push=75.0, kick=75.0, find=150.0, tell=170.0, play=300.0)  # s; a ring has 80 s a lap; everything else 40 s
OTHER_S = 40.0
LONG = 90.0  # s: a plan estimated at more than this is not begun: it asks first, and the same plan again means yes. (With the decider's ``sets_out``: begun at once, and said.)
MOVED = 0.5  # m: how far a place inside furniture may be moved to the nearest free floor
TALK = 0.55  # m from somebody's edge: near enough to talk
REACH = 1.10  # m from their middle (generation 20): where it goes to when it is sent to a grown-up. To talk it then takes a step back (decider.py: _step_back)
SLOW = 0.45
DRAWN = ("ahead", "back", "side", "turn", "face")  # the steps that lines and figures are made of
LOOK_S, LOW_S, UNTIL_S = 2.0, 2.0, 20.0


def figure(steps: list[dict]) -> list[tuple]:
    """The points a figure passes through, from where it begins and facing along x, as far as it goes by lines and turns alone."""
    x = y = a = 0.0
    out = [(0.0, 0.0)]
    for s in steps:
        if s["m"] == "turn":
            a += math.radians(s["deg"])
        elif s["m"] in ("ahead", "back", "side"):
            b = a + dict(ahead=0.0, back=math.pi, side=math.pi / 2)[s["m"]]
            x, y = x + s["d"] * math.cos(b), y + s["d"] * math.sin(b)
            out.append((x, y))
        elif s["m"] in ("go", "path", "ring", "push", "kick", "face"):
            break  # (from here on it is somewhere else)
    return out


class Search:
    """Going round the rooms to look for somebody (or something): it keeps in mind which parts of the floor its eyes have been over, and goes where most of what is
    left comes into view for the least walking. It works from the map that it has, whatever that is."""

    STEP = 0.2  # m: the squares it ticks off

    def __init__(self, run: Runner, d, t: float, name: str):
        self.person = name in run.people or name.startswith("person") or name == "you"
        self.reach = 3.6 if self.person else 1.45  # m: a face is known within four, small things on the floor are made out within one and a half to two
        g = run.skills.ground(d, t, people=False)
        i = np.arange(g.x0 + 0.1, g.x1, self.STEP), np.arange(g.y0 + 0.1, g.y1, self.STEP)
        self.at = np.stack(np.meshgrid(*i, indexing="ij"), axis=-1).reshape(-1, 2)
        self.tall = [(k.pos[:2].copy(), np.asarray(k.box, dtype=float)) for k in d.tracks.values() if k.kind == "obstacle" and k.solid and k.box and k.size in TALL]
        room = g.room(self.at)
        ok = room > -0.55 if self.person else room > -0.12  # (people sit on sofas; what is lost lies on the floor)
        for m, h in self.tall:
            ok &= (np.abs(self.at - m) > h).any(axis=1)
        far = g.far(d.pos)
        fair = np.ones(len(g.at), dtype=bool) if g.doubt is None else g.doubt(g.at) < 3.0  # (it looks round from floor that it knows, or thinks likely)
        if g.doubt is not None:  # (outside of all that it was led round there are the walls, and nobody)
            ok &= (g.doubt(self.at) < 9.0) | (room < 0.0) & (room > -0.45)
        self.stand = np.flatnonzero(np.isfinite(far) & (g.spare > 0.06) & fair)[::13]
        self.g, near = g, np.array([np.hypot(*(g.at[self.stand] - a).T).min() for a in self.at]) if len(self.stand) else np.full(len(self.at), 9.0)
        self.left = ok & (near < self.reach)  # what there is to look over
        self.all, self.to, self.t_look, self.turned, self.yaw, self.got, self.first, self.places = max(int(self.left.sum()), 1), None, t, 0.0, d.yaw, None, True, []

    def sees(self, a, pts) -> np.ndarray:
        """Is there nothing tall between a point and each of these?"""
        out = np.ones(len(pts), dtype=bool)
        w = np.linspace(0.08, 0.92, 12)[:, None, None]
        q = a + w * (pts - a)
        for m, h in self.tall:
            out &= ~(np.abs(q - m) < h).all(axis=2).any(axis=0)
        return out

    def tick(self, d) -> None:
        """Off with what is in view now."""
        v = self.at - d.eyes
        r = np.hypot(*v.T)
        k = np.flatnonzero(self.left & (r < self.reach))
        if len(k):
            a = np.abs((np.arctan2(v[k, 1], v[k, 0]) - math.atan2(d.face[1], d.face[0]) + math.pi) % (2 * math.pi) - math.pi)
            k = k[(a < 0.68) | (r[k] < 0.35)]
            self.left[k[self.sees(d.eyes, self.at[k])]] = False

    def gain(self, a) -> int:
        k = np.flatnonzero(self.left & (np.hypot(*(self.at - a).T) < 0.9 * self.reach))
        return int(self.sees(a, self.at[k]).sum()) if len(k) else 0

    def step(self, run: Runner, d, p, c, old, back: bool = False) -> str:
        """One step of the search. In words, once it has looked everywhere. ``back``: first of all back to where they were (``old``), and there it looks round."""
        t = p.t
        self.turned += wrap(d.yaw - self.yaw)
        self.yaw = d.yaw
        if int(t * 50) % 10 == 0:
            self.tick(d)
        a = d.yaw + 0.85 * math.sin(2 * math.pi * (t - self.t_look) / 3.4)
        far = 2.4 if self.person else 0.9
        c.mode, c.gaze_point = "searching", np.array([d.pos[0] + far * math.cos(a), d.pos[1] + far * math.sin(a), 0.9 if self.person else 0.05])
        if self.to is None:  # looking round from here: on the spot, towards what is still to be seen, until that is nearly all
            k = np.flatnonzero(self.left & (np.hypot(*(self.at - d.pos).T) < self.reach))
            k = k[self.sees(d.eyes, self.at[k])] if len(k) else k
            back = back and old is not None and self.first and float(np.hypot(*(old.pos[:2] - d.pos))) > 1.4
            if len(k) > 4 and abs(self.turned) < 2 * math.pi + 0.6 and t - self.t_look < 14.0 and not back:
                b = np.arctan2(self.at[k, 1] - d.pos[1], self.at[k, 0] - d.pos[0])
                off = (b - d.yaw + math.pi) % (2 * math.pi) - math.pi
                way = 1.0 if self.turned > 0.3 or (self.turned > -0.3 and np.median(off) >= 0) else -1.0
                if np.abs(off).max() > 0.5:
                    c.drive = (0.0, way * 0.8 * d.cfg["turn_max"], 0.0)
                return ""
            if old is not None and self.first and float(np.hypot(*(old.pos[:2] - d.pos))) > 1.4:  # then to where it last saw them
                spot = run.floor(self.g, d.pos, old.pos[:2] + 0.8 * (d.pos - old.pos[:2]) / max(float(np.hypot(*(d.pos - old.pos[:2]))), 0.1))
                self.first = False
                if spot is not None:
                    self.to, run.route = spot, None
                    return ""
            self.first = False
            far_ = self.g.far(d.pos)
            best = (0.0, None)
            for i in self.stand:
                n = self.gain(self.g.at[i])
                if n > max(0.02 * self.all, 4):
                    best = max(best, (n / (far_[i] + 1.5), i), key=lambda x: x[0])
            if best[1] is None:
                return self.words(run, d)
            self.to, run.route = self.g.at[best[1]].copy(), None
            return ""
        if run._walk(d, p, c, self.to, 0.18, avoid_ball=False) or self.gain(self.to) < 3 and not self.first:
            self.to, self.t_look, self.turned = None, t, 0.0
            self.places.append(run.near(d))
        c.gaze_point = np.array([d.pos[0] + far * math.cos(a), d.pos[1] + far * math.sin(a), 0.9 if self.person else 0.05])
        return ""

    def words(self, run: Runner, d) -> str:
        where = list(dict.fromkeys(x for x in self.places if x))
        share = 1.0 - float(self.left.sum()) / self.all
        return f"you have looked{' ' + ', '.join(where[:5]) if where else ' round from where you stand'} and {'they are' if self.person else 'it is'} nowhere that you could see" + (
            " (all the floor you can get to)." if share > 0.9 else f" (about {share:.0%} of the floor you can get to).")


EVERY = ("everyone", "everybody", "all", "others", "family", "whole_family", "all_of_them", "them_all")  # "tell everyone": round the whole floor, to each it comes across
ALL = ("anything", "everything", "all", "trouble", "anything_wrong")  # "find anything": all over the floor, and what lies about
TALL = ("wall", "stairs_up", "bookshelf", "counter", "door")  # what it cannot see over or through


class Runner:
    """Carries one plan out, step by step. ``run`` is called at every step of the decider while its goal is "do"."""

    def __init__(self, skills):
        self.skills = skills
        self.names = {}  # what the brain calls things -> track ids (kept up to date by the scene loop)
        self.events: list[dict] = []  # begun, done, failed; say and sound, for whoever speaks for it. The scene loop empties this
        self.steps, self.text, self.i = [], "", -1
        self.last_text, self.last_way, self.last_said = "", 0, ""
        self.hooked, self.free_to, self.aside = 0, -1.0, 1.0  # how often in this step it has worked itself free of something; until when it is at it; to which side
        self.asked_long = -1e9  # when it last put a long plan to the brain before beginning
        self.number = 0
        self.people: dict[str, str] = {}  # by what people are called -> track id, whether or not it has met them today (the scene loop fills it; generation 20)
        self.game = None  # the game it is in the middle of (quark/mind/play.py)
        self.opening = ""  # what the brain says as it gives the plan (the scene loop fills it)
        self.recognised: set = set()  # track ids of those it knows by face or voice today (the scene loop's own set)
        self.found = None  # whom it was last sent to look for (``begin`` clears it): nobody before its first plan, and the scene loop asks

    # ---- places

    def known(self, d, name: str) -> bool:
        return (d.cfg["finds"] > 0.5 and name in self.people) or (d.cfg["where"] > 0.5 and name == "goal") or name in ("you", "here", "start", "open", "away", "ball") or self.track(d, name) is not None or (name == "window" and self.track(d, "sofa") is not None)

    def track(self, d, name: str):
        if name == "you":
            return d.tracks.get(self.you) if self.you else None
        k = d.tracks.get(self.names.get(name, name))
        if k is None and d.cfg["finds"] > 0.5 and name in self.people:
            return d.tracks.get(self.people[name]) if self.people[name] in self.recognised else None
        if k is None:  # by what it is, if there is only one of those
            same = [q for q in d.tracks.values() if q.size == name]
            k = same[0] if len(same) == 1 else None
        return k

    def resolve(self, d, p: str) -> Aim | None:
        """Where a written place is, now: a thing (track and middle), or a point. None: it does not know of such a thing."""
        if p.startswith("behind:"):  # on the far side of it from them (or from where it began, if there is nobody)
            a, you = self.resolve(d, p[7:]), self.track(d, "you")
            if a is None:
                return None
            v = a.at - (you.pos[:2] if you is not None and p != "behind:you" else self.start)
            u, h = v / max(float(np.hypot(*v)), 0.01), np.asarray(self.skills.shape(a.track)) if a.track is not None else np.zeros(2)
            edge = min(h[k] / abs(u[k]) if abs(u[k]) > 1e-3 else 9.0 for k in (0, 1))
            return Aim(a.at + (edge + 0.32) * u, name=f"behind {a.name}")
        if p.startswith("between:"):
            a, b = (self.resolve(d, q) for q in p[8:].split(","))
            if a is None or b is None:
                return None
            x = self.skills.nearest(a.track, b.at) if a.track is not None else a.at
            y = self.skills.nearest(b.track, x) if b.track is not None else b.at
            return Aim((x + y) / 2, name=f"between {a.name} and {b.name}")
        if p.startswith("open"):  # the nearest place with plenty of room round it
            g = self.skills.ground(d, self.last_t, people=False)
            far = np.where(g.spare > 0.35, g.far(d.pos), np.inf)
            return Aim(g.at[int(np.argmin(far))] if np.isfinite(far).any() else d.pos.copy(), name="the open floor")
        if p == "away":  # as far from them as it can get without leaving the room (the kitchen is another one, over the strip)
            you, g = self.track(d, "you"), self.skills.ground(d, self.last_t, people=False)
            ok = g.reach(d.pos) & (g.spare > 0.05)
            if d.cfg["where"] < 0.5 and any(k.size == "kitchen" for k in d.tracks.values()):
                ok &= (g.at[:, 0] > THRESHOLD["x"]) == (d.pos[0] > THRESHOLD["x"])
                ok &= np.abs(g.at[:, 0] - THRESHOLD["x"]) > 0.3
            eye = you.pos[:2] if you is not None else self.start
            return Aim(g.at[int(np.argmax(np.where(ok, np.hypot(*(g.at - eye).T), -1.0)))] if ok.any() else d.pos.copy(), name="the far end of the room")
        if p == "window" and self.track(d, "window") is not None:  # (as it was shown it)
            at = self.track(d, "window").pos[:2]
            return Aim(at, self.track(d, "sofa"), name="the window", look=np.array([*at, WINDOW[2]]))
        if p == "window":  # over the sofa: looked at from in front of it
            return Aim(WINDOW[:2], self.track(d, "sofa"), name="the window", look=np.array(WINDOW))
        m = _PLACE.match(p)
        if m[5] is not None:
            return Aim(np.array([float(m[5]), float(m[6])]), name=p)
        off = np.array([float(m[3]), float(m[4])]) if m[3] is not None else None
        if m[1] in ("here", "start"):
            return Aim((self.here if m[1] == "here" else self.start) + (off if off is not None else 0.0), name=p)
        k = self.track(d, m[1])
        if k is None:
            return None
        mid = self.skills.middle(k)
        return Aim(mid + off, name=p) if off is not None else Aim(mid, k, name=self.skills.name(d, k))

    # ---- beginning and ending

    def begin(self, d, steps: list[dict], t: float, you: str | None = None, sure: bool = False) -> None:
        self.number += 1
        self.text = write(steps)
        near = [k for k in d.tracks.values() if k.kind == "person"]
        self.asked = you  # whose voice it was, in view or not
        self.you = you if you in d.tracks else d.focus if d.focus in d.tracks else max(near, key=lambda k: k.seen_t).id if near else None  # whoever it is with
        self.start, self.here = d.pos.copy(), d.pos.copy()
        if d.cfg["comes_back"] > 0.5 and you in self.people.values():
            self.you = you  # (a voice that it knows is enough. Until generation 22 it was nobody, or whoever else it saw: its microphones do not say from where, and "go you" could never be done: 34 of 96 errands)
        self.you_at = d.tracks[self.you].pos[:2].copy() if self.you in d.tracks else None  # where it last saw them
        self.found = None  # whom it was last sent to look for, and is with: "find leo; follow" stays with Leo
        self.met: dict[str, str] = {}  # whom it has seen meanwhile, beside whoever sent it: track id -> where
        self.after = steps[-1]["m"] if steps and steps[-1]["m"] in AFTER else None
        self.steps = self._placed(d, [q for i, s in enumerate(steps) if s["m"] not in AFTER for q in self._out(s, (i,), False)], t)
        self.i, self.t0, self.last_t, self.lost_t = -1, t, t, 0.0
        self.done: list[dict] = []
        self.falls, self.fallen, self.meant, self.astray, self.checked, self.check_t = 0, False, None, None, None, -9.0
        sure = sure or t - self.asked_long < 60.0  # (it has just been told how long that would take, and here is a plan all the same)
        self.last_text = self.text
        why = self.check(d)
        if why is None and not sure:
            s = self.estimate(d)
            if s > LONG and d.cfg["sets_out"] > 0.5:  # on its way at once, and it says how long that is
                self.events.append(dict(type="long", t=t, id=self.number, secs=s))
            elif s > LONG:
                self.asked_long = t
                why = (-1, "long", f"That would take you about {round(s / 10) * 10:.0f} seconds, so you have not begun. If they want all of it, give the same plan again.")
        if why is not None:
            self.i = -1
            return self.finish(d, t, False, *why)
        self.next(d, t)

    def _out(self, s, i, slow) -> list:
        """The repeats counted out: (step, where it stands in the plan, slowly?)."""
        if s["m"] == "repeat":
            return [q for _ in range(s["n"]) for j, x in enumerate(s["steps"]) for q in self._out(x, (*i, j), slow)]
        if s["m"] == "slow":
            return [q for j, x in enumerate(s["steps"]) for q in self._out(x, (*i, j), True)]
        return [(s, i, slow)]

    def _placed(self, d, steps: list, t: float) -> list:
        """``go open`` before a figure of straight lines and turns: to where the whole figure has most room, and turned the right way."""
        out = []
        for n, (s, i, slow) in enumerate(steps):
            shape = figure([x for x, _, _ in steps[n + 1:]]) if s["m"] == "go" and s["p"] == "open" else []
            if len(shape) < 2:
                out.append((s, i, slow))
                continue
            g = self.skills.ground(d, t, people=False)
            far = g.far(d.pos)
            at = np.flatnonzero(np.isfinite(far) & (g.spare > 0.05))[::5]
            pts, mid = np.array(shape), (np.min(shape, axis=0) + np.max(shape, axis=0)) / 2
            best = (-9.0, d.pos, 0.0)
            for a in (0.0, math.pi / 2, math.pi, -math.pi / 2):
                turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                rel = (pts - mid) @ turn.T
                room = np.min([np.minimum(g.room(g.at[at] + r), 0.35) for r in rel], axis=0) - 0.03 * far[at]
                k = int(np.argmax(room))
                if room[k] > best[0]:
                    best = (float(room[k]), g.at[at[k]] + rel[0], a)
            p, a = best[1], best[2]
            out += [(dict(m="go", p=f"{_plain(p[0])},{_plain(p[1])}"), i, slow), (dict(m="face", p=f"{_plain(p[0] + 2 * math.cos(a))},{_plain(p[1] + 2 * math.sin(a))}"), i, slow)]
        return out

    def check(self, d) -> tuple | None:
        """Before anything moves: is every place one it knows, on floor it can stand on? (number of the step, why, in words) or None."""
        ground = self.skills.ground(d, self.t0, people=False)
        for n, (s, _, _) in enumerate(self.steps):
            if s["m"] == "play" and s.get("c") and self.resolve(d, s["c"]) is None:
                return n, "unknown", f"You do not know where \"{s['c']}\" is."
            for p in ([s["p"]] if isinstance(s.get("p"), str) else s.get("p") or []) if s["m"] not in ("find", "tell", "play") else ():
                if d.cfg["finds"] > 0.5 and (p in self.people or (p == "goal" and d.cfg["where"] > 0.5)):
                    continue  # (somebody it knows: if they are not in view, it looks for them when it comes to that step)
                p = p.removeprefix("round:")
                if s["m"] == "look" and p in GAZE:
                    continue
                a = self.resolve(d, p)
                if a is None and p == "you" and self.you and d.cfg["comes_back"] > 0.5:
                    continue
                if a is None and n and "you" in p:
                    continue  # (by then it may see them)
                if a is None:
                    return n, "unknown", ("You cannot see whom you mean." if p.startswith("you") else f"You do not know where \"{p}\" is.")
                if s["m"] in ("go", "path") and a.track is None:
                    if self.floor(ground, d.pos, a.at) is None:
                        return n, "cannot", f"There is no floor for you to stand on at {p}."
                if a.track is not None and a.track.size == "stairs_down" and s["m"] in ("push", "kick"):
                    return n, "cannot", "Not down the stairs."
        return None

    @staticmethod
    def floor(ground, self_pos, p) -> np.ndarray | None:
        """The nearest place to p that it can stand on; None if that is more than MOVED away."""
        p = np.asarray(p, dtype=float)
        ok = ground.reach(self_pos)
        i = ground.index(p)
        if ok[i] and float(ground.room(p)[0]) > 0.0 and float(np.abs(ground.at[i] - p).max()) < 0.03:
            return p
        q = ground.at[int(np.argmin(np.hypot(*(ground.at - p).T) + np.where(ok, 0.0, 50.0)))]
        return q if float(np.hypot(*(q - p))) <= MOVED + 0.03 else None

    def estimate(self, d) -> float:
        """Seconds, roughly: enough to tell a minute from five."""
        at, s = d.pos.copy(), 0.0
        for step, _, slow in self.steps:
            m, a = step["m"], None
            if m in ("go", "path", "ring", "push", "kick"):
                walk = 0.0
                for p in ([step["p"].removeprefix("round:")] if isinstance(step["p"], str) else step["p"]):
                    a = self.resolve(d, p)
                    if a is None:
                        continue
                    if m == "ring":
                        hx, hy = self.skills.shape(a.track) if a.track is not None else (0.0, 0.0)
                        r = step.get("r") or 0.3
                        walk += float(np.hypot(*(a.at - at))) + step.get("n", 1) * (4 * (hx + hy) + 2 * math.pi * r) * (2.5 if step.get("back") else 1.0)
                    else:  # (a thing is walked up to, not into)
                        to = self.skills.nearest(a.track, at) if a.track is not None else a.at
                        walk += 1.1 * max(float(np.hypot(*(to - at))) - (0.45 if a.track is not None else 0.0), 0.0)
                        at = to if a.track is None else to + (at - to) * min(0.45 / max(float(np.hypot(*(to - at))), 0.01), 1.0)
                        continue
                    at = a.at
                if m == "push" and str(step["p"]).startswith("round:"):
                    walk += 30.0
                e = (30.0 if m == "push" else 15.0 if m == "kick" else 2.5) + walk / 0.23
            elif m == "turn":
                e = 0.7 + math.radians(abs(step["deg"])) / 1.3
            elif m in ("ahead", "back", "side"):
                e = 0.7 + abs(step["d"]) / dict(ahead=0.24, back=0.08, side=0.11)[m]
            elif m in ("find", "tell"):
                e = 80.0 if m == "tell" and step["p"] in EVERY else 12.0 if self.seen(d, step["p"], self.last_t) is not None else 40.0
            elif m == "timer":
                e = 0.1
            elif m == "play":
                e = 60.0
            else:
                e = step.get("s", dict(look=LOOK_S, low=LOW_S, until=5.0, say=2.5, act=1.5, sound=1.0).get(m, 1.0))
            s += e / (SLOW if slow and m in ("go", "path", "ring", "turn", "ahead", "back", "side") else 1.0)
        return 0.85 * s

    def next(self, d, t: float) -> None:
        self.i += 1
        if self.i >= len(self.steps):
            return self.finish(d, t, True, self.i - 1, "", "")
        s, where, _ = self.steps[self.i]
        self.here, self.yaw0, self.since, self.used = d.pos.copy(), d.yaw, t, 0.0
        before = self.steps[self.i - 1][0] if self.i else None
        if before and before["m"] in DRAWN and s["m"] in DRAWN and self.meant is not None:  # a figure: from where the last line should have ended, so that errors do not add up
            at, yaw = self.meant
            if float(np.hypot(*(at - d.pos))) < 0.25 and abs(wrap(yaw - d.yaw)) < 0.7:
                self.here, self.yaw0 = at.copy(), yaw
        x, a = self.here, self.yaw0
        if s["m"] == "turn":
            self.meant = (x, wrap(a + math.radians(s["deg"])))
        elif s["m"] in ("ahead", "back", "side"):
            b = a + dict(ahead=0.0, back=math.pi, side=math.pi / 2)[s["m"]]
            self.meant = (x + s["d"] * np.array([math.cos(b), math.sin(b)]), a)
        elif s["m"] == "face":
            q = self.resolve(d, s["p"])
            self.meant = None if q is None else (x, math.atan2(q.at[1] - x[1], q.at[0] - x[0]))
        else:
            self.meant = None
        self.route, self.plan_t, self.shut, self.turned, self.yaw1 = None, -9.0, 0.0, wrap(d.yaw - self.yaw0), d.yaw
        self.sent = d.pos.copy()  # to where its route was asked for
        self.trail, self.stage, self.falls = [], 0, 0
        self.pivot = self.turn_origin = None
        if s["m"] == "turn" and d.cfg.get("settle_turn", 0.) >= .5:
            free = getattr(d.where, "free", None)
            if free is not None:
                # Express the intended start in the odometry frame. A wall
                # tag may change the map pose without moving the robot.
                angle = free[2] - d.yaw
                cs, sn = math.cos(angle), math.sin(angle)
                origin = free[:2] + np.array([[cs, -sn], [sn, cs]]) @ (self.here - d.pos)
                self.turn_origin = origin, self.yaw0 + angle
                self.yaw1 = float(free[2])
        self.hooked, self.free_to = 0, -1.0
        self.backing = False
        self.game = None
        self.looking = None  # what it has looked over so far while it looks for somebody or something (do_find)
        self.events.append(dict(type="step", t=t, id=self.number, i=where[0], at=list(where), m=s["m"], how="begun", why=""))

    def over(self, d, t: float, ok: bool = True, why: str = "", words: str = "", **more) -> None:
        s, where, _ = self.steps[self.i]
        if ok and d.where is not None and s["m"] in ("go", "path", "ring") and d.where.unsure and not (d.cfg["comes_back"] > 0.5 and s["m"] == "go" and (k := self.track(d, s["p"])) is not None and k.kind == "person"):  # is it so? A look round before it says it
            if self.checked is None or d.cfg["comes_back"] > 0.5 and t - self.check_t > 0.5:
                self.checked = t
            self.check_t = t
            if t - self.checked < 5.0:
                return
            if d.where.lost:
                ok, why, words = False, "astray", "you do not know whether you have done it: you have lost your bearings on the way."
            else:
                words = (words + " " if words else "") + "But you are not sure of it: you have seen nothing on the way that told you where you are."
        self.checked = None
        self.events.append(dict(type="step", t=t, id=self.number, i=where[0], at=list(where), m=s["m"], how="done" if ok else "failed", why=why))
        if not ok:
            return self.finish(d, t, False, self.i, why, words)
        if words and (s["m"] in ("ring", "push", "kick", "find", "tell", "play", *M.MOVES) or "not sure of it" in words):
            self.done.append(dict(m=s["m"], words=words, **more))
        self.next(d, t)

    def finish(self, d, t: float, ok: bool, i: int, why: str, words: str) -> None:
        """It is over, one way or the other: one report, and on to what comes after."""
        s = self.steps[i] if 0 <= i < len(self.steps) else None
        self.game = None
        if not ok:  # what it was to tell somebody and has not
            for q, _, _ in self.steps[max(i, 0):]:
                if q["m"] == "tell" and q["p"] not in EVERY:
                    self.events.append(dict(type="untold", t=t, p=q["p"], text=q["text"], by=self.you))
        secs = t - self.t0
        told = " ".join(q["words"] for q in self.done)
        if ok:
            text = f"You have done all of it ({self.text}), in {secs:.0f} seconds." + (f" {told}" if told else "")
        elif self.i < 0:  # it has not set out
            text = words if why == "long" else f"{words} So you have not begun ({self.text})."
        else:
            n = sum(1 for _ in self.steps[:max(i, 0)])
            text = (told + " " if told else "") + (f"Then, at \"{write([s[0]])}\": " if s and n else f"At \"{write([s[0]])}\": " if s else "") + words \
                + (" The rest you have not done." if s and i < len(self.steps) - 1 else "")
        if self.i >= 0 and (met := [(self.called(d, d.tracks[i]) if i in self.recognised else "somebody you do not know") + at for i, at in getattr(self, "met", {}).items() if i in d.tracks and i != self.found]):
            text += f" On the way you saw {'; '.join(met)}."
        self.last_said = text
        self.events.append(dict(type="plandone", t=t, id=self.number, ok=ok, i=s[1][0] if s else -1, m=s[0]["m"] if s else "", why=why, secs=round(secs, 1), done=self.done, words=text, text=self.text))
        d.report = (why or "done", text)
        d.low = 0.0
        after = (self.after or "free") if ok else "stay"
        d.set_goal(after, (self.found or self.you) if after in ("stay", "follow") else "ball" if after == "fetch" else None, t)

    # ---- one step of the decider

    def run(self, d, p, c, still: bool):
        """``still``: it waits (it is being spoken to, or is thinking of an answer): the time does not count."""
        if d.cfg["tells_met"] > 0.5:
            self.met.update({k.id: self.whereabouts(d, k.pos) for k in d.tracks.values() if k.kind == "person" and k.id not in (self.asked, self.you) and p.t - k.seen_t < 0.3})
        if d.cfg["comes_back"] > 0.5:
            self._minds_you(d, p.t)
        t, dt = p.t, p.t - self.last_t
        self.last_t, self.d = t, d
        if dt > 0.1:  # (it was listening to somebody)
            self.lost_t += dt
            self.skills.wait(dt)
            dt = 0.0
        c.attend, c.gaze_point, c.mode, c.tilt, c.move, c.drive = None, self._gaze(d), "doing", 0.0, "drive", (0.0, 0.0, 0.0)
        s, _, slow = self.steps[self.i]
        d.activity = ""
        if still or self.fallen:
            self.lost_t += dt
            self.skills.wait(dt)
            return c
        if d.where is not None and self._find_itself(d, p, c, s):
            return c
        self.used += dt
        limit = 80.0 * (1.8 if s.get("back") else 1.0) * max(s.get("n", 1), 1.0) + 20.0 if s["m"] == "ring" else 240.0 if str(s.get("p")).startswith("round:") else 240.0 if s["m"] == "tell" and s["p"] in EVERY else LIMIT.get(s["m"], OTHER_S)
        if s["m"] in ("wait", "look", "low", "until") and s.get("s", 0) > OTHER_S - 5.0:
            limit = s["s"] + 5.0
        if d.cfg["finds"] > 0.5 and s["m"] in ("go", "path"):  # (six places take longer than one)
            limit = 30.0 + 30.0 * (1 if s["m"] == "go" else len(s["p"]))
        if self.used > limit / (SLOW if slow else 1.0) + 2.0:
            self.over(d, t, False, "time", f"it took too long: after {self.used:.0f} seconds you gave it up.")
            return c
        getattr(self, "do_" + s["m"])(d, p, c, s)
        if slow and c.move == "drive" and s["m"] not in ("push", "kick"):
            v = c.drive
            c.drive = (v[0] * SLOW, v[1] * 0.6, v[2] * SLOW)
        return c

    def _minds_you(self, d, t: float) -> None:
        """Where whoever sent it is, as far as it has seen; and if nobody could be told by the voice, it is the first who looks at it."""
        if self.you is None:
            self.you = next((k.id for k in d.tracks.values() if k.kind == "person" and k.facing_me and t - k.seen_t < 0.3), None)
        if (k := d.tracks.get(self.you)) is not None and t - k.seen_t < 0.3:
            self.you_at = k.pos[:2].copy()

    def hold(self, t: float) -> None:
        """This moment does not count: its legs are standing still while it speaks to somebody."""
        self.used -= 0.02
        self.lost_t += 0.02
        self.trail = []
        self.skills.wait(0.02)

    def _find_itself(self, d, p, c, s) -> bool:
        """It does not know where it is, and this step is about a place: it stands, looks round, turning, for something it knows; if there is nothing, it says so."""
        w = d.where
        if not w.lost or s["m"] not in ("go", "path", "ring", "push", "kick", "find", "tell", "face"):
            self.astray = None
            return False
        if self.astray is None:
            self.astray = p.t
        if p.t - self.astray > 16.0:
            self.astray = None
            self.over(d, p.t, False, "astray", "you do not know where you are: you have looked all round and seen nothing that you know. Somebody can help by carrying you to your dock.")
            return True
        c.mode, c.drive = "searching", (0.0, 0.5 * d.cfg["turn_max"], 0.0)
        a = d.yaw + 0.7 * math.sin(2.0 * (p.t - self.astray))
        c.gaze_point = np.array([d.pos[0] + 2.0 * math.cos(a), d.pos[1] + 2.0 * math.sin(a), 0.30])
        self.route = None
        return True

    def fell(self, d, t: float) -> None:
        """Told by the scene loop: it has fallen over during this step."""
        self.falls += 1
        self.route = None
        if self.falls >= 3 and self.i < len(self.steps):
            self.over(d, t, False, "fell", "you have fallen over three times trying.")

    @staticmethod
    def _gaze(d) -> np.ndarray:
        return np.array([d.pos[0] + 1.2 * math.cos(d.yaw), d.pos[1] + 1.2 * math.sin(d.yaw), 0.15])

    # ---- the moves

    def _walk(self, d, p, c, to, near: float, avoid_ball: bool = False) -> bool:
        """Towards a point, round what is in the way; True once within ``near`` of it."""
        t = p.t
        gap = float(np.hypot(*(to - d.pos)))
        if gap < near or (d.against is not None and self.route is not None and len(self.route) and float(np.hypot(*(np.asarray(to) - self.sent))) < 0.05 and float(np.hypot(*(self.route[-1] - d.pos))) < near):  # (or as near as there is room)
            return True
        if d.cfg["finds"] > 0.5 and self.used < self.free_to:  # its foot has caught on something: a hand's breadth back and aside, and on from there
            g = self.skills.ground(d, t, people=False)
            c.drive = tuple(v if float(g.room(d.pos + 0.18 * np.array([math.cos(d.yaw + a), math.sin(d.yaw + a)]))[0]) > -0.02 else 0.0 for v, a in ((-0.10, math.pi), (0.06 * self.aside, 0.5 * math.pi * self.aside))) + (0.0,)
            c.drive = (c.drive[0], c.drive[1], 0.0)
            return False
        if d.cfg["finds"] > 0.5 and self._make_room(d, t, c, to):
            return False
        end = self.route[-1] if self.route is not None and d.against is None else self.sent
        waits = d.against is not None and self.route is None and t - self.plan_t < 0.5  # (there was no way a moment ago: from generation 22 it does not look for one fifty times a second)
        if not waits and (self.route is None or float(np.hypot(*(end - to))) > 0.15 or t - self.plan_t > 1.0):
            ground = self.skills.ground(d, t, ball=avoid_ball)
            fresh = self.route is None or float(np.hypot(*(end - to))) > 0.15 or float(ground.room(self.route[self.skills.k:]).min()) < -0.03
            self.plan_t = t
            if fresh and d.against is not None:
                self.sent, self.skills.k = np.array(to, dtype=float), 0
                for kids in (0.60, 0.0):
                    self.route = self.skills.ground(d, t, ball=avoid_ball, kids=kids).way(d.pos, to)
                    if self.route is None and (d.against.felt or d.against.longer) and self.skills.ground(d, t, ball=avoid_ball, people=False).way(d.pos, to) is None:  # (what it has walked into leaves none: then not all of that was furniture)
                        d.against.forget(d)
                        self.route = self.skills.ground(d, t, ball=avoid_ball, kids=kids).way(d.pos, to)
                    if self.route is not None:
                        break
            elif fresh:
                self.route, self.skills.k = ground.path(d.pos, to), 0
                if self.route is None and d.where is not None:  # (no way with that much room for a small child: the narrower one)
                    self.route = self.skills.ground(d, t, ball=avoid_ball, kids=0.0).path(d.pos, to)
        if self.route is None:
            self.shut += 0.02
            if self.shut > 8.0:
                self.over(d, t, False, "blocked", f"there is no way through: {near_name(self.skills, d, to)} is in the way.")
            return False
        self.shut = 0.0
        c.drive = self.skills.follow(d, self.route, False)
        c.gaze_point = np.array([*(d.pos + 1.6 * (self.skills.aim - d.pos) / max(float(np.hypot(*(self.skills.aim - d.pos))), 0.05)), 0.10])
        self._stuck(d, t)
        return False

    def _make_room(self, d, t: float, c, to) -> bool:
        """Somebody stands so close in front of it that it may not walk on (it never walks into anyone): a step or two back first, and then round them. (It used to stand there,
        feet still, until it gave up and said that something on the floor was holding it.)"""
        for k in d.tracks.values():
            if k.kind == "person" and t - k.seen_t < 3.0:
                v = k.pos[:2] - d.pos
                far, way = float(np.hypot(*v)), wrap(math.atan2(v[1], v[0]) - d.yaw)
                go = wrap(math.atan2(to[1] - d.pos[1], to[0] - d.pos[0]) - d.yaw)
                if far < d.cfg["personal_space"] + (0.06 if self.backing else 0.0) and abs(way) < 0.95 and abs(wrap(go - way)) < 1.9 and float(np.hypot(*(np.asarray(to)[:2] - d.pos))) > far:
                    g = self.skills.ground(d, t, people=False)
                    back = d.pos - 0.22 * np.array([math.cos(d.yaw), math.sin(d.yaw)])
                    if not self.backing:
                        self.back_from = d.pos.copy()
                    gone = float(np.hypot(*(d.pos - self.back_from)))
                    lately = [math.hypot(q[1] - d.pos[0], q[2] - d.pos[1]) for q in self.trail if self.used - q[0] < 2.0] if d.cfg["comes_back"] > 0.5 and self.trail and self.used - self.trail[0][0] > 2.0 else []
                    treads = bool(lately) and max(lately) < 0.05  # (some legs only tread on the spot when they are asked for so little: then it turns away)
                    c.drive = (-0.10, 0.0, 0.0) if float(g.room(back)[0]) > -0.02 and gone < 0.15 and not treads else (0.0, self.skills.spin(d, -math.copysign(1.2, way)), 0.0)
                    self.backing, self.route = True, None
                    self._stuck(d, t)
                    return True
        self.backing = False
        return False

    def _stuck(self, d, t: float) -> None:
        self.trail.append((self.used, *d.pos))
        while self.trail and self.used - self.trail[0][0] > 7.0:
            self.trail.pop(0)
        a = self.trail[0]
        if self.used - a[0] > 6.5 and max(math.hypot(q[1] - a[1], q[2] - a[2]) for q in self.trail) < 0.12:
            if d.against is not None and self.hooked < 3:  # (from generation 22: no step back and aside, which is where it falls, but another way)
                self.hooked, self.trail = self.hooked + 1, []
                return d.against.touched(d, t, np.array([1.0, 0.0]))
            if d.cfg["finds"] > 0.5 and self.hooked < 2 and d.against is None:  # twice it tries to get free by itself
                self.hooked, self.free_to, self.trail, self.route = self.hooked + 1, self.used + 1.8, [], None
                self.aside = -self.aside
                return
            self.over(d, t, False, "stuck", "your feet are going and you are not: something on the floor is holding you.")

    def _facing(self, d, c, way: float, near: float = 0.12) -> bool:
        err = wrap(way - d.yaw)
        if abs(err) < near:
            return True
        c.drive = (0.0, self.skills.spin(d, err), 0.0)
        return False

    def do_go(self, d, p, c, s) -> None:
        a = self.resolve(d, s["p"])
        if a is None and d.cfg["finds"] > 0.5 and (s["p"] in self.people or s["p"] == "you"):
            return self.do_find(d, p, c, s)
        if a is None:
            return self.over(d, p.t, False, "lost", f"you have lost sight of where {s['p']} is.")
        k = a.track
        if k is not None and k.kind == "person":
            v = d.pos - a.at
            gap = float(np.hypot(*v))
            if d.cfg["finds"] > 0.5 and (self.looking or (p.t - k.seen_t > 3.0 and gap < 1.6) or p.t - k.seen_t > 20.0):
                return self.do_find(d, p, c, s)  # not where they were: it looks for them
            if p.t - k.seen_t > 12.0 and gap < 1.0:
                return self.over(d, p.t, False, "lost", "they are not where you last saw them.")
            c.attend = k.id if gap < 2.0 else None
            stand = TALK + 0.2 if d.cfg["stand_back"] < 0.5 else 0.5 if s.get("close") else min(d.face_gap(k), REACH)
            if gap < stand + 0.10 or self._walk(d, p, c, self.skills.by_them(d, p.t, k, stand, a.at + v / max(gap, 0.01) * stand), 0.10):
                c.attend = k.id
                if self._facing(d, c, math.atan2(-v[1], -v[0]), 0.3):
                    self.over(d, p.t)
            return
        if k is not None and (k.solid or k.size in ("stairs_down", "front_door", "dining_table")) and k.kind != "ball":
            if self.stage == 0:  # to where it can be looked at from: the nearest side that it can get to
                self.spot = self.skills.beside(d, p.t, k, None if a.look is None else a.look[:2] + [0.0, 1.0])
                self.stage = 1
                if self.spot is None:
                    return self.over(d, p.t, False, "blocked", f"you cannot get to {a.name} from here.")
            if self._walk(d, p, c, self.spot, 0.12) and self.i < len(self.steps):
                near = self.skills.nearest(k, d.pos) if a.look is None else a.look
                c.gaze_point = np.array([*near[:2], 0.3]) if a.look is None else a.look
                if self._facing(d, c, math.atan2(near[1] - d.pos[1], near[0] - d.pos[0]), 0.2):
                    self.over(d, p.t)
            return
        to, near = a.at, 0.10
        if k is not None and k.kind in ("ball", "toy", "thing"):
            v = d.pos - a.at
            to, near = a.at + v / max(float(np.hypot(*v)), 0.01) * 0.30, 0.12
        elif k is not None and k.size == "rug" and d.where is not None:  # on to it, where that is nearest: its middle lies under the coffee table
            if self.stage == 0:
                g, (hx, hy), m = self.skills.ground(d, p.t, people=False), self.skills.shape(k), self.skills.middle(k)
                on = np.flatnonzero((np.abs(g.at - m) < np.array([hx, hy]) - 0.18).all(axis=1) & (g.spare > 0.05))
                far_ = g.far(d.pos)[on] if len(on) else np.zeros(0)
                self.spot = g.at[on[int(np.argmin(far_))]].copy() if len(on) and np.isfinite(far_).any() else a.at
                self.stage = 1
            to = self.spot
        elif k is None:
            to = self.floor(self.skills.ground(d, p.t, people=False), d.pos, a.at) if self.stage == 0 else self.spot
            self.spot, self.stage = to, 1
            if to is None:
                return self.over(d, p.t, False, "cannot", f"there is no floor for you to stand on at {s['p']}.")
        if self._walk(d, p, c, to, near) and self.i < len(self.steps):
            self.over(d, p.t)

    # ---- looking for somebody or something (generation 20)

    def seen(self, d, name: str, t: float, lately: float = 1.0):
        """The track of whoever or whatever goes by that name, if it is in view. People have to have been recognised: a tall person is not Ana yet."""
        k = self.track(d, name)
        if k is None or (k.kind == "obstacle" and k.size != "goal"):
            words = [w for w in name.split("_") if len(w) > 2]
            for q in d.tracks.values():
                if q.kind in ("thing", "toy", "ball") and t - q.seen_t < 60.0 and any(w in f"{q.id} {q.size}".lower() or w.rstrip("s") in f"{q.id} {q.size}".lower() for w in words):
                    return q  # (a thing stays where it was seen)
            return k if k is not None and k.kind == "obstacle" else None
        return k if k.kind != "person" or t - k.seen_t < lately else None

    def do_find(self, d, p, c, s) -> bool:
        """Look, and go round the rooms: where most that it has not looked over yet comes into view for the least walking. True once it is with them."""
        t = p.t
        k = self.seen(d, s["p"], t) if s["p"] not in ALL else None
        if k is None and self.looking is None:
            self.looking = Search(self, d, t, s["p"])
        if k is None:
            old = self.track(d, s["p"])
            if old is None and d.cfg["comes_back"] > 0.5 and self.you_at is not None and (s["p"] == "you" or self.people.get(s["p"]) == self.you):  # (it forgets whom it has not seen for half a minute, and not where they were)
                old = Spot(self.you_at, "them")
            words = self.looking.step(self, d, p, c, None if old is None or old.kind not in ("person", "spot") else old, back=d.cfg["comes_back"] > 0.5)
            if words and s["p"] in ALL:  # it was to go over the whole floor: that it has done
                seen = [f"{q.size}, {self.near(d, q.pos)}" for q in d.tracks.values() if q.kind == "thing"]
                self.over(d, t, True, "", "You have been all over the floor that you can get to" + (f". Lying about you saw: {'; '.join(seen)}." if seen else " and saw nothing lying about that is not always there."))
                return False
            if words:
                self.over(d, t, False, "nowhere", words)
            return False
        if k.kind == "obstacle":
            self.do_go(d, p, c, dict(s, p=k.id))
            return False
        if self.looking is not None and k.id != self.looking.got:
            self.looking.got, self.route = k.id, None
        v = d.pos - k.pos[:2]
        gap, near = float(np.hypot(*v)), (0.92 if s["m"] == "tell" else TALK + 0.30) if k.kind == "person" else 0.42
        if d.cfg["stand_back"] > 0.5 and k.kind == "person":
            near = 0.5 if s.get("close") else d.close_to(k) if s["m"] == "find" and k.id in (self.you, self.asked) else min(d.face_gap(k), REACH)  # ("find me": right up to them)
        c.attend = k.id if gap < 2.5 or k.kind != "person" else None
        if gap < near + 0.05 or self._walk(d, p, c, k.pos[:2] + v / max(gap, 0.01) * near if k.kind != "person" else self.skills.by_them(d, t, k, near, k.pos[:2] + v / max(gap, 0.01) * near), 0.12):
            c.attend = k.id
            if self._facing(d, c, math.atan2(-v[1], -v[0]), 0.35):
                self.found = k.id if k.kind == "person" else None
                if s["m"] == "find":
                    self.over(d, t, True, "", f"You have found {self.called(d, k)}{self.whereabouts(d, k.pos)}.")
                elif s["m"] == "go":
                    self.over(d, t)
                return True
        return False

    def called(self, d, k) -> str:
        return next((n.capitalize() for n, i in self.people.items() if i == k.id), "them") if k.kind == "person" else self.skills.name(d, k) if k.kind != "thing" else k.size

    def do_tell(self, d, p, c, s) -> None:
        """Find them, go up to them, say it. Only said within earshot is it done; not found, the message is kept (the scene loop does that)."""
        if s["p"] in EVERY:
            return self.tell_all(d, p, c, s)
        if self.stage == 0:
            n = self.i
            if self.do_find(d, p, c, s) and self.i == n:
                self.stage, self.said_t = 1, p.t
                self.events.append(dict(type="say", t=p.t, id=self.number, i=self.steps[self.i][1][0], text=s["text"], to=self.seen(d, s["p"], p.t).id))
            return
        k = self.track(d, s["p"])
        c.attend = k.id if k is not None else None
        if p.self_speaking:
            self.stage = 2
        elif self.stage == 2 or p.t - self.said_t > 1.0 + 0.4 * len(s["text"].split()):
            self.over(d, p.t, True, "", f"You have told {self.called(d, k) if k is not None else 'them'}: \"{s['text']}\"")

    def tell_all(self, d, p, c, s) -> None:
        """Round the whole floor, and to everybody it comes across but whoever sent it: up to within earshot, and say it. Whoever stands near enough hears it as well."""
        t = p.t
        if self.looking is None:
            self.looking, self.told, self.now = Search(self, d, t, "person_"), {}, None
        near = [k for k in d.tracks.values() if k.kind == "person" and t - k.seen_t < 1.5 and k.id not in self.told and k.id != self.asked]
        if self.now is None and near:
            k = min(near, key=lambda k: float(np.hypot(*(k.pos - d.pos))))
            v = d.pos - k.pos[:2]
            gap = float(np.hypot(*v))
            c.attend = k.id
            if self.looking.got != k.id:
                self.looking.got, self.route, self.looking.to, self.looking.t_look, self.looking.turned = k.id, None, None, t, 0.0
            if gap < 1.35 or self._walk(d, p, c, self.skills.by_them(d, t, k, 1.2, k.pos[:2] + v / max(gap, 0.01) * 1.2), 0.15):
                c.attend = k.id
                if self._facing(d, c, math.atan2(-v[1], -v[0]), 0.35):
                    self.now, self.said_t, self.stage = k.id, t, 1
                    self.events.append(dict(type="say", t=t, id=self.number, i=self.steps[self.i][1][0], text=s["text"], to=k.id))
            return
        if self.now is not None:  # saying it
            c.attend = self.now
            if p.self_speaking:
                self.stage = 2
            elif self.stage == 2 or t - self.said_t > 1.0 + 0.4 * len(s["text"].split()):
                for k in d.tracks.values():
                    if k.kind == "person" and t - k.seen_t < 4.0 and (k.id == self.now or float(np.hypot(*(k.pos - d.pos))) < 1.8) and k.id != self.asked:
                        self.told[k.id] = self.called(d, k)
                self.told.setdefault(self.now, "them")
                self.now, self.stage = None, 0
            return
        words = self.looking.step(self, d, p, c, None)
        if words:
            names = list(self.told.values())
            if not names:
                return self.over(d, t, False, "nowhere", words.replace("they are nowhere", "there is nobody else"))
            who = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            self.over(d, t, True, "", f"You have told {who}: \"{s['text']}\" You came across nobody else.")

    def do_play(self, d, p, c, s) -> None:
        """A game, from the first call to who has won. With somebody who is not here it goes to them first."""
        if self.game is None:
            from .play import Game

            who = s.get("p") or "you"
            k = self.track(d, who) if who in ("you", "me", "them") or who in self.people or who in self.names else None
            if who in self.people and (k is None or p.t - k.seen_t > 8.0) and self.stage == 0 and s["name"] != "seek":
                n = self.i
                if not self.do_find(d, p, c, dict(m="tell", p=who)) or self.i != n or self.steps[self.i][0] is not s:
                    return
                k = self.seen(d, who, p.t)
            self.stage = 1
            self.game = Game(s["name"], k.id if k is not None else self.you, s.get("c"), d, self, p.t)
        self.game.step(self, d, p, c)

    def playing(self):
        """The game that it is in the middle of, or None."""
        return self.game if 0 <= self.i < len(self.steps) and self.steps[self.i][0]["m"] == "play" else None

    def do_timer(self, d, p, c, s) -> None:
        self.events.append(dict(type="timer", t=p.t, step=s, who=self.you))
        self.over(d, p.t)

    def do_path(self, d, p, c, s) -> None:
        if self.stage == 0:
            ground = self.skills.ground(d, p.t, people=False)
            self.points = []
            for q in s["p"]:
                a = self.resolve(d, q)
                at = None if a is None else self.floor(ground, d.pos, a.at) if a.track is None or not a.track.solid else self.skills.beside(d, p.t, a.track)
                if at is None:
                    return self.over(d, p.t, False, "cannot", f"there is no floor for you to stand on at {q}.")
                self.points.append(at)
            self.stage = 1
        n = self.stage - 1
        to = self.points[n]
        last = n == len(self.points) - 1
        if self._walk(d, p, c, to, 0.10 if last else 0.15):
            if last:
                return self.over(d, p.t)
            self.stage, self.route = self.stage + 1, None
            self.do_path(d, p, c, s)

    def do_ring(self, d, p, c, s) -> None:
        if self.stage == 0:
            a = self.resolve(d, s["p"])
            way = s.get("way", "")
            if way == "other":
                way = {1: "right", -1: "left"}.get(self.last_way, "right")
            self.stage = 1
            self.skills.start("ring", p.t, d, a, laps=float(s.get("n", 1)), way=way, r=float(s.get("r", 0.0)), back=bool(s.get("back")))
        self._skill(d, p, c)

    def do_push(self, d, p, c, s) -> None:
        if s["p"].startswith("round:"):
            return self._push_round(d, p, c, s)
        if self.stage == 0:
            if d.cfg["finds"] > 0.5 and self.resolve(d, s["p"]) is None:  # whoever it is for has gone out of its mind: it looks for them first
                if s["p"] in ("you", "goal") or s["p"] in self.people:
                    self.do_find(d, p, c, dict(m="kickoff", p=s["p"] if s["p"] != "you" else self.you or "you"))
                    return
                return self.over(d, p.t, False, "lost", f"you have lost sight of where {s['p']} is.")
            self.stage = 1
            self.route = None
            self.skills.start("push", p.t, d, self.resolve(d, s["p"]), once=s["m"] == "kick", hard=s.get("how") == "hard", soft=s.get("how") == "soft")
        self._skill(d, p, c)

    do_kick = do_push

    def _push_round(self, d, p, c, s) -> None:
        """The ball right round a thing: from one place to the next on the way round it, a small target each time."""
        if self.stage == 0:
            a = self.resolve(d, s["p"][6:])
            ball = d.tracks.get("ball")
            ring = None if a is None or a.track is None else self.skills.loop_for_ball(d, p.t, a.track)
            if ring is None:
                return self.over(d, p.t, False, "cannot", f"there is no way round {a.name if a else 'it'} for you and a ball.")
            way = s.get("way") or "left"
            if way == "other":
                way = {1: "right", -1: "left"}.get(self.last_way, "right")
            ring = ring if way == "left" else ring[::-1]
            i = int(np.argmin(np.hypot(*(ring - (ball.pos if ball is not None else d.pos)).T)))
            ring = np.roll(ring, -i, axis=0)
            n = max(int(round(0.04 * len(ring) / 0.75)), 4)
            self.points = [ring[int(len(ring) * k / n)] for k in range(1, n)] + [ring[0]]
            self.stage, self.sum = 2, 0
            self.skills.start("push", p.t, d, Aim(self.points[0], name="the next corner"))
        self.skills.run(d, p, c)
        if self.skills.result is None:
            return
        why, words, more = self.skills.result
        self.sum += more.get("touches", 0)
        if why:
            return self.over(d, p.t, False, why, f"you got the ball {self.stage - 2} of {len(self.points)} corners round: " + words, touches=self.sum)
        self.stage += 1
        if self.stage - 2 >= len(self.points):
            return self.over(d, p.t, True, "", f"You have taken the ball right round, in {self.sum} touches.", touches=self.sum)
        self.skills.start("push", p.t, d, Aim(self.points[self.stage - 2], name="the next corner"))

    def _skill(self, d, p, c) -> None:
        self.skills.run(d, p, c)
        if self.skills.result is not None:
            why, words, more = self.skills.result
            if self.steps[self.i][0]["m"] == "ring":
                self.last_way = getattr(self.skills, "way", 0) or self.last_way
            self.over(d, p.t, not why, why, words, **more)

    def whereabouts(self, d, at) -> str:
        """", by the toy box", for a report: whoever sent it wants to know where. Nothing if nothing with a name is near."""
        gap, name = min(((float(np.hypot(*(self.skills.nearest(k, at[:2]) - at[:2]))), k) for k in d.tracks.values() if k.kind == "obstacle" and k.size not in ("wall", "banister", "chair", "table_leg", "rug", "window")),
                        key=lambda q: q[0], default=(9.0, None))
        return "" if gap > 1.0 else ", in the kitchen" if name.size == "kitchen" else f", by {self.skills.name(d, name)}"

    def near(self, d, at=None) -> str:
        """Where it stands (or something lies), by what is nearest of the things that have a name."""
        at = d.pos if at is None else np.asarray(at)[:2]
        k = min((k for k in d.tracks.values() if k.kind == "obstacle" and k.size not in ("wall", "banister", "chair", "table_leg", "rug", "window")), key=lambda k: float(np.hypot(*(self.skills.nearest(k, at) - at))), default=None)
        return "" if k is None else f"by {self.skills.name(d, k)}" if k.size != "kitchen" else "in the kitchen"

    def do_turn(self, d, p, c, s) -> None:
        heading = d.yaw
        if self.turn_origin is not None:
            origin, start = self.turn_origin
            free = d.where.free
            heading = float(free[2])
            # Carry the target into the corrected map too. Otherwise an
            # "ahead" after the turn would steer back toward the stale pose.
            angle = d.yaw - heading
            cs, sn = math.cos(angle), math.sin(angle)
            self.here = d.pos + np.array([[cs, -sn], [sn, cs]]) @ (origin - free[:2])
            self.yaw0 = wrap(start + angle)
            self.meant = self.here, wrap(self.yaw0 + math.radians(s["deg"]))
        self.turned += wrap(heading - self.yaw1)
        self.yaw1 = heading
        left = math.radians(s["deg"]) - self.turned
        if d.cfg.get("settle_turn", 0.) >= .5 and d.steer is not None:
            from .pivot import Pivot
            if self.pivot is None:
                if abs(left) < .10:
                    # The compiler also uses a zero turn for an in-place pause.
                    return self.over(d, p.t)
                self.pivot = Pivot()
                self.pivot_side = 1 if left > 0 else -1
            d.steer.spoke = True
            rate = self.pivot.request(p.t, self.turned, left, float(d._cmd[2]), d.dt,
                                      d.cfg["turn_max"], d.steer.least)
            if rate is None:
                return self.over(d, p.t)
            # Do not sweep the head across the body on tiny sign changes
            # during the hold. A real correction checks the new side.
            if rate:
                self.pivot_side = 1 if rate > 0 else -1
            c.preview = self.pivot_side
            c.gaze_point = None
            c.drive = (0., rate, 0.)
            return
        if abs(left) < 0.10:
            return self.over(d, p.t)
        if d.cfg.get("turn_care", 0.) >= .5:
            # Release the default straight-ahead gaze for the side check.
            c.gaze_point = None
        c.drive = (0.0, self.skills.spin(d, left), 0.0)

    def do_face(self, d, p, c, s) -> None:
        a = self.resolve(d, s["p"])
        if a is None:
            return self.over(d, p.t, False, "lost", f"you have lost sight of where {s['p']} is.")
        v = a.at - d.pos
        c.attend = a.track.id if a.track is not None else None
        c.gaze_point = None if c.attend else np.array([*a.at, 0.2])
        if self._facing(d, c, math.atan2(v[1], v[0])):
            self.over(d, p.t)

    def _straight(self, d, p, c, along: float, far: float) -> None:
        """Straight, ``along`` its heading at the start (0 ahead, pi backwards, +-pi/2 sideways), facing the same way throughout."""
        way = self.yaw0 + along
        u = np.array([math.cos(way), math.sin(way)])
        gone = float((d.pos - self.here) @ u)
        left = far - gone
        if left < 0.04:
            return self.over(d, p.t)
        ground = self.skills.ground(d, p.t)
        room = ground.room(d.pos + np.linspace(0.04, min(left, 0.25), 4)[:, None] * u)
        if room.min() < -0.05 and room[0] < float(ground.room(d.pos)[0]) + 0.01:
            if gone > 0.6 * far and gone > 0.15:
                return self.over(d, p.t)
            return self.over(d, p.t, False, "blocked", f"you got {max(gone, 0.0):.1f} m of the {far:g} m: {near_name(self.skills, d, d.pos + 0.25 * u)} is in the way.")
        pace = d.cfg["back_pace"] if along == math.pi else 0.0
        if pace > 0.0:  # straight back at a walk: what makes these legs fall is a step to the side or a sharp turn with it, so there is hardly any of either
            aside = float((self.here - d.pos) @ np.array([-math.sin(self.yaw0), math.cos(self.yaw0)]))
            c.drive = (-min(pace, max(1.6 * left, 0.06)), float(np.clip(1.5 * wrap(self.yaw0 - d.yaw), -0.6, 0.6)), float(np.clip(1.0 * aside, -0.03, 0.03)))
            return self._stuck(d, p.t)
        to = self.here + (gone + min(left, 0.25)) * u - d.pos  # back onto the line if it has swayed off it
        c.drive = self.skills.step_to(d, to, max(left, 0.06), face=self.yaw0)
        self._stuck(d, p.t)

    def do_ahead(self, d, p, c, s) -> None:
        self._straight(d, p, c, 0.0, s["d"])

    def do_back(self, d, p, c, s) -> None:
        self._straight(d, p, c, math.pi, s["d"])

    def do_side(self, d, p, c, s) -> None:
        self._straight(d, p, c, math.copysign(math.pi / 2, s["d"]), abs(s["d"]))

    def do_look(self, d, p, c, s) -> None:
        q, for_ = s["p"], s.get("s", LOOK_S)
        ang, z, far = d.yaw, 0.35, 2.0
        if q == "around":
            for_ = s.get("s", 3.0)
            ang += 1.2 * math.sin(2 * math.pi * self.used / for_)
        elif q in ("left", "right"):
            ang += 1.2 if q == "left" else -1.2
        elif q == "up":
            z, far = 2.2, 1.2
        elif q == "down":
            z, far = 0.0, 0.3
        else:
            a = self.resolve(d, q)
            if a is None:
                return self.over(d, p.t, False, "lost", f"you have lost sight of where {q} is.")
            if a.look is not None:
                c.gaze_point = a.look
            elif a.track is not None and a.track.kind == "person":
                c.attend, c.gaze_point = a.track.id, None
            elif a.track is not None and a.track.solid:
                c.gaze_point = np.array([*self.skills.nearest(a.track, d.pos), 0.45])
            else:
                c.gaze_point = np.array([*a.at, 0.1])
        if q in GAZE:
            c.gaze_point = np.array([d.pos[0] + far * math.cos(ang), d.pos[1] + far * math.sin(ang), z])
        if self.used >= for_:
            self.over(d, p.t)

    def do_low(self, d, p, c, s) -> None:
        d.low = 1.0
        if self.used >= s.get("s", LOW_S):
            d.low = d.low if "s" not in s else 0.0  # (without a time it stays down until "tall" or the end)
            self.over(d, p.t)

    def do_tall(self, d, p, c, s) -> None:
        d.low = 0.0
        if self.used >= 0.5:
            self.over(d, p.t)

    def do_act(self, d, p, c, s) -> None:
        from .decider import ACTS as BIG, EMOTES, POSES, WHOLE

        name = dict(peck="sniff").get(s["name"], s["name"])
        if self.stage == 0:
            self.stage = 1
            d.emote(name, p.t)
            self.events.append(dict(type="act", t=p.t, name=name))
        small = WHOLE.get(name, name)
        if self.used >= (d.whole.get(name) or BIG.get(small) or EMOTES.get(small) or POSES[small][1] + 0.7):
            self.over(d, p.t)

    def do_sound(self, d, p, c, s) -> None:
        if self.stage == 0:
            self.stage = 1
            self.events.append(dict(type="sound", t=p.t, name=s["name"]))
        if self.used >= 0.9:
            self.over(d, p.t)

    def do_say(self, d, p, c, s) -> None:
        """It stands still for it; whoever speaks for it (the scene loop) says the words."""
        c.attend = self.you if self.you in d.tracks else None
        c.gaze_point = None if c.attend else c.gaze_point
        if self.stage == 0:
            self.stage = 1
            self.events.append(dict(type="say", t=p.t, id=self.number, i=self.steps[self.i][1][0], text=s["text"]))
        elif p.self_speaking:
            self.stage = 2
        elif self.stage == 2 or self.used > 1.0 + 0.4 * len(s["text"].split()):
            self.over(d, p.t)

    def do_means(self, d, p, c, s) -> None:
        """What is in quark/means.py, in the middle of a plan: the scene loop begins it (``job``) and it stands still until that is over. For a picture it turns to them first: to the middle of all
        whom it has just seen near them. If the step before was a look at something, it goes on looking there."""
        before, you = self.steps[self.i - 1][0] if self.i else {}, self.track(d, "you")
        if before.get("m") == "look":
            self.do_look(d, p, c, dict(before, s=1e9))
        elif s["m"] in ("read", "photo") and before.get("m") not in ("find", "go", "face", "low") and you is not None:
            off = lambda k: math.atan2(k.pos[1] - d.pos[1], k.pos[0] - d.pos[0])
            way = [wrap(off(k) - off(you)) for k in d.tracks.values() if k.kind == "person" and p.t - k.seen_t < 10.0 and s["m"] == "photo"]
            way = [a for a in way if abs(a) < 0.6] or [0.0]
            c.attend = you.id
            if self.stage == 0 and self.used < 5.0 and (not self._facing(d, c, wrap(off(you) + (min(way) + max(way)) / 2)) or self.used < 1.0):
                return
        if self.stage == 0:
            self.stage, self.job = 1, None
            self.events.append(dict(type="means", t=p.t, step=s))
        elif self.job is not None and self.job.done:
            self.over(d, p.t, self.job.ok, "" if self.job.ok else "cannot", self.job.words)

    do_music = do_weather = do_web = do_read = do_photo = do_switch = do_means

    def do_wait(self, d, p, c, s) -> None:
        c.attend = self.you if self.you in d.tracks and p.t - d.tracks[self.you].seen_t < 5.0 else None
        c.gaze_point = None if c.attend else c.gaze_point
        if self.used >= s["s"]:
            self.over(d, p.t)

    def do_until(self, d, p, c, s) -> None:
        you, what = d.tracks.get(self.you) if self.you else None, s["c"]
        if what.startswith("you") and you is not None:
            c.attend, c.gaze_point = you.id, None
        elif what.startswith("ball") and "ball" in d.tracks:
            c.gaze_point = np.array([*d.tracks["ball"].pos, 0.05])
        ball, seen = d.tracks.get("ball"), p.t
        yes = False
        if what == "you_move":
            yes = you is not None and you.moving and seen - you.seen_t < 0.3
        elif what == "you_speak":
            yes = d.heard_t > self.since
        elif what == "you_near":
            yes = you is not None and seen - you.seen_t < 1.0 and float(np.hypot(*(you.pos - d.pos))) < 1.0
        elif what == "ball_still":
            yes = ball is not None and seen - ball.seen_t < 0.5 and not ball.moving and self.used > 0.5
        elif what == "ball_in":
            goal = self.track(d, "goal")
            yes = ball is not None and goal is not None and seen - ball.seen_t < 1.0 and not ball.moving and self.skills.inside_goal(goal, ball.pos)
        if yes or self.used >= s.get("s", UNTIL_S):
            self.over(d, p.t)


def shared_cases() -> tuple[int, list]:
    """Return the number of parser cases and details of any mismatches."""
    import json
    from pathlib import Path

    f = json.loads((Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "plans.json").read_text())
    known = set(f["known"]).__contains__
    wrong = []
    for x in f["cases"]:
        got = parse(x["text"], known, strict=True)
        if got["steps"] != x["steps"] or got["bad"] != x.get("bad", []) or got.get("over", "") != x.get("over", ""):
            wrong.append((x["text"], x["steps"], got))
    return len(f["cases"]), wrong


if __name__ == "__main__":
    import os
    import sys

    if len(sys.argv) > 1:
        os.environ.setdefault("QUARK_NEXT", "1")
        from ..house import GOAL_SPOT, Floor
        from ..trials import _asked, _carry_out

        q, w, _ = _asked(23, 0, Floor(ball=(-0.35, 0.2), goal=GOAL_SPOT))
        r = _carry_out(q, w, sys.argv[1], (-0.8, 0.6, 0.0), 300.0)
        print(f"{r['seconds']:.0f} s, {r['falls']} falls. {r['report'][1] if r['report'] else 'Not finished.'}")
        raise SystemExit(0)
    n, wrong = shared_cases()
    print(f"{n - len(wrong)} of {n} shared cases")
    for w in wrong:
        print("  ", *w, sep="\n     ")
    raise SystemExit(1 if wrong else 0)
