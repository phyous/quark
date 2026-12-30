"""People with an evening of their own (generation 20's scenes): they decide for themselves what they do.

In the scenes until then a person had a script, or a purpose and a number of lines to say to the duck, and only talked. Nobody could creep up
on it, hide from it or roll it a ball, and nobody could leave it standing. So nothing could be learned about the one thing that an evening is
for: whether anybody wants to do something with it.

Here a language model is asked, at the moments at which a person would think again (spoken to, something has ended, half a minute has gone by),
what they say and what they do, and the body carries it out: creeping only while the duck looks away, and freezing late; hiding where it cannot
see them; walking about by its warmer and colder. They are told to be who they are and not to help the duck. Everything they go by is what they
could see and hear, so it is the same for every generation.

    ("live", own, purpose)      the step of a script: ``own`` is what they are busy with, where, and how that looks; ``purpose`` what they are after today

``starts(trace)`` counts how often somebody begins something with the duck of their own accord."""

from __future__ import annotations

import math
import re

import numpy as np

SCHEMA = {
    "type": "object",
    "properties": {
        "feel": {"type": "string"},
        "say": {"type": "string"},
        "to": {"type": "string"},
        "do": {"type": "string", "enum": ["carry_on", "with_duck", "sit_by_duck", "creep", "hide", "count_and_look", "search", "roll_ball", "follow_duck", "watch", "go", "leave"]},
        "where": {"type": "string"},
        "seen": {"type": "string"},
    },
    "required": ["feel", "say", "to", "do", "where", "seen"],
    "additionalProperties": False,
}
SYSTEM = """You play one person at home, in a film that has no plot: an ordinary stretch of a day in a family's living room. In the house lives Quark, a small robot duck: forty centimetres tall, it walks slowly, it can talk, it cannot lift things or climb stairs. It has been here for some weeks. Nobody is testing it and nobody has to be nice to it.

You are asked now and again what this person does next. Decide as that person would, at that moment, and not as somebody who wants the duck to do well or the scene to be lively. People at home mostly get on with what they are doing. They answer when they are spoken to if they feel like it, in a few words. They are bored, amused, tired, busy, cross, curious. They join in with something if it tempts them, stop when it stops being fun, and walk off in the middle. If the duck is dull, they lose interest in it; if it is good company, they come back to it by themselves. A child wants to DO things, not to be talked to, and gets bored within a minute of talk.

What you give:
- feel: in a few words, what is going on in this person right now.
- say: what they say aloud now, or empty. Short, the way people talk at home. Empty is common.
- to: duck, or the name of the person it is said to; empty if nothing is said.
- do: what their body does from now on, until they are asked again:
  carry_on: go on with (or go back to) what they are busy with
  with_duck: go to the duck and be with it, standing. sit_by_duck: sit down on the floor by it
  creep: the game in which one turns its back and the others creep up: go nearer whenever the duck is not looking, and freeze when it looks
  hide: hide somewhere for the duck to find you. count_and_look: shut your eyes, count, then look for the duck, which has hidden
  search: walk about the room to find what is hidden or what the duck has thought of, going by what it says of warm and cold
  roll_ball: get the ball and roll it to the duck. follow_duck: walk along with it. watch: stay where you are and watch it
  go: walk to a place in the house, named in where (sofa, coffee table, bookshelf, kitchen, dining table, toy box, front door, stairs). leave: go out of the room
- where: only with go.
- seen: what somebody across the room would see of them now, in a few words (sitting on the floor with a jigsaw, one sock off)."""

PLACES = {"sofa": (-1.2, -1.85), "coffee table": (-1.9, -0.7), "bookshelf": (1.5, 2.2), "kitchen": (2.6, -0.6), "dining table": (0.75, -1.1), "toy box": (-2.9, -2.1),
          "front door": (-3.0, 0.9), "stairs": (-2.0, 1.6), "rug": (-1.2, -0.45), "window": (-0.1, -2.4)}
HIDING = (((2.85, 1.5), "behind the kitchen counter"), ((2.7, 0.55), "in the kitchen, behind the counter"), ((0.8, -2.1), "under the dining table"), ((-2.55, -2.6), "beside the sofa, between it and the toy box"),
          ((2.5, 2.7), "round the side of the bookshelf"), ((-0.05, -2.65), "at the end of the sofa, behind the cushions"))
HID_SEE = 1.25  # m: from how near somebody hidden can be made out
LOOKS_AT = 0.95  # rad: as long as its face is within this of them, they think that it sees them


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Living:
    """What one person is up to. ``step`` moves their body; ``think`` asks the model."""

    def __init__(self, person, world, own: dict, purpose: str):
        self.p, self.own, self.purpose = person, own, purpose
        self.rng = np.random.default_rng(world.seed * 1009 + sum(map(ord, person.id)))
        self.child = person.kind == "child"
        self.tall = person.height
        self.do, self.where = "carry_on", ""
        self.why = None  # what there is to decide about: (time it is due, in words)
        self.next_idle = world.t + float(self.rng.uniform(8.0, 22.0))
        self.heard = len(world.utterances)  # up to where they have taken in what was said
        self.line = None
        self.route: list = []
        self.route_to = None
        self.state: dict = {}
        self.calls = 0
        self.busy = own.get("busy", "")

    # ---- moving about

    def ground(self, world):
        g = getattr(world, "_people_ground", None)
        if g is None:
            from .house import ROOM, STAIRS_DOWN
            from .mind.skills import Ground

            boxes = [(*o.pos, *o.box, 0.16) for o in world.obstacles if o.solid and o.box and o.kind != "wall"] + [((STAIRS_DOWN[0] + STAIRS_DOWN[1]) / 2, (STAIRS_DOWN[2] + STAIRS_DOWN[3]) / 2, 0.65, 0.5, 0.1)]
            discs = [(*o.pos, o.radius, 0.14) for o in world.obstacles if o.solid and not o.box]
            g = world._people_ground = Ground(boxes, discs, ROOM)
        return g

    def walk(self, world, to, dt: float, speed: float | None = None, stop: float = 0.08) -> bool:
        """Round the furniture, and round the duck. True once there."""
        p, to = self.p, np.asarray(to, dtype=float)
        if float(np.hypot(*(to - p.pos))) <= stop:
            p.moving = False
            return True
        if self.route_to is None or float(np.hypot(*(self.route_to - to))) > 0.25:
            g = self.ground(world)
            path = g.path(g.at[g.nearest_free(p.pos)] if g.room(p.pos)[0] < 0 else p.pos, g.at[g.nearest_free(to)] if g.room(to)[0] < 0 else to)
            self.route = [np.asarray(q, dtype=float) for q in path[1:]] + [to] if path is not None and len(path) > 1 else [to]
            self.route_to = to.copy()
        while len(self.route) > 1 and float(np.hypot(*(self.route[0] - p.pos))) < 0.12:
            self.route.pop(0)
        p._walk(self.route[0], dt, speed=speed, stop=0.02 if len(self.route) == 1 else 0.05)
        d = p.pos - world.duck_pos
        keep, dist = p.radius + world.duck_radius + 0.10, float(np.hypot(*d))
        if dist < keep:
            p.pos = world.duck_pos + d / (dist + 1e-9) * keep
        return float(np.hypot(*(to - p.pos))) <= stop

    def eyed(self, world) -> bool:
        """Is the duck's face turned to them?"""
        v = self.p.pos - world.duck_pos
        f = getattr(world, "duck_face", None)
        a = world.duck_yaw if f is None else math.atan2(f[1], f[0])
        return abs(_wrap(math.atan2(v[1], v[0]) - a)) < LOOKS_AT

    def open_to_duck(self, world) -> bool:
        """Nothing that hides a small thing on the floor stands between."""
        a, b = self.p.pos, world.duck_pos
        q = a + np.linspace(0.05, 0.95, 24)[:, None] * (b - a)
        for o in world.obstacles:
            if o.solid and o.box and o.kind != "wall" and (np.abs(q - o.pos) < np.asarray(o.box)).all(axis=1).any():
                return False
        for m in ((0.8, -2.1),):  # under the dining table, behind the chairs
            if float(np.hypot(*(b - np.array(m)))) < 0.55 and float(np.hypot(*(a - b))) > 1.5:
                return False
        return True

    def record(self, world, words: str) -> None:
        world.events.append(dict(t=world.t, type="does", by=self.p.id, record=f"{self.p.name} {words}"))

    # ---- one step

    def step(self, world, dt: float) -> bool:
        p, t = self.p, world.t
        self._listen(world)
        if self.why is None and t > self.next_idle:
            self.why = (t, "Some time has gone by." if self.do != "carry_on" else "Half a minute or so has gone by, and you have been getting on with what you are busy with.")
        if self.line is None and self.why is not None and t >= self.why[0] and not [u for u in world.speaking() if u.speaker != "tv"]:
            self.think(world, self.why[1])
        getattr(self, "_" + self.do)(world, dt)
        if self.line is not None and t >= self.line[0] and not [u for u in world.speaking() if u.speaker not in ("tv", p.id)]:
            self._say(world, *self.line[1:])
            self.line = None
        return False

    def _listen(self, world) -> None:
        """What has just been said, once it is over: is it for them to answer?"""
        p, t = self.p, world.t
        while self.heard < len(world.utterances) and world.utterances[self.heard].t1 <= t:
            u = world.utterances[self.heard]
            self.heard += 1
            if u.speaker in (p.id, "tv") or self.why is not None and self.why[0] <= t:
                continue
            far = float(np.hypot(*(u.pos - p.pos)))
            named = re.search(rf"\b{p.name}\b", u.text, re.I) is not None or (self.child is False and re.search(r"\b(dad|daddy|mum|mummy)\b", u.text, re.I) and u.speaker != "quark")
            others = [q for q in world.people if q.id != p.id and not q.gone and not q.unseen and q.id != "tv"]
            if u.speaker == "quark":
                self.state["duck_t"] = u.t1
                for line in p.said[-3:]:
                    if line["to_duck"] and line["answered"] is None and -0.2 <= u.t0 - line["t_end"] < 9.0 and (far < 4.5):
                        line["answered"] = u.t0
                game = self._in_game(world, u.text)
                if game or getattr(u, "wordless", False) and not (self.eyed(world) and far < 1.6 and self.do in ("with_duck", "sit_by_duck")):
                    continue
                someone = any(re.search(rf"\b{q.name}\b", u.text, re.I) for q in others)
                last = next((w.speaker for w in reversed(world.utterances[:self.heard - 1]) if w.speaker not in ("quark", "tv") and w.to_duck), None)
                if far < 4.5 and (named or (not someone and (last == p.id and t - self.state.get("said_t", -99) < 25 or (last != p.id and self.eyed(world) and far < 2.5) or not others))):
                    self.why = (t + float(self.rng.uniform(0.4, 1.1)), f"The duck has just said to you: \"{u.text}\"")
            elif not u.to_duck and far < 5.0 and (named or getattr(u, "whom", None) == p.id):
                self.why = (t + float(self.rng.uniform(0.4, 1.0)), f"{world.person(u.speaker).name} has just said to you: \"{u.text}\"")

    def _in_game(self, world, text: str) -> bool:
        """Words of a game that their body answers without having to think."""
        name = re.search(rf"\b{self.p.name}\b", text, re.I) is not None
        if self.do == "creep":
            if re.search(r"\b(back|moved|moving|step|saw that|caught)\b", text, re.I) and name:
                self.state["sent_back"] = True
                self.state["caught"] = self.state.get("caught", 0) + 1
                self.record(world, "was seen moving, and goes back to the start")
                return self.state["caught"] < 3  # (after the third time they have something to say about it)
            return re.search(r"^one\b.*\bduck\b|^(statues|hm|nobody moved|very still|start over there|right back)", text, re.I) is not None
        if self.do == "search":
            w = "hot" if re.search(r"\bhot\b", text, re.I) else "warm" if re.search(r"\bwarm", text, re.I) else "cold" if re.search(r"\bcold", text, re.I) else None
            if w and not re.search(r"\bthere\. |that is it|you walk", text, re.I):
                self.state["told"] = w
                return True
            return re.search(r"you walk", text, re.I) is not None
        if self.do == "hide":
            return re.search(r"\b(one\. two|six\. seven|not (by|behind|under|in|on)|nobody (by|behind|under|in|on))\b", text, re.I) is not None
        return False

    def _say(self, world, text: str, to: str) -> None:
        from .world import Utterance, speech_seconds

        p = self.p
        duck = to == "duck"
        if duck:
            p._face(world.duck_pos)
            p.looking_at_duck = self.do != "hide"
        dur = speech_seconds(text)
        p.speaking_until = world.t + dur
        u = Utterance(p.id, text, world.t, world.t + dur, p.pos.copy(), duck)
        u.whom = None if duck else next((q.id for q in world.people if q.name.lower() == to.lower()), None)
        world.utterances.append(u)
        p.said.append(dict(text=text, t=world.t, t_end=world.t + dur, answered=None, to_duck=duck))
        self.state["said_t"] = world.t + dur

    def think(self, world, why: str) -> None:
        """Ask the model what they do now."""
        from .mind.llm import ask_json

        p, t = self.p, world.t
        self.why = None
        self.next_idle = t + float(self.rng.uniform(16.0, 30.0) if self.child else self.rng.uniform(24.0, 45.0))
        if world.actor is None:
            return
        self.calls += 1
        names = {q.id: q.name for q in world.people}
        lines = [f"{'The duck' if u.speaker == 'quark' else 'You' if u.speaker == p.id else names.get(u.speaker, 'someone')}: {u.text}" for u in world.utterances[-14:] if float(np.hypot(*(u.pos - p.pos))) < 6.0]
        house, d = world.house, float(np.hypot(*(world.duck_pos - p.pos)))
        seen = self.open_to_duck(world) or d < 1.2
        where = [f"You are {house.area(p.pos).replace(', on tile', '').replace(', on the rug', '')}, {self.saw()}."]
        where.append((f"The duck is {d:.1f} m from you, {house.where(world.duck_pos)}, " + ("its face turned to you" if self.eyed(world) else "its face turned away from you") + ".") if seen else "You cannot see the duck.")
        where += [f"{q.name} is {float(np.hypot(*(q.pos - p.pos))):.1f} m from you: {q.looks}." for q in world.people if q.id not in (p.id, "tv") and not q.gone and not q.unseen]
        done = [e["record"] for e in world.events if e["type"] == "does" and t - e["t"] < 90.0][-6:]
        if world.ball is not None:
            where.append(f"The ball lies {house.where(world.ball.pos)}, {float(np.hypot(*(world.ball.pos - p.pos))):.1f} m from you.")
        kind = p.age or {"child": "a child of about six", "adult": "an adult", "elder": "an older person", "jogger": "an adult"}[p.kind]
        user = (f"You are {p.name}, {kind}. {p.persona}\n\nToday: {self.purpose}\nWhat you are busy with: {self.busy or 'nothing much'}.\n\n" + " ".join(where)
                + ("\n\nWhat has been going on:\n" + "\n".join(done) if done else "") + ("\n\nWhat has been said, the latest last:\n" + "\n".join(lines) if lines else "")
                + f"\n\nWhat you have been doing up to now: {self.do}{f' ({self.where})' if self.where else ''}. {why}\n\nWhat now?")
        out = world.living(SYSTEM, user, SCHEMA) if getattr(world, "living", None) else ask_json(SYSTEM, user, SCHEMA, LIVING_MODEL, "low")
        say = re.sub(r"\s+", " ", re.sub(r"\*[^*]*\*|\([^)]*\)", " ", out["say"])).strip().strip('"')
        if say:
            to = out["to"].strip().lower()
            self.line = (t + 0.05, say, "duck" if to in ("duck", "quark", "the duck") else out["to"].strip())
        old = (self.do, self.where)
        new = (out["do"], out["where"].strip().lower() if out["do"] == "go" else "")
        if out["seen"].strip():
            p.looks = re.sub(r"^(he|she|they)( is|'s| are)? ", "", out["seen"].strip().rstrip("."), flags=re.I)[:160]
        world.events.append(dict(t=t, type="mind", by=p.id, feel=out["feel"], do=new[0], why=why))
        if new != old or new[0] in ("roll_ball",):
            self._begin(world, *new)

    def saw(self) -> str:
        return self.p.looks or "standing"

    def _begin(self, world, do: str, where: str) -> None:
        p, _own = self.p, self.own
        was = self.do
        self.do, self.where, self.state = do, where, dict(since=world.t, told=None, **{k: v for k, v in self.state.items() if k in ("said_t", "duck_t")})
        self.route_to = None
        p.height, p.see = self.tall, None
        if was == "hide" and do != "hide":
            self.record(world, "comes out")
        words = dict(with_duck="goes to the duck", sit_by_duck="sits down on the floor by the duck", creep="plays along: creeps up on the duck", hide="runs off to hide", count_and_look="shuts eyes and counts",
                     search="walks about the room, looking for it", roll_ball="goes to get the ball", follow_duck="walks along with the duck", watch="watches the duck", leave="goes out of the room",
                     go=f"goes to the {where or 'other end of the room'}").get(do)
        if do == "carry_on" and was not in ("carry_on", "watch"):
            words = f"goes back to {self.busy}" if self.busy else "goes back to doing nothing much"
        if words:
            self.record(world, words)

    # ---- what their body does

    def _spot(self):
        return np.asarray(self.own["at"], dtype=float)

    def _carry_on(self, world, dt) -> None:
        p = self.p
        p.looking_at_duck = world.t < p.speaking_until and bool(p.said) and p.said[-1]["to_duck"]
        if p.looking_at_duck:
            return
        there = self.walk(world, self._spot(), dt, speed=min(p.speed, 1.0))
        if there:
            p.height = self.own.get("height", self.tall)
            if not p.looking_at_duck and "faces" in self.own:
                p._face(self.own["faces"])

    def _watch(self, world, dt) -> None:
        self.p._face(world.duck_pos)
        self.p.looking_at_duck = True

    def _by(self, world, dt, near: float) -> bool:
        p = self.p
        d = world.duck_pos - p.pos
        gap = float(np.hypot(*d))
        p.looking_at_duck = True
        if gap <= near + 0.10 or (self.state.get("by") and gap < near + 0.6):
            self.state["by"] = True
            p._face(world.duck_pos)
            return True
        self.state["by"] = False
        self.walk(world, world.duck_pos - d / max(gap, 0.01) * near, dt, speed=min(p.speed, 1.0))
        return False

    def _with_duck(self, world, dt) -> None:
        self._by(world, dt, 0.95 if not self.child else 0.75)

    def _sit_by_duck(self, world, dt) -> None:
        self.p.height = (0.66 if self.child else 0.85) if self._by(world, dt, 0.75) else self.tall

    def _follow_duck(self, world, dt) -> None:
        self._by(world, dt, 0.9)

    def _go(self, world, dt) -> None:
        self.p.looking_at_duck = False
        at = PLACES.get(self.where) or next((v for k, v in PLACES.items() if k in self.where or self.where in k), None) if self.where else None
        if self.walk(world, at if at is not None else self._spot(), dt) and self.where == "sofa":
            self.p.height = 0.8 if self.child else 1.15

    def _leave(self, world, dt) -> None:
        p = self.p
        p.looking_at_duck = False
        if self.walk(world, (-2.0, 1.75), dt):
            p.unseen = True
            if world.t > self.next_idle - 1.0:  # back again
                p.unseen = False
                self.record(world, "comes back into the room")
                self.do = "carry_on"

    def _creep(self, world, dt) -> None:
        """Grandmother's footsteps: nearer while it is not looking, still when it is, and always a little late."""
        p, s, t = self.p, self.state, world.t
        d = world.duck_pos - p.pos
        gap = float(np.hypot(*d))
        if "home" not in s:
            s["home"] = p.pos + (d / max(gap, 0.01)) * (gap - 2.8) if gap < 2.5 else p.pos.copy()
            g = self.ground(world)
            s["home"] = g.at[g.nearest_free(s["home"])].copy() if g.room(s["home"])[0] < 0 else s["home"]
            s["sent_back"] = gap < 2.3
        p.looking_at_duck = True
        eyed = self.eyed(world)
        if s.get("sent_back"):
            if self.walk(world, s["home"], dt, stop=0.12):
                s["sent_back"] = False
                p._face(world.duck_pos)
            p.looking_at_duck = False
            return
        if eyed and not s.get("eyed"):  # it is turning round: how soon do they stop, and do they stay still?
            s["stop_at"] = t + float(self.rng.uniform(0.15, 0.75 if self.child else 0.5))
            s["wobble"] = t + float(self.rng.uniform(1.0, 5.0)) if self.rng.random() < (0.45 if self.child else 0.15) else 1e9
            s["wobbled"] = 0.0
        s["eyed"] = eyed
        if gap < p.radius + world.duck_radius + 0.22:
            if not s.get("there"):
                s["there"] = True
                self.record(world, "has crept right up to the duck")
                self.why = self.why or (t + 2.5, "You have crept right up to the duck: you have got there.")
            p._face(world.duck_pos)
            return
        go = not eyed or t < s.get("stop_at", 0.0)
        if eyed and t > s.get("wobble", 1e9) and s["wobbled"] < 0.5:
            go, s["wobbled"] = True, s["wobbled"] + dt
        if go:
            self.walk(world, world.duck_pos - d / max(gap, 0.01) * (p.radius + world.duck_radius + 0.15), dt, speed=0.32 if self.child else 0.26)
        else:
            p._face(world.duck_pos)

    def _hide(self, world, dt) -> None:
        p, s, t = self.p, self.state, world.t
        if "spot" not in s:
            self.ground(world)
            far = [(at, w) for at, w in HIDING if float(np.hypot(*(np.asarray(at) - world.duck_pos))) > 1.6]
            at, s["name"] = far[int(self.rng.integers(len(far)))]
            s["spot"] = np.asarray(at, dtype=float)
        p.looking_at_duck = False
        if not s.get("in") and self.walk(world, s["spot"], dt, speed=1.2 if self.child else 1.0, stop=0.3 if self.ground(world).room(s["spot"])[0] < 0 else 0.1):
            s["in"] = t
            p.height, p.see = 0.6, HID_SEE
            p.looks = f"crouching {s['name']}"
            self.record(world, f"has hidden {s['name']}")
            self.next_idle = t + 75.0
        if s.get("in") and float(np.hypot(*(world.duck_pos - p.pos))) < HID_SEE and self.eyed(world):
            p.looking_at_duck = True

    def _count_and_look(self, world, dt) -> None:
        p, s, t = self.p, self.state, world.t
        if t - s["since"] < (16.0 if self.child else 20.0):  # eyes shut
            p.looking_at_duck = False
            p.moving = False
            self.next_idle = max(self.next_idle, t + 45.0)
            return
        d = float(np.hypot(*(world.duck_pos - p.pos)))
        if s.get("found") or (d < 3.2 and self.open_to_duck(world) and abs(_wrap(math.atan2(*(world.duck_pos - p.pos)[::-1]) - p.heading)) < 1.2) or d < 0.95:
            if not s.get("found"):
                s["found"] = t
                self.record(world, "has seen the duck")
            if self._by(world, dt, 0.8) and not s.get("told_it"):
                s["told_it"] = True
                self.why = (t + 0.3, "You have found the duck: you are standing in front of its hiding place.")
            return
        p.looking_at_duck = False
        if "todo" not in s:
            s["todo"] = [np.asarray(v) for k, v in PLACES.items() if k not in ("window",)] + [np.array([2.6, 1.6])]
            self.rng.shuffle(s["todo"])
        if not s["todo"]:
            s.pop("todo")
            return
        if self.walk(world, s["todo"][0], dt, speed=min(p.speed, 0.8), stop=0.25):
            s["wait"] = s.get("wait") or t + 1.2
            p.heading += 2.2 * dt  # looking round
            if t > s["wait"]:
                s["wait"] = None
                s["todo"].pop(0)

    def _search(self, world, dt) -> None:
        """By warmer and colder: on the way it was going when it is warm, another way when it is cold, small steps when it is hot."""
        p, s, t = self.p, self.state, world.t
        g = self.ground(world)
        p.looking_at_duck = False
        told = s.pop("told", None)
        if "way" not in s:
            s["way"] = float(self.rng.uniform(-math.pi, math.pi))
            told = told or "begin"
        if told:
            s["way"] += float(self.rng.normal(0, 0.35)) if told in ("warm", "begin") else float(self.rng.normal(0, 1.3)) if told == "hot" else math.pi + float(self.rng.normal(0, 0.9))
            s["step"] = 0.45 if told == "hot" else 0.9
            s["to"] = None
        if s.get("to") is None:
            for _ in range(12):
                to = p.pos + s.get("step", 0.9) * np.array([math.cos(s["way"]), math.sin(s["way"])])
                if g.x0 + 0.2 < to[0] < g.x1 - 0.2 and g.y0 + 0.2 < to[1] < g.y1 - 0.2 and g.room(to)[0] > 0:
                    break
                s["way"] += float(self.rng.normal(0, 1.2))
            else:
                to = p.pos.copy()
            s["to"], s["rest"], s["set_out"] = to, None, t
        if self.walk(world, s["to"], dt, speed=0.55) or t - s["set_out"] > 6.0:  # (or something is in the way)
            s["rest"] = s["rest"] or t + float(self.rng.uniform(1.6, 2.8))  # they stop, and wait for what it says
            p._face(world.duck_pos)
            p.looking_at_duck = True
            if t > s["rest"]:
                s["way"] += float(self.rng.normal(0, 0.9))
                s["to"] = None

    def _roll_ball(self, world, dt) -> None:
        p, s, ball = self.p, self.state, world.ball
        if ball is None or s.get("rolled"):
            self._watch(world, dt)
            return
        if not s.get("has"):
            if self.walk(world, ball.pos, dt, stop=0.42):
                s["has"] = True
            return
        d = world.duck_pos - p.pos
        gap = float(np.hypot(*d))
        if gap < 0.9 or not self.open_to_duck(world):
            self.walk(world, world.duck_pos - d / max(gap, 0.01) * 1.3 if gap > 1.4 else p.pos - 0.3 * d / max(gap, 0.01), dt)
            if world.t - s["since"] < 15.0:
                return
        ball.pos = p.pos + d / max(gap, 0.01) * 0.3
        target = world.duck_pos - d / max(gap, 0.01) * 0.25
        way = target - ball.pos
        far = max(float(np.hypot(*way)), 1e-6)
        v = min(math.sqrt(2 * 0.31 * far), 1.5)
        ball.vel = way / far * v
        if ball.real:
            ball.launch = ((*ball.pos, ball.radius + 0.005), (*ball.vel, 0.0))
        p._face(world.duck_pos)
        s["rolled"] = True
        world.events.append(dict(t=world.t, type="throw", by=p.id, to=target.tolist()))
        self.record(world, "rolls the ball to the duck")


LIVING_MODEL = "claude-haiku-5-5"
WITH_IT = ("with_duck", "sit_by_duck", "creep", "hide", "count_and_look", "search", "roll_ball", "follow_duck")
GAP = 12.0  # s: with nothing between them for as long as this, whoever speaks to it or comes to it has begun something


def starts(tr) -> list[dict]:
    """Every time that somebody begins something with the duck of their own accord: says something to it, or goes to do something with it, when
    for twelve seconds neither had anything to do with the other. The duck's own proposals, and the answers to them, do not count."""
    out = []
    T = np.array([s["t"] for s in tr.steps])
    minds = [e for e in tr.events if e["type"] == "mind"]
    for pid, p in tr.people.items():
        if pid == "tv":
            continue
        mine = sorted([(x["t"], x["t_end"], "says", x["text"]) for x in tr.transcript if x["id"] == pid and x["to_duck"]]
                      + [(e["t"], e["t"], "does", e["do"]) for e in minds if e["by"] == pid and e["do"] in WITH_IT])
        its = []
        for x in tr.transcript:
            if x["id"] != "quark" or x.get("wordless"):
                continue
            s = tr.steps[min(int(np.searchsorted(T, x["t"])), len(T) - 1)]
            q = s["people"][pid]
            others = [v for k, v in s["people"].items() if k not in (pid, "tv") and not v[4] and k not in s.get("hidden", ())]
            near = math.hypot(q[0] - s["pos"][0], q[1] - s["pos"][1])
            if re.search(rf"\b{p['name']}\b", x["text"], re.I) or not any(math.hypot(v[0] - s["pos"][0], v[1] - s["pos"][1]) < near for v in others):
                its.append((x["t"], x["t_end"]))  # (said to them, as far as can be told)
        busy = -99.0  # until when they had to do with one another
        for t, t1, how, what in mine:
            last = max([b for a, b in its if a < t] + [busy], default=-99.0)
            if t - last > GAP:
                out.append(dict(t=round(t, 1), who=p["name"], how=how, what=what))
            busy = max(busy, t1)
    return sorted(out, key=lambda x: x["t"])


def together(tr) -> float:
    """The share of the time in which somebody was doing something with it (not only talking)."""
    on = {}
    total = 0.0
    ev = sorted([e for e in tr.events if e["type"] == "mind"], key=lambda e: e["t"])
    end = tr.steps[-1]["t"]
    marks = sorted({0.0, end, *[e["t"] for e in ev]})
    i = 0
    for a, b in zip(marks, marks[1:]):
        while i < len(ev) and ev[i]["t"] <= a:
            on[ev[i]["by"]] = ev[i]["do"] in WITH_IT
            i += 1
        total += (b - a) if any(on.values()) else 0.0
    return total / end if end else 0.0
