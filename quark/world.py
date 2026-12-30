"""The park (or, with ``world.house`` set, the house) Quark lives in: people with things to do and say, a ball,
things to walk around.

A flat 2-D world in metres, advanced in step with the body (20 ms). People follow small scripts
(walk somewhere, come over, say a line and wait for an answer, throw the ball, leave). Everything
here is ground truth; what Quark gets to know of it goes through ``senses.py``.
"""

from __future__ import annotations

import dataclasses
import math
import re

import numpy as np

KINDS = {  # eye height (m), walking speed (m/s), body radius (m)
    "child": dict(height=1.15, speed=1.0, radius=0.18),
    "adult": dict(height=1.65, speed=1.3, radius=0.22),
    "elder": dict(height=1.55, speed=0.7, radius=0.22),
    "jogger": dict(height=1.7, speed=2.6, radius=0.22),
    "dog": dict(height=0.42, speed=1.4, radius=0.18),  # not a person, but it moves and is looked at like one
}
WORDS_PER_SECOND = 2.6


def speech_seconds(text: str) -> float:
    return max(0.6, len(text.split()) / WORDS_PER_SECOND + 0.25)


@dataclasses.dataclass
class Utterance:
    speaker: str  # person id, or "quark"
    text: str
    t0: float
    t1: float
    pos: np.ndarray  # where it was said (x, y)
    to_duck: bool = True  # meant for the duck (not people talking to each other)
    wordless: bool = False  # Quark answering with a sound and a pose instead of words (the text then describes it, in asterisks)


@dataclasses.dataclass
class Obstacle:
    kind: str  # tree, bench, pond, lamp; in the house: sofa, bookshelf, wall, dock, stairs_down, ... (quark/house.py)
    pos: np.ndarray
    radius: float
    size: tuple = ()
    box: tuple = ()  # (half x, half y): a rectangle with its sides along the axes, instead of a circle (radius is then its smaller half)
    name: str = ""  # what the brain is told it is ("the sofa"); in a house, things without a name are not places to talk about
    solid: bool = True  # False: a place and not a thing in the way (the dock's spot, the front door, the top of the stairs)
    stop: float | None = None  # how close to its edge to go when sent there (None: the decider's place_distance)

    def __post_init__(self):
        self.pos = np.array(self.pos, dtype=float)

    def gap(self, point) -> float:
        """Distance from a point to this thing's edge (negative inside it)."""
        d = np.asarray(point[:2], dtype=float) - self.pos
        if self.box:
            q = np.abs(d) - np.asarray(self.box)
            return float(np.hypot(*np.maximum(q, 0.0)) + min(max(q[0], q[1]), 0.0))
        return float(np.hypot(*d)) - self.radius

    def nearest(self, point) -> np.ndarray:
        """The point of this thing nearest to ``point`` (for a circle: on its rim)."""
        p = np.asarray(point[:2], dtype=float)
        if self.box:
            return self.pos + np.clip(p - self.pos, -np.asarray(self.box), np.asarray(self.box))
        d = p - self.pos
        return self.pos + d / (float(np.hypot(*d)) + 1e-9) * self.radius


@dataclasses.dataclass
class Thing:
    """Something small lying about that can be seen from close by and talked about (a shoe, a book). It is not in
    anybody's way and has no physics; ``what`` is how the eyes would describe it."""

    id: str
    what: str  # "a small red shoe"
    pos: np.ndarray
    see: float = 2.0  # m: how close the camera has to be to make it out
    color: tuple = (0.8, 0.2, 0.2)

    def __post_init__(self):
        self.pos = np.array(self.pos, dtype=float)


@dataclasses.dataclass
class Ball:
    pos: np.ndarray
    vel: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(2))
    radius: float = 0.09
    height: float = 0.09  # of its centre; rises when thrown
    real: bool = False  # part of the body's physics (quark/house.py Floor.ball): feet strike it, walls stop it; the world only watches
    launch: tuple | None = None  # someone has just let go of a real ball: (x, y, z), velocity (x, y, z)

    def __post_init__(self):
        self.pos = np.array(self.pos, dtype=float)
        self.vel = np.array(self.vel, dtype=float)


class Person:
    """Someone in the park, running a script: a list of steps, each a tuple.

    ("walk", (x, y))            walk to a point
    ("approach", dist)          walk up to the duck and stop ``dist`` metres away, facing it
    ("face",)                   turn to the duck
    ("say", text[, wait])       say a line to the duck; then wait up to ``wait`` s for it to answer
    ("tell", text)              say a line that is not meant for the duck
    ("wait", seconds)           stand
    ("wait_near", dist, secs)   wait until the duck is within ``dist`` m (or ``secs`` pass)
    ("throw", (x, y))           throw the ball to a point (needs to hold it; picks it up if within reach)
    ("lead", (x, y))            walk to a point slowly, expecting the duck to follow
    ("leave", (x, y))           walk off and vanish
    ("chat", goal, turns)       talk with the duck for up to ``turns`` lines, each written on the spot by the
                                world's ``actor`` (a language model playing this person) from what has been said
    ("wait_told", dist, secs[, regex[, True]])  (True: from the end of their own last line on, not from now) carry on with what they are doing until the duck says something (like ``regex``) within
                                ``dist`` m of them (close enough to be heard over what they are doing), or ``secs`` pass
    ("pester", secs, dist)      a small child's game: keep toddling round to stand ``dist`` m in front of the duck,
                                wherever it turns
    ("shove", speed)            come up to the duck and give it a push of ``speed`` m/s (recorded as an event; the body
                                takes it)
    ("looks", text)             what a camera notices about them changes (they have sat down on the stairs, coat still on)
    ("touch", note, record[, seconds])  they do something to the duck with their hands: ``note`` is what the duck's body
                                tells it, ``record`` what somebody in the room would have seen; for ``seconds`` its legs
                                are not its own (it is being held)
    ("live", own, purpose)      they decide for themselves what they say and do, asked now and then by a model (quark/people.py)
    ("appear",)                 an ``unseen`` person comes into sight (through a door, up the stairs)

    ``unseen`` people are out of sight for the whole scene (downstairs, behind a door): heard, never seen. ``height``,
    ``speed`` and ``radius`` may be given to depart from the kind's (a toddler is a small, slow child).
    """

    def __init__(self, id: str, name: str, kind: str, pos, heading: float = 0.0, script=(), color=(0.8, 0.3, 0.3), voice: str = "Samantha",
                 persona: str = "", looks: str = "", unseen: bool = False, age: str = "", height: float | None = None,
                 speed: float | None = None, radius: float | None = None):
        self.id, self.name, self.kind = id, name, kind
        self.persona = persona  # who they are, for the actor
        self.looks = looks  # what a camera would notice about them from close by ("a paper bag in her hand")
        self.see = None  # m: from how near they can be made out while they are hiding (None: as anybody)
        self.unseen = unseen  # out of sight for the whole scene: can be heard, cannot be seen
        self.age = age  # for the actor, when the kind does not say it ("a toddler of two")
        self.__dict__.update(KINDS[kind])
        for k, v in (("height", height), ("speed", speed), ("radius", radius)):
            if v is not None:
                setattr(self, k, v)
        self.pos = np.array(pos, dtype=float)
        self.heading = heading
        self.script = list(script)
        self.color, self.voice = color, voice
        self.i = 0
        self.timer = 0.0
        self.gone = False
        self.phase = 0.0  # walk cycle, for the renderer
        self.moving = False
        self.looking_at_duck = False
        self.speaking_until = -1.0
        self.said: list[dict] = []  # lines said to the duck: text, t, answered at (or None)
        self._started = False

    # ---- helpers
    def _walk(self, target, dt, speed=None, stop=0.05) -> bool:
        d = np.asarray(target, dtype=float) - self.pos
        dist = float(np.hypot(*d))
        if dist <= stop:
            self.moving = False
            return True
        v = min(speed or self.speed, dist / dt)
        self.heading = math.atan2(d[1], d[0])
        self.pos += d / dist * v * dt
        self.phase += v * dt * 3.2
        self.moving = True
        return False

    def _face(self, point) -> None:
        d = np.asarray(point) - self.pos
        self.heading = math.atan2(d[1], d[0])

    def step(self, world: "World", dt: float) -> None:
        if self.gone:
            return
        self.moving = False
        if self.i >= len(self.script):
            self.looking_at_duck = False
            return
        step = self.script[self.i]
        op = step[0]
        duck = world.duck_pos
        done = False
        if op == "walk":
            self.looking_at_duck = False
            done = self._walk(step[1], dt)
        elif op == "lead":
            self.looking_at_duck = False
            done = self._walk(step[1], dt, speed=min(self.speed, 0.35))
        elif op == "approach":
            d = duck - self.pos
            dist = float(np.hypot(*d))
            self.looking_at_duck = True
            if dist <= step[1] + 0.05:
                self._face(duck)
                done = True
            else:
                self._walk(duck - d / dist * step[1], dt)
        elif op == "face":
            self._face(duck)
            self.looking_at_duck = True
            done = True
        elif op in ("say", "tell"):
            if not self._started:
                self._started = True
                to_duck = op == "say"
                if to_duck:
                    self._face(duck)
                    self.looking_at_duck = True
                dur = speech_seconds(step[1])
                self.speaking_until = world.t + dur
                world.utterances.append(Utterance(self.id, step[1], world.t, world.t + dur, self.pos.copy(), to_duck))
                self.said.append(dict(text=step[1], t=world.t, t_end=world.t + dur, answered=None, to_duck=to_duck))
                self.timer = dur + (step[2] if len(step) > 2 else 0.0)
            self.timer -= dt
            if op == "say":
                self._face(duck)
            line = self.said[-1]
            if world.t >= self.speaking_until and line["to_duck"] and line["answered"] is None:
                # an answer is the duck starting to speak after this line ended
                for u in world.utterances:
                    if u.speaker == "quark" and u.t0 >= line["t_end"] - 0.2:
                        line["answered"] = u.t0
                        self.timer = min(self.timer, (u.t1 - world.t) + 0.4)  # hear it out, then go on
                        break
            done = self.timer <= 0
        elif op == "chat":
            # states: None -> speak a line -> listen for the duck's answer (or give up waiting) -> speak ...
            self._face(duck)
            self.looking_at_duck = True
            st = self.__dict__.setdefault("_chat", dict(turn=0, phase="speak", done=False, t_wait=0.0))
            if st["phase"] == "speak":
                if st["turn"] >= step[2] or st["done"]:
                    self.__dict__.pop("_chat")
                    done = True
                elif not ([u for u in world.speaking() if u.speaker != "tv"] if world.take_turns else world.speaking("quark")) and world.t >= self.speaking_until + 0.3:
                    answered = self.said[-1]["answered"] is not None if self.said else True
                    text, finished = world.actor(self, step[1], world, answered) if world.actor else ("Hello, duck.", True)
                    st["turn"] += 1
                    st["done"] = finished
                    dur = speech_seconds(text)
                    self.speaking_until = world.t + dur
                    world.utterances.append(Utterance(self.id, text, world.t, world.t + dur, self.pos.copy(), True))
                    self.said.append(dict(text=text, t=world.t, t_end=world.t + dur, answered=None, to_duck=True))
                    st["phase"], st["t_wait"] = "listen", world.t + dur + 7.0
            else:
                line = self.said[-1]
                if world.t >= self.speaking_until:
                    if line["answered"] is None:
                        for u in world.utterances:
                            if u.speaker == "quark" and u.t0 >= line["t_end"] - 0.2:
                                line["answered"] = u.t0
                                st["t_wait"] = u.t1 + 0.5
                                break
                    if world.t >= st["t_wait"]:
                        st["phase"] = "speak"
        elif op == "wait":
            if not self._started:
                self._started, self.timer = True, step[1]
            self.timer -= dt
            done = self.timer <= 0
        elif op == "wait_near":
            if not self._started:
                self._started, self.timer = True, step[2]
            self.timer -= dt
            self._face(duck)
            self.looking_at_duck = True
            done = self.timer <= 0 or float(np.hypot(*(duck - self.pos))) <= step[1]
        elif op == "looks":
            self.looks = step[1]
            done = True
        elif op == "touch":
            d = duck - self.pos
            dist = float(np.hypot(*d))
            self.looking_at_duck = True
            if dist > self.radius + world.duck_radius + 0.25:  # within arm's reach first
                self._walk(duck - d / dist * (self.radius + world.duck_radius + 0.2), dt)
            else:
                self._face(duck)
                world.events.append(dict(t=world.t, type="touch", by=self.id, note=step[1], record=step[2], hold=float(step[3]) if len(step) > 3 else 0.0))
                done = True
        elif op == "appear":  # comes into sight (through a door, up the stairs)
            self.unseen = False
            done = True
        elif op == "wait_told":
            if not self._started:
                self._started, self.timer = True, step[2]
                self.__dict__["_told_from"] = self.said[-1]["t_end"] if len(step) > 4 and step[4] and self.said else world.t
            self.timer -= dt
            self.looking_at_duck = False
            told = any(u.speaker == "quark" and u.t0 >= self.__dict__["_told_from"] and u.t1 <= world.t
                       and (len(step) < 4 or re.search(step[3], u.text, re.I)) and float(np.hypot(*(u.pos - self.pos))) <= step[1] for u in world.utterances[-6:])
            done = self.timer <= 0 or told
        elif op == "pester":
            if not self._started:
                self._started, self.timer = True, step[1]
            self.timer -= dt
            self.looking_at_duck = True
            ahead = duck + step[2] * np.array([math.cos(world.duck_yaw), math.sin(world.duck_yaw)])
            if float(np.hypot(*(ahead - self.pos))) > 0.25:
                self._walk(ahead, dt, speed=min(self.speed, 0.45), stop=0.1)
                # never through the duck itself: a toddler goes round
                d = self.pos - duck
                dist = float(np.hypot(*d))
                if dist < self.radius + world.duck_radius + 0.05:
                    self.pos = duck + d / (dist + 1e-9) * (self.radius + world.duck_radius + 0.05)
            else:
                self._face(duck)
            done = self.timer <= 0
        elif op == "shove":
            d = duck - self.pos
            dist = float(np.hypot(*d))
            self.looking_at_duck = True
            if dist > self.radius + world.duck_radius + 0.12:
                self._walk(duck - d / dist * (self.radius + world.duck_radius + 0.08), dt, speed=min(self.speed, 0.5))
            else:
                self._face(duck)
                world.events.append(dict(t=world.t, type="shove", by=self.id, vel=(d / (dist + 1e-9) * step[1]).tolist()))
                done = True
        elif op == "throw":
            ball = world.ball
            if ball is not None:
                if float(np.hypot(*(ball.pos - self.pos))) > 0.5 and not self._started:
                    self._walk(ball.pos, dt, stop=0.4)
                else:
                    if not self._started:
                        self._started = True
                        target = np.asarray(step[1], dtype=float)
                        d = target - self.pos
                        ball.pos = self.pos + d / (np.hypot(*d) + 1e-9) * 0.3
                        ball.vel = d / max(np.hypot(*d), 1e-9) * min(3.0, 1.2 + np.hypot(*d) * 0.6)
                        if ball.real:  # rolled along the floor, so that it comes to rest about there (its rolling slows it by 0.31 m/s each second)
                            v = min(math.sqrt(2 * 0.31 * float(np.hypot(*(target - ball.pos)))), 1.5)
                            ball.vel = d / max(np.hypot(*d), 1e-9) * v
                            ball.launch = ((*ball.pos, ball.radius + 0.005), (*ball.vel, 0.0))
                        self._face(target)
                        world.events.append(dict(t=world.t, type="throw", by=self.id, to=target.tolist()))
                        self.timer = 0.6
                    self.timer -= dt
                    done = self.timer <= 0
            else:
                done = True
        elif op == "follow_duck":  # ("follow_duck", seconds, distance): walk along behind the duck, wherever it goes
            if not self._started:
                self._started, self.timer = True, step[1]
            self.timer -= dt
            d = duck - self.pos
            dist = float(np.hypot(*d))
            self.looking_at_duck = True
            if dist > step[2] + 0.3:
                self._walk(duck - d / dist * step[2], dt, speed=min(self.speed, 0.5))
            else:
                self._face(duck)
            done = self.timer <= 0
        elif op == "live":  # ("live", own, purpose[, seconds]): they decide for themselves what they say and do (quark/people.py)
            from .people import Living

            if not self._started:
                self._started, self.timer = True, step[3] if len(step) > 3 else 1e9
                self.living = Living(self, world, step[1], step[2])
            self.timer -= dt
            self.living.step(world, dt)
            done = self.timer <= 0
        elif op == "leave":
            self.looking_at_duck = False
            if self._walk(step[1], dt):
                self.gone, done = True, True
        else:
            raise ValueError(f"unknown script step {step!r}")
        if world.house is not None and self.moving and op in ("walk", "lead", "leave"):
            # indoors people step round the duck instead of walking through it (in the park they are left as they were)
            d = self.pos - duck
            dist = float(np.hypot(*d))
            keep = self.radius + world.duck_radius + 0.12
            if dist < keep:
                self.pos = duck + d / (dist + 1e-9) * keep
        if done:
            self.i += 1
            self._started = False


class World:
    def __init__(self, size: float = 14.0, seed: int = 0):
        self.size = size
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.people: list[Person] = []
        self.obstacles: list[Obstacle] = []
        self.ball: Ball | None = None
        self.utterances: list[Utterance] = []
        self.events: list[dict] = []
        self.duck_pos = np.zeros(2)
        self.duck_yaw = 0.0
        self.duck_radius = 0.14
        self.bumps = 0
        self._bumping: set[str] = set()
        self.into: list[dict] = []  # every time it walked into somebody who stood still: when, whom, how deep (m), for how long (s). A sign of its own beside ``bumps``, which counts whoever moved, chairs too
        self._on: dict[str, dict] = {}  # of these, those that are not over
        self._lately: list = []  # (when, where the duck was, where everybody was), ten a second, of the last second
        self.take_turns = False  # True: in a "chat" people wait for one another to finish as well as for the duck
        self.actor = None  # callable(person, goal, world, answered) -> (line, finished): a language model playing the people
        # the house (quark/house.py), when the scene is indoors: its rooms, stairs and toys. None: the park.
        self.house = None
        self.light = 1.0  # 1: daylight; less: the eyes see proportionally less far (a dim evening is about 0.35)
        self.things: list[Thing] = []  # small things lying about that can be seen and talked about
        self.timed: list[tuple] = []  # (time, event): things that will happen whatever anybody does (a doorbell)

    def add(self, thing):
        if isinstance(thing, Person):
            self.people.append(thing)
        elif isinstance(thing, Obstacle):
            self.obstacles.append(thing)
        elif isinstance(thing, Ball):
            self.ball = thing
        elif isinstance(thing, Thing):
            self.things.append(thing)
        return thing

    def at(self, t: float, **event) -> None:
        """Something that happens at time ``t`` by itself: ``world.at(4.0, type="sound", what="doorbell", pos=(x, y),
        note="The doorbell rings.")``. A "sound" is heard by the duck (senses.py) wherever it is in the house."""
        self.timed.append((float(t), dict(event)))
        self.timed.sort(key=lambda x: x[0])

    def person(self, id: str) -> Person:
        return next(p for p in self.people if p.id == id)

    def quark_says(self, text: str, seconds: float, wordless: bool = False) -> Utterance:
        u = Utterance("quark", text, self.t, self.t + seconds, self.duck_pos.copy(), wordless=wordless)
        self.utterances.append(u)
        return u

    def speaking(self, who: str | None = None) -> list[Utterance]:
        return [u for u in self.utterances if u.t0 <= self.t < u.t1 and (who is None or u.speaker == who)]

    def step(self, dt: float, duck_pos, duck_yaw: float, duck_vel) -> None:
        self.t += dt
        self.duck_pos = np.asarray(duck_pos[:2], dtype=float).copy()
        self.duck_yaw = duck_yaw
        while self.timed and self.timed[0][0] <= self.t:
            self.events.append(dict(t=self.t, **self.timed.pop(0)[1]))
        for p in self.people:
            p.step(self, dt)
        ball = self.ball
        if ball is not None and not ball.real:
            speed = float(np.hypot(*ball.vel))
            if speed > 1e-3:
                ball.pos += ball.vel * dt
                ball.vel *= max(0.0, 1.0 - 1.1 * dt)  # rolling friction
                ball.height = ball.radius + 0.25 * min(speed, 2.0) * abs(math.sin(self.t * 9.0)) * (speed > 0.8)
            else:
                ball.vel[:] = 0.0
                ball.height = ball.radius
            d = ball.pos - self.duck_pos
            dist = float(np.hypot(*d))
            if dist < self.duck_radius + ball.radius:  # the duck nudges it
                push = d / (dist + 1e-9)
                ball.vel = push * max(0.5, float(np.hypot(*duck_vel)) * 2.5)
                self.events.append(dict(t=self.t, type="nudge"))
            for o in self.obstacles:
                if o.kind != "pond" and o.solid and not o.box:
                    od = ball.pos - o.pos
                    if float(np.hypot(*od)) < o.radius + ball.radius:
                        ball.vel = -0.4 * ball.vel
                        ball.pos = o.pos + od / (np.hypot(*od) + 1e-9) * (o.radius + ball.radius + 0.01)
        # the duck walking into things: counted once per contact
        touching = set()
        for p in self.people:
            if not p.gone and float(np.hypot(*(p.pos - self.duck_pos))) < p.radius + self.duck_radius:
                touching.add(p.id)
        for k, o in enumerate(self.obstacles):
            if not o.solid:
                continue
            if o.box:
                if o.gap(self.duck_pos) < self.duck_radius:
                    touching.add(f"{o.kind}{k}")
            elif float(np.hypot(*(o.pos - self.duck_pos))) < o.radius + self.duck_radius * (0.5 if o.kind == "pond" else 1.0):
                touching.add(f"{o.kind}{k}")
        for name in touching - self._bumping:
            self.bumps += 1
            self.events.append(dict(t=self.t, type="bump", what=name))
        self._bumping = touching
        self._walked_into()

    def _walked_into(self) -> None:
        """Somebody who stands still is touched because the duck has walked up to them. Once for each time: swaying on the line does not count again."""
        if not self._lately or self.t - self._lately[-1][0] > 0.095:
            self._lately = [*[q for q in self._lately if self.t - q[0] < 1.05], (self.t, self.duck_pos.copy(), {p.id: np.array(p.pos, dtype=float) for p in self.people})]
        t0, duck, people = self._lately[0]
        for p in self.people:
            if p.unseen:  # (behind a door, or downstairs)
                continue
            deep = p.radius + self.duck_radius - float(np.hypot(*(p.pos - self.duck_pos)))
            on = self._on.get(p.id)
            if on is not None:
                if p.gone or deep < -0.05:
                    del self._on[p.id]
                elif deep > 0.0:
                    on["deep"], on["secs"] = max(on["deep"], round(deep, 3)), round(self.t - on["t"], 2)
            elif deep > 0.0 and not p.gone:
                stood = p.id in people and float(np.hypot(*(p.pos - people[p.id]))) < 0.08
                self._on[p.id] = e = dict(t=round(self.t, 2), who=p.id, deep=round(deep, 3), secs=0.0)
                if stood and float(np.hypot(*(self.duck_pos - duck))) > 0.05:
                    self.into.append(e)
