"""What generation 21's whole body does when its mind asks for it, and by itself when somebody pushes it: the show's parts (pose.py, act.py, push.py) as one thing on one body, for every day.

    whole = Whole(duck)                 # robot/body.py's Duck, or quark/body.py's Body. From now on it stands where standing at ease stood (``rest``), and does that too
    whole.play("wag", t)                # or "bow", or "dance": to its own tune, which has to begin to sound at ``whole.tune`` (on the clock of t; None: no tune)
    every 20 ms, before the body's step:
        command = whole.step(command, t, walking=True)     # seven numbers, as ever. ``walking``: the walking legs have the body (not on the floor, not in somebody's hands, not kicking)
        whole.now                       # push.py's Now: phase, sound (its name, once), felt (Felt, once)
        whole.busy                      # something is being played or caught
    whole.stop()                        # enough: back into the crouch, about a second. A walk that is asked for ends it at once as well

ONE ORDER ON THE BODY (tests/test_show.py): the player of poses in the place of standing at ease, the push over it, and nothing else ever plays with the legs. The command goes the same way: what was asked,
then the player's head, then the look at whoever pushed.

``near``: how far off the nearest small child is, m, or None. A wag closes the gap between its thighs and its trunk from 13 mm in the crouch to 6: a finger is caught in that, and even a fifth of a wag leaves only 11.
So within ``KID`` of a small child its rump keeps still: it bobs and rocks its head instead (``Beside``). One that comes up while it wags stops the rump within ``CALMS`` seconds.

In the simulator (quark/body.py) it cannot feel a push itself: that body's senses have an invented noise that hides it. There it is told (``pushed``), as often and as late as it felt it on the emulated wires
(``FEELS``: push_trials.py)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import tune as TUNE
from .act import ENOUGH, HEAD, UP, Groove, Score, listens  # noqa: F401 (listens: for whoever lets it listen first)
from .pose import BACK, Piece, Poses
from .push import Felt, Push

BPM = 107.0
BARS = (1, 2, 9, 13)  # of the tune: 16 beats, 9 s, with an end to it
BEATS = 16
QUICKLY = 0.35  # s: told to stop it is back in the crouch so soon (by itself it takes 0.6), and a quarter of a second later its walking legs have it
KID, CALMS = 0.5, 0.4  # m: a small child nearer than this (from the middle of its body); s
HEADS_WAG = dict(about="as glad, with the head alone", hz=1.4, wave_from=0.6, times={"up": 2}, phase={"tilt": 90}, keys=[
    {"t": 0.0}, {"t": 0.6, "up": -8, "lean": 6, "neck": -5}, {"t": 0.9, "wave": {"tilt": 14, "up": 5}}, {"t": 2.7}, {"t": 3.1, "wave": {}}, {"t": 3.6, "up": 0, "lean": 0, "neck": 0}])
HARD = (0.35, 0.45, 0.55)  # m/s. How many of a hand's pushes it felt and looked the right way (push_trials.py on robots its tables had never met): standing 51 of 57, 59 of 60, 68 of 69; in the middle of a
# piece 35 of 43, 47 of 49, 36 of 37, and dancing 57 of 96 from the side with 0.3 to 0.45; walking 9 of 14, 17 of 19, 25 of 31. s from the push until it knew. How often a minute it takes something else for a push while it walks
# (standing: 0 in 40 minutes)
FEELS = dict(stand=(0.89, 0.98, 0.99), piece=(0.68, 0.96, 0.97), walk=(0.64, 0.89, 0.81), late=0.15, false=0.12)
HISS = 1.8  # quark/body.py's idea of its own speed has a noise of 3.3 cm/s, more than the robot's program has over the wires: taken for shoves, it broke off 13 of 16 pieces with nobody there
SIDES = ("in front", "your left", "behind", "your right")


def side(frm: float) -> str:
    """Where it came from (rad, 0 ahead, left positive), in the mind's four words."""
    a = (frm + math.pi) % (2 * math.pi) - math.pi
    return SIDES[0] if abs(a) < 0.7 else SIDES[2] if abs(a) > 2.4 else SIDES[1] if a > 0 else SIDES[3]


def seconds(table: dict) -> dict:
    """How long each gesture takes, with getting to it and back, s."""
    end, long = 0.6 + BACK, lambda name: float(table[name]["keys"][-1]["t"])
    return dict(wag=long("wag") + end + 0.3, bow=long("bow") + end + 0.3, dance=BEATS * 60.0 / BPM + end + 0.6)


class Beside:
    """A piece, and what is done of it beside a small child, as far as ``whole.room`` says (1: nobody small there; 0: right beside it)."""

    def __init__(self, whole, piece, small):
        self.whole, self.piece, self.small = whole, piece, small
        self.name, self.seconds, self.loose, self.begin, self.end = piece.name, piece.seconds, piece.loose, getattr(piece, "begin", 0.6), getattr(piece, "end", 0.6)

    def at(self, t: float) -> np.ndarray:
        r = self.whole.room
        return self.piece.at(t) if r >= 1.0 else self.small.at(t) if r <= 0.0 else r * self.piece.at(t) + (1.0 - r) * self.small.at(t)


class Asked:
    """Between a mind (quark/mind/decider.py) and a whole body, once a step of quark/sim.py: ``scene``. The body is here (``Whole``), or at the other end of a wire (robot/mind/whole.py ``Far``)."""

    near = who = None
    began, there, wrong = -1e9, False, 0.0  # when the last piece was asked for; was somebody near when it was last pushed; how often a minute it takes something else for a push while it walks (a simulated body only)

    @property
    def small(self) -> bool:
        """Is a small child right beside it?"""
        return self.near is not None and self.near < KID

    def seen_as(self, name: str) -> str:
        """The gesture as somebody in the room sees it: a name in quark/mind/decider.py's WHOLE_WORDS."""
        return name + "_small" if self.small and name in ("wag", "dance") else name

    def scene(self, d, command, t: float, yaw: float, walking: bool, hush: bool, rng) -> tuple[np.ndarray, str, str]:
        """One step with the mind in front of it (quark/mind/decider.py ``whole_act``, ``pushed``). -> (the command, a sound, what somebody in the room sees: a name of an act)."""
        c, did = np.array(command, dtype=np.float64), ""
        people = [k for k in d.tracks.values() if k.kind == "person" and t - k.seen_t < 2.5]
        self.near = min((float(np.hypot(*(k.pos - d.pos))) for k in d.tracks.values() if k.kind == "person" and k.size == "small" and t - k.seen_t < 10.0), default=None)
        who = d.tracks.get(d.focus or "") or min(people, key=lambda k: float(np.hypot(*(k.pos - d.pos))), default=None)
        if who is not None and who.kind == "person":
            v = who.pos - d.pos
            self.look((math.atan2(v[1], v[0]) - yaw + math.pi) % (2 * math.pi) - math.pi, math.atan2(who.z - 0.34, max(float(np.hypot(*v)), 0.3)))
        stopped = d.halt_t > self.began
        if d.whole_act is not None:
            name, at = d.whole_act
            d.whole_act = None
            if walking and not hush and at > d.halt_t:
                self.began, stopped = t, False
                self.play(name, t)
        if self.plays and (hush or stopped):
            self.stop()
        elif self.plays:  # its legs stay where they are, until it is sent somewhere
            if not (d.goal.t > self.began + 0.05 and d.goal.kind not in ("stay", "free")):
                c[:3] = 0.0
        if walking and self.wrong and np.any(np.abs(c[:3]) > 1e-3) and not self.now.busy and rng.random() < self.wrong * 0.02 / 60.0:
            self.knows(t, Felt(float(rng.uniform(-math.pi, math.pi)), 0.3, 0.6))
        was = self.now.phase
        c = self.step(c, t, walking)
        now = self.now
        by = lambda far: any(k.kind == "person" and t - k.seen_t < 10.0 and float(np.hypot(*(k.pos - d.pos))) < far for k in d.tracks.values())
        if now.felt is not None:
            self.who, self.there, did = (t, side(now.felt.frm)), by(1.2), "" if now.bored else "look_who"
        if was in ("catch", "look") and now.phase in ("back", "") and self.who is not None:  # it has looked. The mind is told only if somebody was, or is, near enough to have done it
            if self.there or by(2.0):
                d.pushed = self.who
            self.who = None
        return c, "" if hush else now.sound, did


class Whole(Asked):
    def __init__(self, to, you=(0.0, 25.0)):
        """``you``: where the person's eyes are, degrees to its left and up, if nobody says otherwise (``look``)."""
        self.to, wired = to, hasattr(to, "walker")
        on = to.walker if wired else to
        self.before, self.you = on.rest, you
        if wired:
            self.poses = Poses(on.home, on.scale, on.dt, to.shape, guessed=getattr(on.rest, "guessed", False))
            shape = to.shape
        else:
            self.poses = Poses.on(to, head_waits=int(to.env.lag[0]), guessed=getattr(on.rest, "guessed", False))
            shape = self.poses.shape
        self.push = Push(shape, self.poses.dt)
        self.push.feels.over[2] = ENOUGH
        self.poses.speed = min(self.poses.speed, HEAD)
        on.rest = self.push.over(self.poses)
        if not wired:  # its senses hide a push: it is told; and whoever asks which foot is down asks the one that stands there now
            self.push.feels.step = lambda *_: None
            self.wrong = FEELS["false"]
            self.poses.wide = HISS
            if getattr(to.env, "touch", None) is not None:
                to.env.touch.rest = on.rest
        self.wired, self.t, self.name, self.near, self.room = wired, 0.0, "", None, 1.0
        self.beats, self.tune, self.late, self.due = None, None, dict(UP), None
        self.part = ""  # of a dance: "", "groove"
        self.log: list[tuple] = []  # (t, name, how it ended)

    # what a mind counts with, s
    @property
    def seconds(self) -> dict:
        return seconds(self.poses.table)

    @property
    def busy(self) -> bool:
        return bool(self.poses.phase) or self.push.now.busy or bool(self.part)

    @property
    def now(self):
        return self.push.now

    @property
    def plays(self) -> bool:
        """A piece has the legs, is about to have them, or will have them again when it has caught itself."""
        return bool(self.poses.phase or self.part)

    def knows(self, t: float, felt: Felt) -> None:
        """At t it will know of this push."""
        self.due = (t, felt)

    # ---- asked for

    def play(self, name: str, t: float, bpm: float = BPM, first: float | None = None, own_tune: bool = True, size: float = 1.0) -> None:
        """``first``: for a dance, when the first beat sounds (its own tune's: TUNE.HEAD after the sound was begun, and what the loudspeaker adds); None: it begins in half a second, or when it stands."""
        self.t, self.name, self.part, self.tune = t, name, "", None
        if name == "dance":
            still = not np.any(np.abs(self.asked[:3]) > 1e-3) if hasattr(self, "asked") else True
            first = t + (0.55 if still else 1.5) if first is None else first
            self.beats, self.part, self.tune = Score(bpm, first), "groove", first - TUNE.HEAD if own_tune else None
            self.poses.play(self._groove(-1.0, 2.0), you=self.you)
        elif name == "wag":
            both = (Piece(name, d, size, mirror=self.you[0] < 0) for d in (self.poses.table[name], HEADS_WAG))
            self.poses.play(Beside(self, *both), you=self.you)
        else:
            self.poses.play(name, you=self.you, size=size)
        if not self.poses.phase or self.poses.phase == "wait":
            self.room = 0.0 if self.small else 1.0

    def stop(self) -> None:
        self.part, self.tune = "", None
        if self.poses.phase:
            self.poses.end = min(self.poses.end, QUICKLY)
            self.poses.stop()

    def sings(self, voice, t: float):
        """For a film: its own tune as a file, in the step in which it has to begin; else None. (On the robot the tune is begun first, and the beat follows from that: robot/mind/whole.py.)"""
        if self.tune is None or t < self.tune:
            return None
        self.tune, f = None, Path(voice.cache) / f"whole_{BPM:.0f}.wav"
        if not f.exists():
            TUNE.write(f, BPM, BARS)
        return str(f)

    def look(self, left: float, up: float) -> None:
        """Where the eyes of whoever it is with are, rad to its left and up."""
        self.you = (math.degrees(left), math.degrees(up))

    def _groove(self, since: float, wag_from: float) -> Beside:
        g, still = Groove(self, since, wag_from), Groove(self, since, wag_from)
        still.WAG = still.SIDE = 0.0
        return Beside(self, g, still)

    # ---- once a step

    def step(self, command, t: float, walking: bool = True) -> np.ndarray:
        self.t = t
        c = np.array(command, dtype=np.float64)
        self.asked = c.copy()
        self.room = min(max(self.room + (-1.0 if self.small else 1.0) * self.poses.dt / CALMS, 0.0), 1.0)
        if self.name and not self.poses.phase and not self.part:
            self.log.append((round(t, 2), self.name, self.poses.why))
            self.name = ""
        if self.due is not None and t >= self.due[0]:
            self.due, f = None, self.due[1]
            self.push.knows(f)
        p = self.poses
        if not walking and self.plays:  # on the floor, in somebody's hands, kicking, sitting down: it does not take that up again afterwards
            self.part, self.tune = "", None
            if p.phase:
                p._over("no legs for it")
        if self.part == "groove":
            b = self.beats.beat(t)
            if b >= BEATS - 0.3 - self.late["bob"] * self.beats.bpm / 60.0 or np.any(np.abs(c[:3]) > 1e-3) and p.phase == "":
                self.part = ""
                p.stop()
            elif not p.phase and walking and not self.push.alone() and not np.any(np.abs(c[:3]) > 1e-3):  # pushed, and on its feet again
                if p.why in ("the floor is not level", "it does not stand still"):
                    self.part = ""  # (it cannot here)
                else:
                    p.play(self._groove(b, b + 1.0), you=self.you)
        return self.push.ask(p.command(c), walking)

    # ---- told of a push, where it cannot feel one

    def pushed(self, frm: float, hard: float, t: float, rng) -> bool:
        """Somebody has pushed it (rad: from where, 0 ahead, left positive; m/s). True if it noticed."""
        kind = "piece" if self.poses.phase in ("play", "stay", "back") else "walk" if np.any(np.abs(getattr(self, "asked", np.zeros(7))[:3]) > 1e-3) else "stand"
        felt = hard >= 0.2 and rng.random() < float(np.interp(hard, HARD, FEELS[kind]))
        if felt:
            self.due = (t + FEELS["late"], Felt(frm, hard, 1.0))
        return felt
