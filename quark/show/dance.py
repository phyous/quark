"""One piece, in time with the duck's own tune (quark/show/tune.py): it listens, walks a small circle, plants its feet, bobs and wags, circles back, and bows.

What makes it keep time, and nothing of it is trained:

steps       the walking legs step to a clock that is two of their inputs (its cosine and sine). It always went round once in 0.56 s. Here it goes round once a beat, by a number:
            ``rate`` = 0.56 x beats a minute / 60 of its old steps at each step. The left foot is to land on the beat and the right one half way to the next
bobs, wag   with both feet planted the legs follow a table of poses (dance_table.json, from the pose solver of work/gen21/skills_reckon/bodylanguage.py): lowest on every beat,
            and turned farthest to one side on one beat and to the other on the next. The head turns the other way by as much, so that the eyes stay where they are
ahead       everything is ordered early by what it takes to happen (``Late``: measured, work/gen21/show/dance/)
its feet    every robot has its own delay and its own servos: 20 to 33 ms rms from one to the next. It feels its own feet land and puts the clock right by that (``Dance._feet``)

    d = Dance(107.0, first=0.2, late=WIRES)                       # first: the time of the tune's first beat, on the clock that ``t`` is told by
    d.join(body)  or  d.join(duck)                                # quark/body.py's Body, or the program that runs on the robot (robot/body.py Duck)
    body.step(d.step(t, x, y, heading))  or  duck.ask(d.step(t, x, y, heading)); duck.tick()       # fifty times a second. (Not ``steered``: it brings its own steering)
    if d.done(t): d.leave()                                       # it has come up from its bow: gives it back as it was. ``d.shift`` is what it has learnt of its own feet: Dance(..., shift=) next time

The first three beats after 56 are silence: it comes up from the bow. Only on a level floor without toys, half a metre free all round.

Pushed while its feet are planted, the walking legs have it back at once, and when it stands quietly it takes the beat up again (``Planted``). Where a sole does not lie level it does not plant.
Pushed while it walks, the legs catch it as ever: the clock runs on, so it is still in time afterwards."""

from __future__ import annotations

import collections
import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from ..rest import LEGS, MIRROR, YIELD, YIELD_MAX, Rest
from .tune import BEATS, FORM

STRIDE = 28  # steps of 20 ms that the clock takes for one round when it is left alone
TABLE = Path(__file__).with_name("dance_table.json")
BOB_MM, WAG_DEG = 12.0, 10.0
BOW = 0.8  # of the table's 16 degrees: at all of it one robot tipped over in 576 dances
AHEAD = 0.10  # m/s round the circle
TURN_MAX = 0.88  # rad/s: from 0.9 on the legs would change over to their mirror for turns to the right (quark/body.py Legs.STEER)
COAST = 0.5  # rad: what its last steps turn it on after it was told to stop
LISTEN, FELT, WILD = 1.0, 0.010, 0.130  # how much of what it feels it believes; s: by how much it feels a foot land later than it does; s
LOOK = 0.7  # rad: so far round its eyes follow you while it walks
MIRRORED = True
EVEN, GIVE = True, np.array([1.2, 1.0, 1.25])  # what the legs are told for what is asked: they do less than they are told
ROUND = 2 * math.pi
KEEP = 0.8  # rad/s for each rad it is off its circle
D = math.degrees


@dataclasses.dataclass(frozen=True)
class Late:
    """By how much a thing has to be ordered before its time. ``bob``, ``wag``: s. The feet: when a foot comes down the legs' clock shows ``at`` + ``step`` x beats a second, in rounds, the left foot;
    the right one half a round later. (``step`` is a time, but not only a delay: the legs take about as long for a step whatever the clock does, so against a slow clock they are early.)"""

    step: float
    at: float
    bob: float
    wag: float


# measured on 24 robots of seeds 46000 to 46023 at 85 to 130 beats a minute (work/gen21/show/dance/cal_direct.jsonl, cal_wires.jsonl, measure.py)
DIRECT = Late(step=0.295, at=0.184, bob=0.092, wag=0.090)
WIRES = Late(step=0.337, at=0.139, bob=0.095, wag=0.093)


def rate(bpm: float) -> float:
    """By how much the legs' clock goes on at each step (1: as it was trained)."""
    return 0.02 * STRIDE * bpm / 60.0


def smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class Poses:
    """Ten leg angles (rad) for a height (mm), a twist (degrees, to the left) and a bow (0 to 1)."""

    def __init__(self, path=TABLE):
        t = json.loads(Path(path).read_text())
        self.h, self.w, self.legs, self.bow = np.array(t["height_mm"], float), np.array(t["twist_deg"], float), np.array(t["legs"]), np.array(t["bow"])
        self.bow_deg = float(t["bow_deg"][-1])

    def __call__(self, height: float = 0.0, twist: float = 0.0, bow: float = 0.0) -> np.ndarray:
        i, a = self._at(self.h, height)
        j, b = self._at(self.w, twist)
        T = self.legs
        q = (1 - a) * ((1 - b) * T[i, j] + b * T[i, j + 1]) + a * ((1 - b) * T[i + 1, j] + b * T[i + 1, j + 1])
        k, c = self._at(np.linspace(0.0, 1.0, len(self.bow)), bow)
        return q + (1 - c) * self.bow[k] + c * self.bow[k + 1] - self.bow[0]

    @staticmethod
    def _at(axis, x):
        x = min(max(x, axis[0]), axis[-1])
        i = min(int(np.searchsorted(axis, x, side="right")) - 1, len(axis) - 2)
        return i, (x - axis[i]) / (axis[i + 1] - axis[i])


class Even:
    """In the place of the cruise control (quark/pace.py) while it dances: that changes what the legs are told within every stride, and a foot that is told something new steps when it likes."""

    def __init__(self, pace):
        self.lo, self.hi, self.dt, self.more = pace.lo, pace.hi, pace.dt, np.zeros(3)

    def reset(self) -> None:
        self.more[:] = 0.0

    def adjust(self, asked, obs):
        return np.clip(np.asarray(asked, dtype=np.float64) * GIVE, self.lo, self.hi)


class Planted(Rest):
    """In the place of standing at ease (quark/rest.py), with its guards: given a pose (height mm, twist degrees, bow 0 to 1) and standing quietly on two level soles, the legs glide into it in
    ``GLIDE`` s and follow it; pushed, tipped or asked to walk, the walking policy has them back at once. What it was ordered to do is taken off what it feels, so that its own wag is no shove."""

    GLIDE, CALM = 0.7, 0.16

    def __init__(self, default, scale, dt, late: float):
        self.poses, self.lag, self.feel = Poses(), max(int(round(late / dt)), 0), lambda obs: None
        self.pose, self.trips, self.planted, self.whys = None, 0, False, collections.Counter()  # (whys: how often each guard gave the legs back)
        super().__init__(default, scale, dt)

    def reset(self) -> None:
        super().reset()
        self.planted, self.trail = False, collections.deque(maxlen=40)
        self.why = ""

    # (``on`` stays False: the robot's own program takes a robot at ease for one that does not move, robot/feet.py, and this one does)
    def adjust(self, action, obs, asked):
        self.feel(obs)
        up, v, gyro = obs[101:104], obs[104:107], obs[0:3]
        h, w, b = self.pose or (0.0, 0.0, 0.0)
        self.trail.appendleft((w, b * self.poses.bow_deg) if self.planted else (0.0, 0.0))
        then = lambda n: self.trail[min(n, len(self.trail) - 1)]
        (w0, b0), (w1, b1) = then(self.lag), then(self.lag + 1)
        spin = np.radians([0.0, b0 - b1, w0 - w1]) / self.dt  # what it was told to turn by, when it is done
        q, raw = obs[13:27] + self.default, D(math.atan2(up[0], up[2]))  # (negative: nose down)
        lean, sole = raw + b0, raw + np.degrees([q[2] + q[3] + q[4], q[12] + q[13] - q[11]])
        self.sole = sole if self.sole is None else self.sole + (self.dt / 0.25) * (sole - self.sole)
        self.quick = self.quick + (self.dt / 0.08) * (sole - self.quick)
        young = self.t < self.GLIDE + 0.4
        tilt, drift, turn = (18.0, 0.12, 0.7) if not self.planted else (25.0, 0.25, 1.3) if young else (12.0, 0.25, 1.3)
        # (Not "are both feet down?": without switches that is guessed from the servos' load, and a leg that stands on its end stop has none. Quiet and level soles say it)
        checks = dict(asked=self.pose is not None and not np.any(np.abs(asked) > 1e-3), tilt=abs(lean) < tilt and abs(D(math.atan2(up[1], up[2]))) < tilt,
                      drift=np.linalg.norm(v[:2]) < drift, spin=np.linalg.norm(gyro - spin) < turn, sole=np.abs(self.sole).max() < (7.5 if self.planted else 5.0), quick=not self.planted or np.abs(self.quick).max() < 9.0)
        if not all(checks.values()):
            self.calm = 0.0
            if self.planted:
                self.planted, self.why = False, next(k for k, ok in checks.items() if not ok)
                self.trips += self.why != "asked"
                self.whys[self.why] += 1
            return action
        self.calm += self.dt
        if not self.planted:
            if self.calm < self.CALM:
                return action
            self.planted, self.t, self.start = True, 0.0, obs[83:97][LEGS].astype(np.float64).copy()
            self.off[:], self.err[:], self.quick = 0.0, 0.0, self.sole.copy()
        self.t += self.dt
        f = smooth(self.t / self.GLIDE)
        e = obs[83:97][LEGS] - (obs[13:27][LEGS] + self.default[LEGS])
        e = np.stack([e[:5], e[5:] * MIRROR])
        self.err += (self.dt / 0.2) * (e - self.err)
        if f >= 0.5 and abs(w) < 1.0:  # while it does not twist (which is one leg against the other on purpose): what the legs push against each other is let go (quark/rest.py)
            apart = 0.5 * (self.err[0] - self.err[1])
            give = np.stack([apart, -apart])
            give[:, 0], give[:, 1] = 0.0, 0.5 * (self.err[0, 1] + self.err[1, 1])
            self.off = np.clip(self.off - YIELD * self.dt * give, -YIELD_MAX, YIELD_MAX)
        pose = self.start + f * (self.poses(h, w, b) - self.start) + np.r_[self.off[0], self.off[1] * MIRROR]
        out = np.array(action, dtype=np.float64)
        out[LEGS] = np.clip((pose - self.default[LEGS]) / self.scale, -1.0, 1.0)
        return out


class Dance:
    """The orders of the piece at any moment. ``person``: where the one it dances for is (m, from where it stands now, ahead and left; how high the eyes)."""

    def __init__(self, bpm: float, first: float = 0.0, late: Late = DIRECT, person=(1.8, 0.0, 0.9), spot: bool = True, ahead: float = AHEAD, shift: float = 0.0):
        self.bpm, self.first, self.late, self.person, self.spot, self.ahead = float(bpm), first, late, np.asarray(person, dtype=float), spot, ahead
        self.rate, self.target, self.home, self.part, self.t = rate(bpm), None, None, "listen", 0.0
        self.shift, self.landed, self.air, self.walking = shift, [], [0, 0], False  # rounds: what it has found out about its own feet

    # ---- time

    def beat(self, t: float) -> float:
        """Which beat it is, 0 the first."""
        return (t - self.first) * self.bpm / 60.0

    def clock(self, t: float) -> float:
        """What the legs' clock shows at ``t`` (0 to 28), for the feet to come down on the beat and half way between."""
        return STRIDE * ((self.beat(t + self.late.step) + self.late.at + self.shift) % 1.0)

    def over(self, t: float) -> bool:
        return self.beat(t) >= BEATS

    def done(self, t: float) -> bool:
        """The tune is over and it stands upright again."""
        return self.beat(t) >= BEATS + 2.5

    def _feet(self, obs) -> None:
        """It listens to its own feet: what it feels of them (its own guess which foot is down) says by how much this robot, with its own delay and its own servos, is early or late,
        and the clock is put right by that, quickly at first and then slowly."""
        b = self.beat(self.t)
        for k in (0, 1):
            if not obs[97 + k]:
                self.air[k] += 1
                continue
            if self.air[k] >= 4 and self.walking:
                off = (b - 0.5 * k - FELT * self.bpm / 60.0 + 0.5) % 1.0 - 0.5
                self.landed.append((k, b, off))
                if abs(off) * 60.0 / self.bpm < WILD:  # (else it is a step too many, or a scuff)
                    n = sum(abs(x[2]) * 60.0 / self.bpm < WILD for x in self.landed)
                    self.shift = float(np.clip(self.shift + LISTEN * max(1.0 / (n + 2), 0.08) * off, -0.2, 0.2))
            self.air[k] = 0

    # ---- the piece

    def _walks(self, b: float):
        """(-1 or 1: which way round, how much of the circle by now) while it is to walk, else None."""
        for part, way in (("circle", 1), ("back", -1)):
            a, z = FORM[part]
            if a - 0.75 <= b < z - 0.55:  # the order goes out so much before the first step and before the last
                return way, min(max((b - a) / (z - a - 0.6), 0.0), 1.0)
        return None

    def _pose(self, t: float):
        """(height, twist, bow) that is to be true ``late`` after now, or None while the walking legs have it."""
        b, bob, wag = self.beat(t), self.beat(t + self.late.bob), self.beat(t + self.late.wag)
        (p0, _), (s0, s1), (e0, e1) = FORM["plant"], FORM["sway"], FORM["pose"]
        if p0 <= b < s1 - 0.8:
            full = lambda x: smooth(x - (s0 - 1.0)) * smooth(s1 - 0.25 - x)
            return -BOB_MM * full(bob) * math.cos(2 * math.pi * bob), WAG_DEG * full(wag) * math.cos(math.pi * wag), 0.0
        if e0 <= b:
            return 0.0, 0.0, BOW * smooth((bob - (e0 + 1.6)) / 1.4) * (1.0 - smooth((bob - (e1 + 0.5)) / 1.5))
        return None

    def step(self, t: float, x: float, y: float, heading: float) -> np.ndarray:
        """The seven numbers of the command, with the clock and the pose set in what it has joined. ``x``, ``y``, ``heading``: where it is, by whatever knows (its own reckoning will do)."""
        if self.home is None:
            self.home = (x, y, heading)
        x0, y0, h0 = self.home
        b, c, s = self.beat(t), math.cos(h0), math.sin(h0)
        turned = heading - h0
        if self.legs is not None and (self.planted.planted or b < FORM["circle"][0] - 1.0):  # it goes round to the right as well as to the left if it is shown that in a mirror (quark/body.py Legs):
            self.legs.now, self.legs.due = (0, MIRRORED and b > FORM["sway"][0]), 0  # changed over while it stands, not on the way
        ask, go, pose = np.zeros(7), self._walks(b), self._pose(t)
        self.part = next((k for k, (i, j) in FORM.items() if i <= b < j), "over" if b > 0 else "listen")
        if go:
            way, share = go
            T, round_ = (16.0 - 0.6) * 60.0 / self.bpm, ROUND - COAST  # (its last step turns it on after it was told to stop)
            want = way * round_ * share
            off = (want - turned + math.pi) % (2 * math.pi) - math.pi
            ask[0], ask[2] = self.ahead, float(np.clip(way * round_ / T * (0.0 < share < 1.0) + KEEP * off, -TURN_MAX, TURN_MAX))
            if way * ask[2] < 0.15:
                ask[2] = way * 0.15
        px, py, pz = self.person
        dx, dy = x0 + c * px - s * py - x, y0 + s * px + c * py - y
        az = (math.atan2(dy, dx) - heading + math.pi) % (2 * math.pi) - math.pi
        el = math.atan2(pz - 0.36, math.hypot(dx, dy))
        roll = 0.0
        if go:  # past its shoulder it lets go of you with its eyes, looks where it goes, and finds you again on the other side
            keep = (1.0 - smooth((abs(az) - LOOK) / 0.8)) * self.spot
            az, el = az * keep, el * keep
        if self.part == "listen":  # it cocks its head, and then it has it
            roll = 0.38 * smooth((b - 0.4) / 0.5) * (1.0 - smooth((b - 2.7) / 0.5))
        if pose:
            _, wag, bow = pose
            az -= math.radians(wag) if self.planted.planted else 0.0
            down = bow / BOW * smooth(1.0 - (b - (BEATS - 1.2)) / 0.6)  # the eyes go down with the bow, and come up to you while it still holds it
            el = el * (1.0 - down) - 0.5 * down + math.radians(self.planted.poses.bow_deg) * bow * (1.0 - down)
        ask[3:6], ask[6] = self._gaze(float(np.clip(az, -1.4, 1.4)), el), roll
        self.planted.pose, self.t, self.walking = pose, t, bool(go)
        self._show(self.clock(t))
        return ask

    # ---- what it is joined to

    def join(self, to) -> None:
        self.target = to
        if hasattr(to, "walker"):  # robot/body.py's Duck: the clock is walker.phase, which that adds 1 to by itself after every step
            w, shape = to.walker, to.shape
            self.planted, self.before = Planted(w.home, w.scale, w.dt, self.late.wag), w.rest
            w.rest = self.planted
            pace = w.pace
            if EVEN:
                w.pace = Even(pace)
            self.legs = w.net
            table = shape["gaze_az"], shape["gaze_el"], shape["gaze"]

            def show(phase):
                w.phase = phase

            def back():
                w.rest, w.pace, w.phase = self.before, pace, int(w.phase) % STRIDE
                pace.reset()
                w.rest.reset()
        else:  # quark/body.py's Body: the clock is in the observation that the legs are about to answer
            b = to
            self.planted, self.before = Planted(b.env.default_actuator, b.env.cfg.action_scale, b.dt, self.late.wag), b.rest
            b.rest = self.planted
            pace = b.pace
            if EVEN:
                b.pace = Even(pace)
            self.legs = b.legs
            table = b._az, b._el, b._gaze

            def show(phase):
                a = 2 * math.pi * phase / STRIDE
                b._obs = np.array(b._obs)
                b._obs[0, 99], b._obs[0, 100] = math.cos(a), math.sin(a)

            def back():
                b.rest, b.pace = self.before, pace
                pace.reset()
                if b.rest is not None:
                    b.rest.reset()
        self._show, self.leave, self.table = show, back, table
        self.planted.feel = self._feet

    def _gaze(self, az: float, el: float) -> np.ndarray:
        """Neck pitch, head pitch and head yaw that look there from the trunk (quark/body.py gaze_command)."""
        A, E, T = self.table
        fi, fj = np.interp(az, A, np.arange(len(A))), np.interp(el, E, np.arange(len(E)))
        i, j = min(int(fi), len(A) - 2), min(int(fj), len(E) - 2)
        a, b = fi - i, fj - j
        return (1 - a) * (1 - b) * T[i, j] + a * (1 - b) * T[i + 1, j] + (1 - a) * b * T[i, j + 1] + a * b * T[i + 1, j + 1]
