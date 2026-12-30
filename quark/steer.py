"""Turning towards somewhere and staying turned: the law that asks the legs for a turning rate.

Until generation 18 the request was a gain times the heading's error, let through no faster than ``turn_accel``, and then the speed
keeper (quark/pace.py) added up whatever turn was still owed. The legs answer a request about a quarter of a second late and then
overdo it by a quarter (work/steer/ident.py); with the keeper they overdid it by two thirds. All that acting late, one after the other,
the body swung about the way it wanted to go, 30 degrees to either side once every 1.8 s, and in 10 s it often never settled.

Here one law does it. It remembers what it asked for in the last quarter of a second, which the legs have not yet done, and counts
that turn as made:

    turn asked = a gain times (wanted - heading - turn still to come)

and nothing after it holds the request back or adds to it: the decider's ``turn_accel`` lets it through, and in the steps in which this
law has spoken the keeper passes the turn on as it is. Turns that come from elsewhere (an act, "turn left") are kept to as before.

Asked to turn on the spot it asks for at least LEAST, or for nothing: a push through the first step, which the keeper used to give.

    s = Steer(); s.reset()
    wz = s.step(heading, wanted, dt, top, asked)          # once a step; ``asked``: the turn that was really asked of the legs last time
    s.feel(heading, dt, asked); wz = s.ask(wanted, top)   # the same in two parts, for a decider that does not turn at every step

Off unless a generation's decider has ``steer=1.0`` (or QUARK_STEER=1 in the environment); with 2.0 it also keeps to its side in a half turn (HALF).
"""

from __future__ import annotations

import math
import os

from .pace import Pace

GAIN = 1.8  # rad/s for each radian off
LATE = 0.24  # s: what was asked in this time is still to come
LEGS = 1.27  # how much of a turn the legs make of one that was asked
ACCEL = 30.0  # rad/s^2: how fast the request may change (there is no second limit)
LEAST = 0.30  # rad/s: asked for less than this from a stand the legs may never start (0.20: 4 robots of 60 did not; 0.25 and more: all did). Walking there is no such threshold
HOLD = 0.6  # s
NEAR = 0.08  # rad: standing and this near, it leaves it at that
HALF = 2.55  # rad: with more than this to go it keeps to the side it has begun with (from generation 20). Half a turn left and half a turn right are the same heading: with
# every sway of its body the shorter way was the other one, and it stood there and trod


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Steer:
    accel = ACCEL

    def __init__(self, half: float = math.inf, least: float | None = None):
        """``half``: HALF, or infinity: no such rule (generation 19). ``least``: LEAST for other legs (their sidecar's "turn_least"): generation 20's, asked for 0.30 from
        a stand, hardly turn at all, and stood for up to 40 s eight degrees short of where they were to face. With it, a small turn that is owed while the body
        hardly turns is asked for until it is made, HOLD at the most: a step or two of asking, after which this law counts the turn as on its way, did not move them."""
        self.half, self.least, self.holds = half, least or LEAST, least is not None
        self.reset()

    def reset(self) -> None:
        self.at = 0.0  # the heading
        self.spoke = False  # it has asked for a turn in this step
        self.side = 0.0  # the side to which it is making a big turn
        self.hold, self.dt = 0.0, 0.02  # the side to which it is making a small turn from a stand, times the seconds left for it
        self.seen: list[float] = []  # the headings of the last LATE seconds
        self.asked: list[float] = []  # the turns asked for in the last LATE seconds, rad each, newest last

    def feel(self, heading: float, dt: float, asked: float = 0.0) -> None:
        """Once a step, whether it is turning or not. ``asked``: the turning rate that was asked of the legs in the last step."""
        if not self.spoke:
            self.side = 0.0
        self.at, self.spoke, self.dt = heading, False, dt
        self.seen = [*self.seen, heading][-int(round(LATE / dt)) :]
        self.asked.append(asked * dt)
        del self.asked[: max(0, len(self.asked) - int(round(LATE / dt)))]

    def ask(self, wanted: float, top: float = 1.6, walking: bool = True) -> float:
        """The turning rate to ask for (rad/s, left positive). ``walking``: more than 0.03 m/s is asked of the legs in this step, any way."""
        self.spoke = True
        err = wrap(wanted - self.at - LEGS * sum(self.asked))
        off = wrap(wanted - self.at)
        if abs(off) < self.half:
            self.side = 0.0
        elif not self.side:
            self.side = math.copysign(1.0, off)
        elif off * self.side < 0 and err * self.side < 0:
            err += 2 * math.pi * self.side
        wz = max(-top, min(top, GAIN * err))
        if self.hold:
            side = math.copysign(1.0, self.hold)
            self.hold = 0.0 if walking or off * side < NEAR or abs(self.hold) <= self.dt else self.hold - side * self.dt
            if self.hold and abs(wz) < self.least:
                return side * self.least
        if not walking and abs(wz) < self.least:
            if self.holds and abs(off) >= NEAR and abs(wrap(self.at - self.seen[0])) < 0.04:
                self.hold = math.copysign(HOLD, off)
                return math.copysign(self.least, off)
            return 0.0 if abs(err) < NEAR else math.copysign(self.least, err)
        return wz

    def step(self, heading: float, wanted: float, dt: float, top: float = 1.6, asked: float = 0.0) -> float:
        self.feel(heading, dt, asked)
        return self.ask(wanted, top)


class Keeper(Pace):
    """The speed keeper, which leaves a turn to the steering when that has asked for it."""

    steer: Steer | None = None

    def adjust(self, asked, obs):
        out = super().adjust(asked, obs)
        if self.steer is not None and self.steer.spoke:
            self.more[2] = 0.0
            out[2] = max(self.lo[2], min(self.hi[2], asked[2]))
        return out


def make(decider) -> Steer | None:
    """For a decider that is to steer this way; None for one that is not (and nothing about it changes)."""
    if not (decider.cfg.get("steer", 0.0) > 0.5 or os.environ.get("QUARK_STEER") == "1"):
        return None
    body = decider.body
    s = Steer(HALF if decider.cfg.get("steer", 0.0) > 1.5 else math.inf, getattr(body, "turn_least", None))
    if type(getattr(body, "pace", None)) in (Pace, Keeper):
        k = Keeper(body.pace.lo, body.pace.hi, body.pace.dt)
        k.steer, body.pace = s, k
    return s
