"""It feels a push, and looks round at who did it.

What it feels with is what the walking legs are told every step: gyro, accelerometer, the servos' angles and where they were aimed (the policy's own observation, 107 numbers; the same in
robot/legs.py and quark/body.py). No camera, no switch, nothing from the simulator.

``Feels``   was that somebody? In three small tables (push.npz, made by push_fit.py on emulated robots):
              expects   from its last three readings and its own orders, what it will feel in the next step: how it turns, what pulls at it, how fast it goes. What it does itself does not
                        surprise it. (Learnt from walks nobody disturbed: a real duck can learn it afresh by walking about for some minutes)
              knows     (one for standing, one for walking, one for while it plays a piece with both feet planted: quark/show/pose.py, act.py) from the last quarter of a second of surprises, against how much it has been surprised lately (it feels finer the quieter it stands), and how its joints give: a push or
                        not, from where, how hard. The noes it has learnt from are toys trodden on, walls, tables' legs, being picked up and put down, its own starts, stops, turns and dances
            Fitted on emulated servos and an emulated balance sensor: ON A REAL DUCK IT HAS TO BE FITTED AGAIN, like robot/data/load.npz.
            On robots it had never met, shoved by 0.3 to 0.6 m/s (push_trials.py): right within 45 degrees 385 of 433 standing and dancing, 185 of 215 walking among toys, where it also takes
            something else for a push once in four minutes. A hand's soft nudge, under 0.2 m/s, it does not feel (1 of 49). How hard it was it tells only roughly: 0.2, 0.45 or more.
            While it dances (act_trials.py, a hand from the side, 0.3 to 0.45 m/s): 56 of 96; from anywhere and up to 0.6 m/s 208 of 224. See quark/show/act.py.
            Fitted once more on 2026-12-23, for standing on robots that stand at ease and for the pieces on the new dance: it looks round at nobody 0 times in 72 minutes of standing (before: 25) and 0 times in 80
            minutes of pieces and dances, on robots it had not met.
            It wants the robot's own senses. Those of quark/body.py have an invented noise that hides a push (standing, 4 of 55 felt): there, tell it (``knows``) or run robot/ on the emulated wires.
``Push``    what it does about it:
              catch   the legs have control at once, whatever else was being played with them
              look    the head goes round to where it came from, to the hand first and then up to where a face would be; if it was walking it stands still. One sound. It has sunk by then: the walking legs catch a push
                      with bent knees, two to three centimetres lower than it stands at ease. It stays down there for as long as it looks
              back    the head goes back to what it was doing, slower than it came; whatever had the legs may have them again, and it rises
            The third push within half a minute bores it: a slow look, no sound, and it does not stop for it. So does every further one, until it has been left alone for half a minute.

How to join it to a body (robot/body.py's ``duck.walker`` or quark/body.py's ``body``):

    push = Push()
    walker.rest = push.over(walker.rest)        # it reads the observation there; while it catches itself nobody else has the legs
    every step:  command = push.ask(command)    # ahead, left, turn, neck pitch, head pitch, head yaw, head roll: with its look in it. ``ask(command, False)`` while the walking legs
                                                # do not have it (on the floor, in somebody's hands, kicking): it drops whatever it was doing about a push
                 push.now                       # Now: phase, sound (its name, once), felt (Felt, once), busy

Whatever plays poses with the legs stands in ``rest``'s place, as robot/rest.py does: ``adjust(action, obs, asked)``, ``reset()`` (give the legs back now), ``on``, ``t``."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np

TABLE = Path(__file__).resolve().parent / "push.npz"
LEGS = np.r_[0:5, 9:14]
JOINTS = np.r_[LEGS, 5:9]
BACK = 3  # readings that say what comes next
PAST = 12  # steps of 20 ms it looks back over to know
LEAST = 5  # steps in a row it has to have felt something: the first two or three say little of where from
AGAIN_S = 1.2  # s after a push before it can feel another: so long it staggers
WINDOW_S, BORED = 30.0, 3  # so many within so long bore it

LOOK_S = 1.1  # s it looks, from when the head is there
HAND, HAND_S = -0.10, 0.30  # rad, s: first it looks at the hand that did it, for so long,
UP = 0.35  # rad: and then up at whose it is. A face is higher than a duck; the neck does what it can of it
FAST, SLOW, HOME = 2.5, 0.8, 1.2  # rad/s: the look (robot/legs.py lets the neck go no faster), the bored look, and back
SOUNDS = ("hmph", "snort")  # quark/sounds.py: a small offended hmph; the second time a dry little snort; then nothing. Never "gasp": it is not afraid

# ---- what the tables are told. ``obs``, ``before``: (..., 107), the observation of a step and of the step before it

FELT = np.array([1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 5.0, 5.0]) / np.array([0.15, 0.15, 0.2, 0.2, 0.3, 0.4, 0.15, 0.15])  # rad/s, m/s^2, m/s to one: about what surprises it while it walks
FINEST = np.array([0.5, 0.4, 0.4, 0.35, 0.25, 0.3, 0.2, 0.2])  # of those: what its sensors hiss
LATELY, FORGET = math.exp(-0.02 / 1.0), math.exp(-0.02 / 0.5)


def felt(obs: np.ndarray) -> np.ndarray:
    """Turning, what pulls at it besides its weight, speed over the floor (ahead, left): (..., 8), each to about one."""
    return np.concatenate([obs[..., 0:3], obs[..., 3:6] - 9.81 * obs[..., 101:104], obs[..., 104:106]], axis=-1) * FELT


def reading(obs: np.ndarray, before: np.ndarray, home: np.ndarray) -> np.ndarray:
    angle, was = obs[..., 13:27], before[..., 13:27]
    return np.concatenate([felt(obs), 5.0 * obs[..., 101:103], 8.0 * (obs[..., 83:97] - angle - home)[..., LEGS], 15.0 * (angle - was)[..., JOINTS], angle[..., LEGS],
                           obs[..., 97:101], obs[..., 6:9] * np.array([4.0, 4.0, 1.0])], axis=-1)


def order(obs: np.ndarray, before: np.ndarray) -> np.ndarray:
    """What it told its servos between the two."""
    return 8.0 * (obs[..., 83:97] - before[..., 83:97])[..., JOINTS]


def strain(obs: np.ndarray, home: np.ndarray) -> np.ndarray:
    """How far its legs' joints are from where they are aimed: 1 is 1.4 degrees, about 1 N m."""
    return (40.0 * (obs[..., 83:97] - obs[..., 13:27] - home))[..., LEGS]


def stirring(obs: np.ndarray):
    """Is it told to go anywhere? Standing and walking have a table each for what it knows."""
    return np.any(np.abs(obs[..., 6:9]) > 1e-3, axis=-1)


def layer(x, z, k: str) -> np.ndarray:
    h = np.tanh(((x - z[k + "mean"]) / z[k + "std"]) @ z[k + "w0"] + z[k + "b0"])
    return h @ z[k + "w1"] + z[k + "b1"]


def knows(x, z, k: str) -> np.ndarray:
    """The mean of two tables that learnt the same in another order: a little surer than one."""
    return 0.5 * (layer(x, z, f"{k}0_") + layer(x, z, f"{k}1_"))


@dataclasses.dataclass
class Felt:
    frm: float  # rad: where it came from, 0 straight ahead, left positive
    hard: float  # m/s: about how much faster it would have made the whole robot. Rough: 0.8 is still told as 0.5
    sure: float  # 0 to 1
    nth: int = 1  # the how manieth within half a minute


class Surprise:
    """From one observation after the other (as it is and in a mirror: (2, 107)) the numbers ``knows`` looks at. Also for many robots at once: anything (..., 107)."""

    def __init__(self, z, home):
        self.z, self.home = z, home
        self.n, self.old = 0, None

    def step(self, obs: np.ndarray) -> np.ndarray | None:
        """(..., wide), or None while it has not seen enough."""
        z, old = self.z, self.old
        r = reading(obs, obs if old is None else old, self.home)
        if old is None:
            self.last = [r] * BACK
            self.expected = felt(obs)
            self.lately, self.usual = np.ones_like(self.expected), strain(obs, self.home)
            self.rows: list[np.ndarray] = []
            self.left: list[tuple] = []
        else:
            self.expected = felt(old) + layer(np.concatenate([*self.last, order(obs, old)], axis=-1), z, "e_")
            self.last = [r, *self.last[:-1]]
        e, s = np.clip(felt(obs) - self.expected, -20.0, 20.0), strain(obs, self.home)
        if len(self.left) > PAST:  # (what has just happened does not count for "lately": it would hide itself)
            e0, s0 = self.left.pop(0)
            self.lately = LATELY * self.lately + (1.0 - LATELY) * np.minimum(e0 * e0, 100.0)
            self.usual = FORGET * self.usual + (1.0 - FORGET) * s0
        self.left.append((e, s))
        width = np.sqrt(self.lately) + FINEST
        foot = obs[..., 97:99]
        self.rows.insert(0, np.concatenate([np.clip(e / width, -10.0, 10.0), e, s - self.usual, foot, np.abs(foot - (foot if old is None else old[..., 97:99])), 5.0 * obs[..., 101:103], 2.0 * obs[..., 99:101]], axis=-1))
        del self.rows[PAST:]
        self.old, self.n = obs, self.n + 1
        if self.n <= PAST:
            return None
        return np.concatenate([*self.rows, np.log(width), obs[..., 6:9] * np.array([4.0, 4.0, 1.0])], axis=-1)


class Feels:
    """``step`` once every 20 ms with the walking legs' observation: a Felt, or None."""

    def __init__(self, home, mirror, dt: float = 0.02, table=TABLE):
        with np.load(table) as z:
            self.z = {k: z[k].astype(np.float64) for k in z.files}
        self.home, (self.perm, self.sign), self.dt = np.asarray(home, dtype=np.float64), mirror, dt
        self.over, self.bias = self.z["over"].copy(), float(self.z["bias"])  # evidence is added up, step by step, until it is enough: so much standing, walking, playing a piece
        self.reset()

    def reset(self) -> None:
        """It starts afresh: set down, on its feet again. For the first quarter of a second it feels nothing."""
        self.surprise, self.wait, self.votes, self.logit, self.sum = Surprise(self.z, self.home), 0.0, [], -20.0, 0.0

    def step(self, obs, plays: bool = False) -> Felt | None:
        """``plays``: a piece has the legs."""
        o = np.asarray(obs, dtype=np.float64).reshape(-1)
        x = self.surprise.step(np.stack([o, o[self.perm] * self.sign]))
        self.wait = max(self.wait - self.dt, 0.0)
        if x is None:
            return None
        goes = 1 if stirring(o) else 2 if plays else 0
        y = knows(x, self.z, "skg"[goes])
        self.logit, vx, vy = 0.5 * (y[0, 0] + y[1, 0]), 0.5 * (y[0, 1] + y[1, 1]), 0.5 * (y[0, 2] - y[1, 2])
        self.sum = 0.0 if self.wait > 0.0 else max(0.0, self.sum + min(self.logit, 3.0) + self.bias)
        if self.sum == 0.0:
            self.votes = []
            return None
        self.votes.append((1.0 / (1.0 + math.exp(-min(self.logit, 30.0))), vx, vy))
        if self.sum <= self.over[goes] or len(self.votes) < LEAST:
            return None
        v = np.array(self.votes[-3:])  # where it was sent: the later it is, the better it knows
        w = v[:, 0] * np.array([1.0, 2.0, 3.0])
        way = (w[:, None] * v[:, 1:]).sum(axis=0) / w.sum()
        self.votes, self.sum, self.wait = [], 0.0, AGAIN_S
        return Felt(math.atan2(-way[1], -way[0]), float(np.hypot(*way)), float(v[:, 0].max()))


@dataclasses.dataclass
class Now:
    """What it does about it at this moment."""

    phase: str = ""  # "", catch, look, back
    sound: str = ""  # a name for the voice, in the one step in which it begins
    felt: Felt | None = None  # in the one step in which it knows: for the mind, and the diary
    bored: bool = False

    @property
    def busy(self) -> bool:
        return bool(self.phase)


class Push:
    CATCH_S = 0.3  # s after it knows: nobody but the walking legs has the legs
    HEAD_S = 0.04  # s after it knows: the legs first

    def __init__(self, shape=None, dt: float = 0.02, table=TABLE):
        if shape is None:
            from robot.shape import Shape

            shape = Shape()
        self.shape, self.dt = shape, dt
        self.feels = Feels(shape.home, (shape["mirror_obs"], shape["mirror_obs_sign"]), dt, table)
        self.reach = shape["head_limits"]
        self.clock, self.times, self.told = 0.0, [], np.zeros(4)
        self.stop()

    def stop(self) -> None:
        """Whatever it was doing about a push, no more of it."""
        self.at, self.felt, self.fresh, self.head, self.goal, self.bored, self.there = None, None, None, None, np.zeros(4), False, None
        self.now = Now()

    def over(self, rest) -> "Over":
        return Over(self, rest)

    # ---- once a step, before the legs are asked

    def ask(self, command, walking: bool = True) -> np.ndarray:
        """What is asked of the body (7), with what it does about a push in it. ``walking``: the walking legs have it (they stand, too)."""
        c, dt = np.array(command, dtype=np.float64), self.dt
        self.clock += dt
        if not walking:
            if self.at is not None and self.clock - self.at < 1.0:  # (somebody has picked it up, or it is on the floor: that was no nudge to be bored by)
                self.times = self.times[:-1]
            self.stop()
        self.now = now = Now(bored=self.bored)
        now.felt, self.fresh = self.fresh, None
        if self.at is None:
            self.told = c[3:7].copy()
            return c
        s = self.clock - self.at
        if now.felt is not None:
            now.sound = "" if self.bored else SOUNDS[(now.felt.nth - 1) % len(SOUNDS)]
        if self.head is None:
            if s < self.HEAD_S:
                now.phase = "catch"
                c[3:7] = self.told
                return c
            self.head, self.there = self.told.copy(), None
            self.goal, self.hand = self.face(self.felt.frm), self.face(self.felt.frm, HAND)
        looking = self.there is None or self.clock - self.there < LOOK_S
        at_hand = not self.bored and (self.there is None or self.clock - self.there < HAND_S)
        to, fast = (self.hand if at_hand else self.goal, SLOW if self.bored else FAST) if looking else (c[3:7], HOME)
        gap = to - self.head
        far = float(np.abs(gap).max())
        self.head = self.head + gap * min(fast * dt / max(far, 1e-9), 1.0)
        if looking and self.there is None and far < 0.1:
            self.there = self.clock
        now.phase = "catch" if s < self.CATCH_S else "look" if looking else "back"
        if looking and not self.bored:
            c[:3] = 0.0
        c[3:7] = self.told = self.head.copy()
        if not looking and far < 0.05:
            self.stop()
        return c

    def face(self, frm: float, up: float = UP) -> np.ndarray:
        """Neck pitch, head pitch, head yaw, head roll to look that way and up; from behind, over that shoulder as far as the neck goes."""
        d = self.shape
        az, el, T = d["gaze_az"], d["gaze_el"], d["gaze"]
        top = float(self.reach[2, 1])
        a = float(np.clip(frm, -top, top))
        i, j = int(np.argmin(np.abs(az - a))), int(np.argmin(np.abs(el - up)))
        n, p, y = (float(v) for v in T[i, j])
        return self.shape.clear_head(np.array([n, p, y, 0.0]))

    # ---- once a step, where the legs are decided

    def feel(self, obs, plays: bool = False) -> None:
        f = self.feels.step(obs, plays)
        if f is not None:
            self.knows(f)

    def knows(self, f: Felt) -> None:
        """It has been pushed. (Also for whoever knows better than it can feel, e.g. a playground that has the finger: ``push.knows(Felt(frm, hard, 1.0))``.)"""
        self.times = [t for t in self.times if self.clock - t < WINDOW_S] + [self.clock]
        f.nth = len(self.times)
        self.bored = f.nth >= BORED
        self.at, self.felt, self.fresh, self.head = self.clock, f, f, None

    def alone(self) -> bool:
        """Nobody but the walking legs has the legs now."""
        return self.at is not None and (self.clock - self.at < self.CATCH_S or (self.now.phase == "look" and not self.bored))


class Over:
    """In the place of ``rest``: it feels with the legs' observation, and gives the walking legs back at a push."""

    def __init__(self, push: Push, rest):
        self.push, self.rest, self.gave = push, rest, False

    on = property(lambda self: self.rest.on)
    t = property(lambda self: self.rest.t)
    reach = property(lambda self: None if self.push.alone() else getattr(self.rest, "reach", None))

    def reset(self) -> None:
        """The body has been set down, or is on its feet again (robot/legs.py forget, quark/body.py place)."""
        self.push.feels.reset()
        self.push.stop()
        self.rest.reset()

    def adjust(self, action, obs, asked):
        p = self.push
        p.feel(obs, getattr(self.rest, "phase", "") in ("play", "stay", "back"))
        if p.alone():
            if not self.gave:
                self.rest.reset()
                self.gave = True
            return action
        self.gave = False
        return self.rest.adjust(action, obs, asked)
