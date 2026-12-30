"""Standing at ease: legs nearly straight while nothing happens, back to the walking crouch the moment something does.

Left to themselves the walking policies stand in their crouch, one knee on its end stop and the other holding the robot up:
0.25 to 0.55 W in that knee all day long. With the knees at 50 degrees instead of 79 each needs 0.13 W. It takes no skill to
stand there, only the sense to stop doing it in time. So this sits after the policy: asked to stand, both feet down and the
trunk quiet, the legs' targets glide to the easy stance and stay; asked to walk, or pushed, the policy has them back at once.
Standing there, the legs must not work against each other. The feet are where the last step left them, and two straight legs that
both insist on the same pose push the floor apart: 0.3 W in a knee that needs 0.13. That push shows as opposite errors (target
against angle) in the two legs, or as both hips pressing outwards; only those are let go, slowly. What the legs do together,
carrying the weight and keeping it from swaying, is left alone.

Only on level ground. Stopped with a foot on a door strip or a rug's edge, the straight stance is out of balance and tips over, slowly
(22 falls in 84 stops on the strip; the crouch: none). The joints' angles and the sense of up together tell how each sole lies: if either
is off level, it stays in the crouch. And once up, a lean that creeps away from where it settled hands back to the policy.

It decides from the policy's own observation (gyro, up, velocity, contacts); it reads nothing from the simulator.
"""

from __future__ import annotations

import numpy as np

LEGS = np.r_[0:5, 9:14]
# hip yaw, hip roll, hip pitch, knee, ankle (degrees, left leg; the right one mirrored): soles level, the mass centre over
# their middle (work/tmp/stance.py goes through all such poses)
EASY = np.radians([0.0, 3.0, -27.0, 50.0, -23.0])
LEVEL = 5.0  # degrees: how far off level a sole may read (on a flat floor, worn joints and all, up to about 3)
TIP = 7.0  # degrees, read quicker (0.08 s): a sole that begins to turn over an edge. With the edge of the rug under the middle of the
# feet both soles read level until the body rises, and then it goes in half a second
CREEP = 2.5  # degrees from where it settled
CALM_S = 0.5  # quiet for this long before it straightens up
YIELD = 1.5  # per second: how fast the legs stop pushing against each other
YIELD_MAX = np.radians([0.0, 5.0, 14.0, 14.0, 14.0])
MIRROR = np.array([-1.0, -1.0, -1.0, 1.0, 1.0])  # a right leg's angle, written as a left leg's
LEAN = 10.0  # degrees from upright (at ease it stands within 5): a soft push from behind, 0.32 to 0.42 m/s, moves it too little to set off
# ALERT and tips it slowly; at 25 degrees, where this used to be, the policy got it back too late, every time
ALERT = (0.25, 1.3)  # m/s, rad/s: what counts as a shove when at ease. (Quicker, 0.14 and 0.6: 0.78 m/s survived instead of 0.72, but every turn
# of the head set it off and the knees were half as hot again)
GLIDE_S = 1.3  # and this long to do it, all joints in step, so that the soles stay level on the way


class Rest:
    def __init__(self, default: np.ndarray, scale: float, dt: float, easy: np.ndarray = EASY, guessed: bool = False):
        # ``guessed``: which feet are down is a guess from the servos' load (generation 20, robot/load.py). Standing still in the crouch, friction carries part of the
        # weight and the guess flickers: both at once for half a second it hardly ever says, though both are. So it is enough that some foot was down a third of the
        # last half second (in somebody's hands it is a twentieth), with all the rest: told to stand, quiet, upright, both soles level
        self.guessed = guessed
        self.default, self.scale, self.dt = np.asarray(default, dtype=np.float64), scale, dt
        self.easy = np.r_[easy, easy * MIRROR]
        self.reset()

    def reset(self) -> None:
        self.calm, self.on, self.t, self.start = 0.0, False, 0.0, None
        self.quick, self.wait = np.zeros(2), False  # the soles again, smoothed less; it tried here and began to tip: not again until it has moved on
        self.sole, self.lean, self.settled = None, 0.0, None  # each sole's pitch and the trunk's lean, smoothed; the lean it settled at
        self.told = 0.0  # share of the last half second in which some foot was said to be down
        self.off, self.err = np.zeros((2, 5)), np.zeros((2, 5))  # what each leg has given up; its error, smoothed (left, right as a left leg)

    def adjust(self, action: np.ndarray, obs: np.ndarray, asked: np.ndarray) -> np.ndarray:
        """``action`` (14) from the policy, ``obs`` its observation (107), ``asked`` ahead, sideways, turning."""
        up, v, gyro, feet = obs[101:104], obs[104:107], obs[0:3], obs[97:99]
        # while it straightens up it moves itself; once there it hardly moves at all, so a shove shows within a step or two
        self.told += (self.dt / 0.5) * (float(feet.any()) - self.told)
        tilt, drift, spin = (18.0, 0.12, 0.7) if not self.on else (25.0, 0.25, 1.3) if self.t < GLIDE_S + 0.4 else (LEAN, ALERT[0], ALERT[1])
        quiet = not np.any(np.abs(asked) > 1e-3) and (feet.any() if self.on else self.told > 0.33 if self.guessed else feet.all()) and up[2] > np.cos(np.radians(tilt))
        quiet = quiet and np.linalg.norm(v[:2]) < drift and np.linalg.norm(gyro) < spin
        q, lean = obs[13:27] + self.default, np.degrees(np.arctan2(up[0], up[2]))
        sole = lean + np.degrees([q[2] + q[3] + q[4], q[12] + q[13] - q[11]])  # 0: level
        k = self.dt / 0.25
        self.sole, self.lean = (sole, lean) if self.sole is None else (self.sole + k * (sole - self.sole), self.lean + k * (lean - self.lean))
        self.quick = self.quick + (self.dt / 0.08) * (sole - self.quick)
        if np.any(np.abs(asked) > 1e-3):
            self.wait = False
        if self.on and (np.abs(self.quick).max() > TIP or abs(lean) > 25.0):
            self.wait = True
        quiet = quiet and not self.wait and np.abs(self.sole).max() < (LEVEL if not self.on else LEVEL + 2.0)
        if self.on and self.t > GLIDE_S + 0.8:
            self.settled = self.lean if self.settled is None else self.settled
            quiet = quiet and abs(self.lean - self.settled) < CREEP
        self.calm = self.calm + self.dt if quiet else 0.0
        if not quiet:
            self.on = False
            return action
        if not self.on:
            if self.calm < CALM_S:
                return action
            self.off[:], self.err[:] = 0.0, 0.0
            self.settled, self.quick = None, self.sole.copy()
            self.on, self.t, self.start = True, 0.0, obs[83:97][LEGS].astype(np.float64).copy()  # where the motors are aimed now
        self.t += self.dt
        f = 0.5 - 0.5 * np.cos(np.pi * min(self.t / GLIDE_S, 1.0))
        e = obs[83:97][LEGS] - (obs[13:27][LEGS] + self.default[LEGS])  # where each motor is aimed, less where the joint is
        e = np.stack([e[:5], e[5:] * MIRROR])
        self.err += (self.dt / 0.4) * (e - self.err)
        if f >= 1.0:
            apart = 0.5 * (self.err[0] - self.err[1])  # one leg against the other
            give = np.stack([apart, -apart])
            give[:, 0], give[:, 1] = 0.0, 0.5 * (self.err[0, 1] + self.err[1, 1])  # the hips' roll: both pressing out, or both in
            self.off = np.clip(self.off - YIELD * self.dt * give, -YIELD_MAX, YIELD_MAX)
        pose = self.start + f * (self.easy - self.start) + np.r_[self.off[0], self.off[1] * MIRROR]
        out = action.copy()
        out[LEGS] = np.clip((pose - self.default[LEGS]) / self.scale, -1.0, 1.0)
        return out
