"""Keeping to the speed that was asked: what a cruise control does, for legs.

The walking policy is told a speed and does its best; asked for little it may not start at all, and asked for a lot it falls
short. The robot can feel both: its gyro says how fast it turns, and the foot on the floor how fast the trunk moves (metal-mjx
duck/env.py ``_sense_balance``). So: compare what was asked with what is felt, and ask the legs for more, or less, until they
agree. Nothing here reads the simulator; both figures come out of the policy's own observation, sensor noise and all.

start   from a standstill it asks firmly at first (``KICK``), so that the legs get going, and then eases off
keep    the difference, added up over time, is added to what the legs are told (``GAIN`` per second), within what they were trained on
stop    asked to stand, they are told to stand at once, and all of this is forgotten
"""

from __future__ import annotations

import numpy as np

TAU = 0.45  # s: the sway of a stride (0.56 s) is not a change of speed
GAIN = np.array([1.6, 1.0, 1.6])  # ahead, sideways, turning: per second
KICK = np.array([0.10, 0.08, 0.9])  # m/s, m/s, rad/s: what gets the legs going from a stand
SOFT = 1.5  # but never more than this many times what was asked: a full kick made a gentle turn run 47 degrees ahead of itself
SMALL = np.array([0.01, 0.01, 0.03])


class Pace:
    def __init__(self, lo: np.ndarray, hi: np.ndarray, dt: float):
        self.lo, self.hi, self.dt = lo[:3], hi[:3], dt
        self.reset()

    def reset(self) -> None:
        self.more, self.felt, self.before = np.zeros(3), np.zeros(3), np.zeros(3)

    def adjust(self, asked: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """``asked`` ahead, sideways, turning; ``obs`` the policy's last observation (107 numbers: with the sense of balance)."""
        felt = np.array([obs[104], obs[105], obs[2]])
        self.felt += (self.dt / TAU) * (felt - self.felt)
        go = np.abs(asked) > SMALL
        if not go.any():
            self.more[:] = 0.0
            self.before = np.zeros(3)
            return np.zeros(3)
        standing = not (np.abs(self.before) > SMALL).any()
        for k in range(3):
            if not go[k]:  # not asked for: correct a drift, but never by much
                self.more[k] = np.clip(self.more[k] - 0.5 * GAIN[k] * self.felt[k] * self.dt, -0.25 * KICK[k], 0.25 * KICK[k])
                continue
            if self.before[k] * asked[k] <= 0:  # a new direction
                self.more[k] = np.sign(asked[k]) * max(0.0, min(KICK[k], SOFT * abs(asked[k])) - abs(asked[k])) if standing and k == int(np.argmax(np.abs(asked) / KICK)) else 0.0
            self.more[k] += GAIN[k] * (asked[k] - self.felt[k]) * self.dt
            self.more[k] = np.clip(self.more[k], self.lo[k] - asked[k], self.hi[k] - asked[k])
        self.before = asked.copy()
        out = np.clip(asked + self.more, self.lo, self.hi)
        # it may ask for more or for less, never for the opposite
        return np.where(go & (out * asked <= 0), 0.2 * asked, out)
