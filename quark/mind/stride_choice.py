"""Try a measured first stride before committing to a way to roll the ball."""

import numpy as np

from quark.mind.nudge import ACTIONS, ZERO, Nudge

LEAD = 22
# Use the same cautious start for every possible continuation. Sideways and
# angular rates are relative to the side the ball was observed on.
OPEN = (0.050, 0.020, 0.0)
FINISH = (
    (0.047, 0.000, 0.0),
    (0.055, 0.000, 0.0),
    (0.060, -0.018, 0.0),
    (0.052, 0.020, 0.0),
    (0.061, 0.020, 0.0),
    (0.056, 0.035, 0.0),
    (0.063, 0.045, 0.0),
    (0.054, 0.055, 0.0),
    (0.055, 0.040, -0.15),
    (0.058, 0.035, 0.15),
    (0.052, 0.010, -0.15),
    (0.055, 0.010, 0.15),
)


class Stride:
    """Exactly one decision while underway. Loss of permission latches a stop."""

    def __init__(self, select, sense):
        self.gate = Nudge(self.start)
        self.sense = sense
        self.select = select
        self.count = 0
        self.index = self.side = self.snapshot = None

    def start(self, origin, name):
        self.side = 1 if origin[1] >= 0 else -1
        return ACTIONS[0]

    def step(self, tick, goal, seen):
        if self.gate.step(tick, goal, seen) == ZERO:
            return ZERO
        if self.count == LEAD:
            self.gate.stopped = True
            reading = np.asarray(self.sense(), dtype=float)
            if reading.shape != (107,) or not np.isfinite(reading).all():
                raise ValueError("Invalid first stride reading")
            self.snapshot = reading.tolist()
            i = self.select(self.gate.origin.copy(), goal, reading.copy())
            if type(i) is not int or not 0 <= i < len(FINISH):
                raise ValueError("Invalid continuation")
            self.index = i
            self.gate.stopped = False
        vx, vy, yaw = OPEN if self.index is None else FINISH[self.index]
        self.count += 1
        return vx, self.side * vy, self.side * yaw
