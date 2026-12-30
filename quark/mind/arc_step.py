"""A single, interruptible roll with a measured lead and up to two follow-through requests."""

import numpy as np

from quark.mind.nudge import ACTIONS, ZERO, Nudge
from quark.mind.stride_choice import FINISH, LEAD, OPEN

# Velocity toward the forward and lateral axes, then yaw rate.
# Lateral and yaw requests are signed relative to the observed ball side.
# Duration is in 20 ms ticks after the 440 ms common lead.
ARCS = (
    (14, (0.045, 0.043, 0.00), (0.067, 0.030, -0.20)),
    (18, (0.048, 0.050, 0.00), (0.070, 0.025, 0.00)),
    (24, (0.050, 0.056, 0.05), (0.072, 0.015, -0.12)),
    (20, (0.046, 0.062, 0.16), (0.064, 0.030, -0.10)),
    (22, (0.051, 0.052, 0.22), (0.060, 0.042, 0.14)),
    (26, (0.046, 0.048, 0.25), (0.065, 0.015, 0.10)),
    (14, (0.052, 0.042, -0.22), (0.063, 0.022, -0.18)),
    (21, (0.055, 0.048, -0.25), (0.054, 0.020, 0.00)),
    (16, (0.043, 0.024, 0.00), (0.067, 0.040, 0.18)),
    (15, (0.042, 0.030, -0.10), (0.068, 0.040, 0.00)),
    (18, (0.043, 0.030, 0.12), (0.070, 0.058, 0.00)),
    (14, (0.040, 0.014, -0.13), (0.061, 0.030, -0.18)),
    (17, (0.042, 0.010, 0.00), (0.045, 0.000, 0.00)),
    (16, (0.044, 0.002, -0.26), (0.040, 0.026, -0.10)),
    (18, (0.042, -0.010, -0.18), (0.050, 0.005, 0.05)),
    (13, (0.052, 0.010, 0.00), (0.035, 0.015, 0.00)),
    (18, (0.061, 0.040, 0.00), (0.042, 0.015, -0.05)),
    (16, (0.065, 0.050, 0.14), (0.043, 0.035, -0.12)),
    (20, (0.062, 0.048, -0.16), (0.034, 0.028, 0.00)),
    (12, (0.061, 0.032, -0.19), (0.045, 0.034, -0.17)),
    (14, (0.046, 0.054, 0.27), (0.064, 0.065, 0.10)),
    (16, (0.049, 0.060, -0.20), (0.072, 0.064, -0.08)),
    (20, (0.048, 0.045, 0.30), (0.072, 0.048, 0.25)),
    (20, (0.043, 0.047, -0.30), (0.070, 0.034, -0.25)),
)
OLD = len(FINISH)
SIZE = OLD + len(ARCS)


def motion(index, elapsed, side):
    if (
        type(index) is not int
        or not 0 <= index < SIZE
        or side not in (-1, 1)
        or elapsed < 0
    ):
        raise ValueError("Unknown movement")
    if index < OLD:
        vx, vy, yaw = FINISH[index]
    else:
        length, first, second = ARCS[index - OLD]
        vx, vy, yaw = first if elapsed < length else second
    return vx, side * vy, side * yaw


class ArcStep:
    """Choose on the first stride only. Snapshot history ends before that command."""

    def __init__(self, choose, sense):
        self.gate = Nudge(self.start)
        self.choose = choose
        self.sense = sense
        self.side = None
        self.index = None
        self.readings = []
        self.count = 0

    def start(self, point, target):
        self.side = 1 if point[1] >= 0 else -1
        return ACTIONS[0]

    def step(self, tick, target, seen):
        if self.gate.step(tick, target, seen) == ZERO:
            return ZERO
        self.gate.stopped = True
        if self.count <= LEAD:
            x = np.asarray(self.sense(), dtype=float)
            if x.shape != (107,) or not np.isfinite(x).all():
                raise ValueError("Invalid stride observation")
            self.readings.append(x.tolist())
        if self.count == LEAD:
            self.index = self.choose(
                self.gate.origin.copy(), target, np.array(self.readings)
            )
        if self.count < LEAD:
            cmd = OPEN[0], self.side * OPEN[1], self.side * OPEN[2]
        else:
            cmd = motion(self.index, self.count - LEAD, self.side)
        self.count += 1
        self.gate.stopped = False
        return cmd
