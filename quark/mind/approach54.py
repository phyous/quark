"""A single learned adjustment after the common stride. Bounded simulation commands only."""

import numpy as np

from quark.mind import pass_launch
from quark.mind.nudge import ZERO
from quark.mind.stride_choice import LEAD

OPTIONS = ("original", "ease", "reach", "wide")


def adjust(name, elapsed, side, cmd):
    if (
        name not in OPTIONS
        or type(elapsed) is not int
        or elapsed < 0
        or side not in (-1, 1)
    ):
        raise ValueError("Unknown stride")
    v = np.asarray(cmd, dtype=float)
    if (
        v.shape != (3,)
        or not np.isfinite(v).all()
        or np.any(np.abs(v) > [0.13, 0.1, 0.55])
    ):
        raise ValueError("Invalid command")
    if not np.any(v):
        return ZERO
    vx, vy, yaw = v
    if name == "ease":
        vx *= 0.78
    elif name == "reach":
        vx += 0.024 if elapsed < 15 else -0.006
    elif name == "wide":
        if elapsed < 16:
            vy += side * 0.024
            vx += 0.012
        else:
            yaw -= side * 0.12
    out = (float(vx), float(vy), float(yaw))
    if np.any(np.abs(out) > [0.13, 0.10, 0.55]):
        raise ValueError("Adjustment outside calibration")
    return out


class Approach(pass_launch.Launch):
    """Only the delivered point, permitted gate, elapsed time and sensor prefix reach the selector."""

    def __init__(self, driver, grant, wait, select):
        super().__init__(driver, grant, wait)
        self.select = select
        self.plan = None

    def step(self, tick, target, seen):
        cmd = super().step(tick, target, seen)
        if not any(cmd) or tick < self.start + LEAD:
            return cmd
        # A failed selection leaves the request permanently closed.
        self.valid = False
        if tick == self.start + LEAD:
            arc = self.driver.arc
            if (
                self.plan is not None
                or self.index is None
                or len(arc.readings) != LEAD + 1
            ):
                raise ValueError("Unexpected decision")
            self.plan = self.select(
                arc.gate.origin.copy(),
                np.array(self.driver.req["gate"]),
                self.start - self.grant,
                self.index,
                np.array(arc.readings),
            )
        out = adjust(self.plan, tick - self.start - LEAD, self.side, cmd)
        self.valid = True
        return out
