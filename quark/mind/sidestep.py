"""A slower lateral approach whose direction comes from the measured ball."""

from quark.mind.nudge import ACTIONS, ZERO, Nudge

# Forward, sideways toward the ball, yaw toward it. Each choice changes once,
# after 440 ms. Keep the five slowest previous approaches unchanged as controls.
STEPS = (
    ((0.055, 0.055, 0.0), (0.065, 0.055, 0.0)),
    ((0.05, 0.035, 0.0), (0.055, 0.035, 0.0)),
    ((0.05, 0.045, 0.0), (0.055, 0.045, 0.0)),
    ((0.05, 0.055, 0.0), (0.05, 0.055, 0.0)),
    ((0.055, 0.045, 0.0), (0.066, 0.045, 0.0)),
    ((0.06, 0.035, 0.0), (0.068, 0.035, 0.0)),
    ((0.055, 0.055, 0.0), (0.06, 0.035, 0.0)),
    ((0.05, 0.045, 0.0), (0.065, 0.055, 0.0)),
    ((0.055, 0.04, 0.12), (0.06, 0.034, 0.12)),
    ((0.055, 0.045, -0.12), (0.06, 0.045, -0.12)),
    ((0.05, 0.02, 0.0), (0.052, 0.02, 0.0)),
    ((0.047, 0.0, 0.0), (0.047, 0.0, 0.0)),
)
BASE = 5
COUNT = BASE + len(STEPS)


def motion(i, side, count):
    if type(i) is not int or not 0 <= i < COUNT or side not in (-1, 1):
        raise ValueError("Unknown step")
    if i < BASE:
        return ACTIONS[i]
    vx, vy, yaw = STEPS[i - BASE][int(count >= 22)]
    return vx, side * vy, side * yaw


class Sidestep:
    def __init__(self, select):
        self.select = select
        self.gate = Nudge(self.choose)
        self.count = 0
        self.index = None
        self.side = None

    def choose(self, origin, target):
        self.side = 1 if origin[1] >= 0 else -1
        index = self.select(origin, target)
        motion(index, self.side, 0)
        self.index = index
        return ACTIONS[0]

    def step(self, tick, goal, seen):
        if self.gate.step(tick, goal, seen) == ZERO:
            return ZERO
        cmd = motion(self.index, self.side, self.count)
        self.count += 1
        return cmd
