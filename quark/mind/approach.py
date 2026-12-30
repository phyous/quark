"""Vary the angle of approach, keeping the one-shot stop latch."""

from quark.mind.nudge import ACTIONS, ZERO, Nudge

# Each entry is a pair of constant body-frame velocity requests.
# Change direction after 0.44 seconds. Preserve the original commands too.
FIXED = tuple((v, v) for v in ACTIONS)
CURVES = tuple(
    ((initial, sign * across, sign * yaw), (final, sign * side, sign * turn))
    for initial, across, yaw, final, side, turn in (
        (0.055, 0.055, 0.0, 0.065, 0.055, 0.0),
        (0.070, 0.070, 0.0, 0.09, 0.055, 0.0),
        (0.061, 0.03, 0.38, 0.06, 0.012, 0.19),
        (0.055, 0.055, 0.26, 0.08, -0.015, 0.21),
        (0.061, -0.032, 0.40, 0.09, 0.05, 0.20),
        (0.08, 0.005, 0.50, 0.07, 0.03, 0.42),
    )
    for sign in (-1, 1)
)
ALL = FIXED + CURVES


class Approach:
    def __init__(self, select):
        self.select = select
        self.index = None
        self.count = 0
        self.gate = Nudge(self.choose)

    def choose(self, origin, goal):
        i = self.select(origin, goal)
        if type(i) is not int or i < 0 or i >= len(ALL):
            raise ValueError("Bad approach index")
        self.index = i
        # Only use the existing gate for its validated motion permission.
        return ACTIONS[0]

    def step(self, tick, goal, seen):
        if self.gate.step(tick, goal, seen) == ZERO:
            return ZERO
        cmd = ALL[self.index][int(self.count >= 22)]
        self.count += 1
        return cmd
