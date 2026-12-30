"""A single bounded approach toward a ball with a visual stop and no retry."""

import numpy as np

ACTIONS = tuple(
    (v, y, 0.0)
    for v in (0.059, 0.079, 0.10, 0.12)
    for y in (-0.025, -0.012, 0.0, 0.012, 0.025)
)
ZERO = (0.0, 0.0, 0.0)


class Nudge:
    def __init__(self, choose, deadline=142):
        self.choose = choose
        self.deadline = deadline
        self.origin = None
        self.history = []
        self.stopped = False
        self.action = None
        self.target = None
        self.last = None
        self.finish = None
        self.clock = -1

    def step(self, tick, target, seen):
        if type(tick) is not int or tick != self.clock + 1:
            self.stopped = True
            return ZERO
        self.clock = tick
        if seen is not None:
            try:
                seen = np.asarray(seen, dtype=float)
            except (TypeError, ValueError, OverflowError):
                self.stopped = True
                return ZERO
            if seen.shape != (2,) or not np.isfinite(seen).all():
                self.stopped = True
            else:
                self.history.append(seen.copy())
                self.last = tick
        if tick >= self.deadline or self.action is not None and target != self.target:
            self.stopped = True
        if target is None or self.stopped:
            return ZERO
        if self.last is None or tick - self.last > 8 or len(self.history) < 4:
            self.stopped = True
            return ZERO
        if self.action is None:
            self.origin = np.median(self.history[-8:], axis=0)
            self.target = target
            # A failed selector must not leave a reusable motion request.
            self.stopped = True
            proposal = self.choose(self.origin.copy(), target)
            if type(proposal) is not tuple or proposal not in ACTIONS:
                raise ValueError("Unknown approach")
            self.action = ACTIONS[ACTIONS.index(proposal)]
            self.stopped = False
        if np.linalg.norm(self.history[-1] - self.origin) > 0.015:
            self.stopped = True
            self.finish = tick
            return ZERO
        return self.action
