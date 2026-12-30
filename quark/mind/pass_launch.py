"""Bound one pending request to a launch time. A withdrawal is terminal."""

import numpy as np

from quark.mind.nudge import ZERO


class Launch:
    def __init__(self, driver, grant, wait):
        if (
            type(grant) is not int
            or grant < 0
            or type(wait) is not int
            or not 0 <= wait <= 28
        ):
            raise ValueError("Invalid launch time")
        self.driver = driver
        self.grant = grant
        self.start = grant + wait
        self.last = -1
        self.valid = True
        self.history = []
        self.point = None
        self.seen_at = None

    @property
    def side(self):
        return self.driver.side

    @property
    def index(self):
        return self.driver.index

    def step(self, tick, target, seen):
        if not self.valid:
            return ZERO
        self.valid = False
        if type(tick) is not int or tick != self.last + 1:
            return ZERO
        self.last = tick
        if (tick < self.grant and target is not None) or (
            tick >= self.grant and target != "gate"
        ):
            return ZERO
        if seen is not None:
            try:
                xy = np.array(seen, dtype=float, copy=True)
            except (ValueError, TypeError, OverflowError):
                return ZERO
            if xy.shape != (2,) or not np.isfinite(xy).all():
                return ZERO
            self.history.append(xy)
            self.seen_at = tick
        if self.grant <= tick <= self.start:
            if self.seen_at is None or tick - self.seen_at > 8 or len(self.history) < 8:
                return ZERO
            if tick == self.grant:
                self.point = np.median(self.history[-8:], axis=0)
            if np.linalg.norm(self.history[-1] - self.point) > 0.015:
                return ZERO
        out = self.driver.step(tick, target if tick >= self.start else None, seen)
        self.valid = True
        return out
