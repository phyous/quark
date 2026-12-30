"""Learn which motions to avoid across possible foot shapes and adapt to past rolls."""

import numpy as np

from quark.mind.placement import Placement
from quark.mind.sidestep import COUNT


class GuardedRoll:
    def __init__(self, model, options, *, screen=True, learn=True):
        self.x = np.array(model["starts"], dtype=float)
        self.y = np.array(model["outcomes"], dtype=float)
        self.cost = np.array(model["cost"], dtype=float)
        self.block = np.array(model["block"])
        n = len(self.x)
        if (
            not n
            or self.x.shape != (n, 2)
            or self.y.shape != (n, COUNT, 2)
            or self.cost.shape != (n, COUNT)
            or self.block.shape != self.cost.shape
            or self.block.dtype != bool
            or np.shape(options) != (3,)
            or not all(
                np.isfinite(v).all() for v in (self.x, self.y, self.cost, options)
            )
            or min(options) <= 0
            or (self.cost < 0).any()
        ):
            raise ValueError("Invalid calibration")
        self.width, self.noise, self.bonus = options
        self.screen = screen
        self.learn = learn
        self.history = []
        self.pending = None

    def choose(self, observed, destination):
        if self.pending is not None:
            raise ValueError("Missing outcome")
        origin = Placement.point(observed)
        goal = Placement.point(destination) - origin
        # Even a single pinch in practice removes the step for this side.
        # Opposite-side evidence cannot dilute the exclusion.
        same = (self.x[:, 1] >= 0) == (origin[1] >= 0)
        if not np.any(same):
            raise ValueError("Uncalibrated side")
        forbidden = self.block[same].any(axis=0)
        if self.screen and forbidden.all():
            raise ValueError("No eligible approach")
        logp = -0.5 * np.sum(((self.x[same] - origin) / self.width) ** 2, axis=1)
        base = self.y[same]
        prediction = base.copy()
        for point, action, delta in self.history:
            if (point[1] >= 0) != (origin[1] >= 0):
                continue
            confidence = np.exp(-0.5 * np.sum(((point - origin) / 0.01) ** 2))
            error = (base[:, action] - delta) / self.noise
            logp -= 0.5 * confidence * np.minimum(np.sum(error**2, axis=1), 12.0)
            prediction[:, action] += 0.93 * confidence * (delta - prediction[:, action])
        weight = np.exp(logp - logp.max())
        weight /= weight.sum()
        gap = np.linalg.norm(prediction - goal, axis=2)
        loss = (
            np.minimum(gap, 0.6)
            - self.bonus * np.exp(-0.5 * (gap / 0.085) ** 2)
            + self.cost[same]
        )
        expected = weight @ loss
        if not np.isfinite(expected).all():
            raise ValueError("Invalid loss")
        if self.screen:
            expected[forbidden] = np.inf
        index = int(np.argmin(expected))
        self.pending = origin, index
        return index

    def observe(self, observed):
        if self.pending is None:
            raise ValueError("No pending motion")
        origin, index = self.pending
        delta = Placement.point(observed) - origin
        if self.learn:
            self.history.append((origin, index, delta))
            self.history = self.history[-4:]
        self.pending = None
