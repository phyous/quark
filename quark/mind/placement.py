"""Choose an approach using a distribution over paired physical experiments."""

import numpy as np

from quark.mind.approach import ALL, FIXED


class Placement:
    def __init__(self, table, params, *, expanded=True, learn=True):
        self.starts = np.asarray(table["starts"])
        self.width, self.noise, self.hit_weight, self.penalty = params
        count = len(ALL if expanded else FIXED)
        self.rolls = np.asarray(table["outcomes"])[:, :count]
        self.cost = np.asarray(table["penalties"])[:, :count]
        n = len(self.starts)
        if (
            not n
            or self.starts.shape != (n, 2)
            or self.rolls.shape != (n, count, 2)
            or self.cost.shape != (n, count)
            or not all(
                np.isfinite(v).all()
                for v in (self.starts, self.rolls, self.cost, params)
            )
            or min(params) <= 0
        ):
            raise ValueError("Invalid calibration table")
        self.history = []
        self.pending = None
        self.learn = learn

    @staticmethod
    def point(x):
        a = np.array(x, dtype=float)
        if a.shape != (2,) or not np.isfinite(a).all():
            raise ValueError("Expected a planar observation")
        return a

    def choose(self, observed, destination):
        if self.pending is not None:
            raise ValueError("Unfinished observation")
        origin = self.point(observed)
        goal = self.point(destination) - origin
        # Past action outcomes are evidence for particular practice conditions.
        logp = -0.5 * np.sum(((self.starts - origin) / self.width) ** 2, axis=1)
        y = self.rolls.copy()
        for x, action, change in self.history:
            proximity = np.exp(-0.5 * np.sum(((x - origin) / 0.010) ** 2))
            error = self.rolls[:, action] - change
            logp -= (
                0.5
                * proximity
                * np.minimum(np.sum((error / self.noise) ** 2, axis=1), 12)
            )
            # For actions already attempted, trust the most recent local
            # measurements more than outcomes in the original practice set.
            y[:, action] += 0.93 * proximity * (change - y[:, action])
        w = np.exp(logp - logp.max())
        w /= w.sum()
        gap = np.linalg.norm(y - goal, axis=2)
        losses = (
            np.minimum(gap, 0.6)
            - self.hit_weight * np.exp(-0.5 * (gap / 0.085) ** 2)
            + self.penalty * self.cost
        )
        cost = w @ losses
        if not np.isfinite(cost).all():
            raise ValueError("Invalid decision")
        a = int(np.argmin(cost))
        self.pending = (origin, a)
        return a

    def observe(self, observed):
        if self.pending is None:
            raise ValueError("No recent approach")
        origin, a = self.pending
        change = self.point(observed) - origin
        if self.learn:
            self.history.append((origin, a, change))
            self.history = self.history[-4:]
        self.pending = None
