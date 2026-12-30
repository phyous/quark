"""Choose a ball approach from matched trials and learn from prior observed rolls."""

import numpy as np

from quark.mind.nudge import ACTIONS


class Rolling:
    """Different sessions never share feedback. No simulator or label access."""

    def __init__(self, table, options, adaptive):
        self.starts = np.asarray(table["starts"])
        self.outcomes = np.asarray(table["outcomes"])
        self.penalties = np.asarray(table["penalties"])
        self.band, self.sigma, self.carry, self.risk = options
        self.adaptive = adaptive
        self.feedback = []
        self.last = None
        n = len(self.starts)
        if (
            self.starts.shape != (n, 2)
            or self.outcomes.shape != (n, len(ACTIONS), 2)
            or self.penalties.shape != (n, len(ACTIONS))
            or n == 0
            or not np.isfinite(options).all()
            or not all(
                np.isfinite(v).all()
                for v in (self.starts, self.outcomes, self.penalties)
            )
            or not (
                self.band > 0
                and self.sigma > 0
                and 0 <= self.carry <= 1
                and self.risk >= 0
            )
        ):
            raise ValueError("Malformed practice data")

    def choose(self, origin, destination):
        origin = np.array(origin, dtype=float)
        if np.shape(destination) != (2,):
            raise ValueError("Need a planar destination")
        goal = np.asarray(destination, dtype=float) - origin
        if (
            origin.shape != (2,)
            or goal.shape != (2,)
            or not np.isfinite([origin, goal]).all()
        ):
            raise ValueError("Need a measured ball and a destination")
        # A neighborhood consists of entire paired experiments. Preserve each
        # experiment's correlations between actions when incorporating feedback.
        log = -0.5 * np.sum(((self.starts - origin) / self.band) ** 2, axis=1)
        predictions = self.outcomes.copy()
        for j, (p, a, obs) in enumerate(reversed(self.feedback)):
            reliability = np.exp(-0.5 * np.sum(((p - origin) / 0.013) ** 2)) * 0.76**j
            discrepancy = obs - self.outcomes[:, a]
            log -= (
                0.5
                * reliability
                * np.minimum(np.sum((discrepancy / self.sigma) ** 2, axis=1), 9)
            )
            # A local correction is strongest for the same approach. Spread
            # the remaining evidence through the weights of related trials.
            proximity = np.exp(
                -0.5
                * np.sum(
                    ((np.asarray(ACTIONS) - ACTIONS[a]) / [0.022, 0.018, 1]) ** 2,
                    axis=1,
                )
            )
            w = self.carry * reliability * proximity
            predictions += (obs - predictions[:, a])[:, None, :] * w[None, :, None]
        weights = np.exp(log - log.max())
        weights /= weights.sum()
        distance = np.linalg.norm(predictions - goal, axis=2)
        # Reward a likely hit, but charge for dangerous or wild approaches.
        loss = (
            distance.clip(max=0.75)
            - 0.10 * np.exp(-0.5 * (distance / 0.09) ** 2)
            + self.risk * self.penalties
        )
        costs = weights @ loss
        if not np.isfinite(costs).all():
            raise ValueError("Nonfinite approach cost")
        selected = int(np.argmin(costs))
        self.last = {
            "index": selected,
            "origin": origin.tolist(),
            "cost": costs.tolist(),
            "prediction": (weights @ predictions[:, selected]).tolist(),
            "prior": len(self.feedback),
        }
        return ACTIONS[selected]

    def observe(self, endpoint):
        if self.last is None:
            raise ValueError("No completed approach")
        p = np.asarray(self.last["origin"])
        if np.shape(endpoint) != (2,):
            raise ValueError("Invalid ball outcome")
        delta = np.asarray(endpoint, dtype=float) - p
        if delta.shape != (2,) or not np.isfinite(delta).all():
            raise ValueError("Invalid ball outcome")
        if self.adaptive:
            self.feedback.append((p, self.last["index"], delta))
            self.feedback = self.feedback[-4:]
        self.last = None
