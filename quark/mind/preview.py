"""Estimate near-future motion from authorized target packets in capture order."""

import itertools
import math
from collections import deque

import numpy as np


def features(points, age):
    """Use successive slopes and their time spans. Pad short histories with zeros."""
    x = np.zeros((3, 12))
    for i, ((t1, p1), (t0, p0)) in enumerate(itertools.pairwise(points)):
        span = (t1 - t0) * 0.02
        v = (p1 - p0) / span
        v[2] = math.remainder(p1[2] - p0[2], math.tau) / span
        x[:, i * 4 : i * 4 + 4] = v[:, None] * [
            1.0,
            age,
            span - 0.2,
            (t1 - points[0][0]) * 0.02,
        ]
    return x


class Preview:
    """No new points survive an interruption. Ages are measured in 20 ms ticks."""

    def __init__(self, weights=None):
        self.w = None if weights is None else np.array(weights)
        if self.w is not None and (
            self.w.shape != (3, 12, 2) or not np.isfinite(self.w).all()
        ):
            raise ValueError("Bad target model")
        self.points = deque(maxlen=4)
        self.last = -1

    def update(self, now, captured, goal):
        if goal is None:
            self.points.clear()
            # Freshness and authorization are checked upstream on delivery.
            return None
        if (
            np.shape(goal) != (3,)
            or not np.isfinite(goal).all()
            or not 0 <= now - captured <= 24
            or captured < self.last
            or (not self.points and captured <= self.last)
        ):
            raise ValueError("Fresh authorized target required")
        if captured > self.last:
            if self.points:
                t, p = self.points[0]
                span = 0.02 * (captured - t)
                if (
                    span > 0.6
                    or math.dist(goal[:2], p[:2]) > 0.016 + 0.115 * span
                    or abs(math.remainder(goal[2] - p[2], math.tau))
                    > 0.05 + 0.55 * span
                ):
                    self.points.clear()
            self.points.appendleft((captured, np.array(goal, dtype=float)))
            self.last = captured
        elif not np.array_equal(self.points[0][1], goal):
            raise ValueError("Conflicting goal at one timestamp")
        if len(self.points) < 3:
            return None
        age = (now - captured) * 0.02
        x = features(list(self.points), age)
        if self.w is None:
            v = x[:, : 4 * (len(self.points) - 1) : 4].mean(axis=1)
            shift = v * (age + 0.26)
        else:
            shift, v = np.einsum("ij,ijk->ik", x, self.w).T
        for d, xy, yaw in ((shift, 0.075, 0.30), (v, 0.10, 0.45)):
            d[:2] /= max(1.0, math.hypot(*d[:2]) / xy)
            d[2] = np.clip(d[2], -yaw, yaw)
        return shift, v
