"""Learn a few static reference points during one walk from delayed tag readings."""

import math
from collections import deque

import numpy as np


class LocalLandmarks:
    """Estimate translations in the starting odometry frame. No surveyed coordinates.

    Call update once per authorized control tick. On any interruption call reset
    instead. Only confirmed reference points live across a pause. Start another
    instance for the next walk or if the origin or room changes.
    """

    def __init__(self, labels, *, dt=0.02, max_age=25):
        if dt <= 0 or not math.isfinite(dt) or max_age < 1:
            raise ValueError("Invalid observation clock")
        self.labels = frozenset(labels)
        self.dt = dt
        self.max_age = max_age
        self.marks = {}
        self.reset()

    def reset(self):
        self.history = {}
        self.pending = {
            name: deque(maxlen=5) for name in self.labels if name not in self.marks
        }
        self.last = -1

    def _point(self, p, t):
        x, y, yaw = self.history[t]
        u, v = p.eye
        c, s = math.cos(yaw), math.sin(yaw)
        a = yaw + p.bearing
        return np.array(
            [
                x + c * u - s * v + p.distance * math.cos(a),
                y + s * u + c * v + p.distance * math.sin(a),
            ]
        )

    def update(self, k, pose, packets):
        if np.shape(pose) != (3,) or not np.isfinite(pose).all():
            raise ValueError("Invalid odometry")
        self.history[k] = np.array(pose, dtype=float)
        for t in list(self.history):
            if k - t > self.max_age:
                del self.history[t]
        observations = {}
        for p in packets:
            if (
                p.id not in self.labels
                or p.distance is None
                or not 0.25 <= p.distance <= 2.0
                or np.shape(p.eye) != (2,)
                or not np.isfinite([p.t, p.bearing, *p.eye]).all()
            ):
                continue
            t = round(p.t / self.dt)
            if (
                t <= self.last
                or t > k
                or t not in self.history
                or abs(p.t - t * self.dt) > 1e-7
            ):
                continue
            observations.setdefault(t, {}).setdefault(p.id, self._point(p, t))
        if not observations:
            return np.zeros(2)
        self.last = max(observations)
        differences = []
        for name, point in observations[self.last].items():
            if name in self.marks:
                err = self.marks[name] - point
                if np.linalg.norm(err) <= 0.12:
                    differences.append(err)
                continue
            # Count frames, never repeated decodes from one exposure.
            buf = self.pending[name]
            buf.append(point)
            if len(buf) == buf.maxlen:
                center = np.median(buf, axis=0)
                if (
                    np.count_nonzero(
                        np.linalg.norm(np.array(buf) - center, axis=1) <= 0.05
                    )
                    >= 4
                ):
                    self.marks[name] = center
                    del self.pending[name]
        if not differences:
            return np.zeros(2)
        # On disagreement keep odometry. A moved mark must not outweigh
        # a second landmark still in place.
        if any(np.linalg.norm(d - differences[0]) > 0.075 for d in differences[1:]):
            return np.zeros(2)
        delta = 0.20 * np.median(differences, axis=0)
        delta *= min(1.0, 0.012 / max(1e-12, np.linalg.norm(delta)))
        for t, past in self.history.items():
            if t >= self.last:
                past[:2] += delta
        return delta
