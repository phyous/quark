"""Predict the nearest approach using only delivered joint and attitude histories."""

import numpy as np

from quark.mind import foot_range

CAP_MS = 400
NEAR_MS = 160
PIVOT = 72
SHAPES = ((80, 64), (64, 32), (32, 5))


class Forecast:
    def __init__(self, values):
        shape = {"center": (80,), "scale": (80,)}
        for i, (a, b) in enumerate(SHAPES):
            shape[f"w{i}"] = (a, b)
            shape[f"b{i}"] = (b,)
        if set(values) != set(shape):
            raise ValueError("Incomplete forecast")
        self.params = {}
        for k, v in values.items():
            x = np.array(v, dtype=float, copy=True)
            if (
                x.shape != shape[k]
                or not np.isfinite(x).all()
                or (k == "scale" and (x <= 0).any())
            ):
                raise ValueError("Invalid parameters")
            x.setflags(write=False)
            self.params[k] = x

    def predict(self, gap, state):
        gap = np.asarray(gap, dtype=float)
        state = np.asarray(state, dtype=float)
        if (
            gap.ndim != 2
            or gap.shape[1] != 2
            or state.shape != (len(gap), 80)
            or not np.isfinite(gap).all()
            or not np.isfinite(state).all()
        ):
            raise ValueError("Invalid contact query")
        p = self.params
        h = np.clip((state - p["center"]) / p["scale"], -5, 5)
        for i in range(len(SHAPES)):
            h = h @ p[f"w{i}"] + p[f"b{i}"]
            if i < len(SHAPES) - 1:
                h = np.maximum(h, 0.0)
        if not np.isfinite(h).all():
            raise ValueError("Invalid prediction")
        estimate = gap + 0.02 * h[:, :2]
        ms = CAP_MS * np.clip(h[:, 2], 0, 1)
        near = 1 / (1 + np.exp(-np.clip(h[:, 3], -40, 40)))
        return estimate, ms, near, h[:, 4] >= 0

    def at(self, observations, origin):
        # No future trajectory, simulator label or predicted action is accepted.
        if not PIVOT + 2 <= len(observations) <= 250:
            raise ValueError("Unexpected decision tick")
        dist, x = foot_range.signals(observations, origin)
        gap, ms, near, left = self.predict(dist[-1:], x[-1:])
        return {
            "tick": len(x) - 1,
            "estimate": gap[0].tolist(),
            "ms": float(ms[0]),
            "near": float(near[0]),
            "foot": "left" if left[0] else "right",
        }


def response(prediction):
    p = prediction["near"]
    if not 0 <= p <= 1:
        raise ValueError("Invalid forecast")
    return "firm" if p >= 0.5 else "hold"
