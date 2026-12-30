"""Choose a settling response using the current proprioceptive observation."""

import numpy as np

from quark.mind.settling import MODES


def features(x, side, kind):
    x = np.asarray(x, dtype=float)
    if side not in (-1, 1) or x.shape != (107,) or not np.isfinite(x).all():
        raise ValueError("Invalid leg reading")
    if kind not in ("phase", "legs", "body"):
        raise ValueError("Unknown feature set")
    # Put the ball-side leg first, reflecting the hip axes of the right leg.
    legs = (0, 9) if side == 1 else (9, 0)
    phase = [side, *x[99:101], *x[97:99][::side]]
    if kind == "phase":
        return np.array(phase)
    values = [*phase, x[6], side * x[7], side * x[8]]
    for offset in legs:
        mirror = [-1, -1, -1, 1, 1] if offset else np.ones(5)
        for block in (13, 27, 41):
            values.extend(x[block + offset : block + offset + 5] * mirror)
    if kind == "body":
        values.extend(
            [
                side * x[0],
                x[1],
                side * x[2],
                x[101],
                side * x[102],
                x[103],
                x[104],
                side * x[105],
                x[106],
            ]
        )
    return np.array(values)


class PhaseStop:
    """The table is frozen until the next fit. A decision has no future inputs."""

    def __init__(self, data):
        self.kind = data["kind"]
        self.width = float(data["width"])
        self.margin = float(data["margin"])
        self.center = np.array(data["center"], dtype=float)
        self.scale = np.array(data["scale"], dtype=float)
        self.points = np.array(data["points"], dtype=float)
        self.loss = np.array(data["loss"], dtype=float)
        self.anchor = MODES.index(data["anchor"])
        dim = len(features(np.zeros(107), 1, self.kind))
        if (
            tuple(data["modes"]) != MODES
            or self.center.shape != (dim,)
            or self.scale.shape != (dim,)
            or self.points.ndim != 2
            or self.points.shape[1] != dim
            or len(self.points) == 0
            or self.loss.shape != (len(self.points), len(MODES))
            or not all(
                np.isfinite(v).all()
                for v in (
                    self.center,
                    self.scale,
                    self.points,
                    self.loss,
                    self.width,
                    self.margin,
                )
            )
            or (self.scale < 0.002).any()
            or not 0.01 <= self.width <= 5
            or self.margin < 0
        ):
            raise ValueError("Malformed brake fit")

    def __call__(self, x, side):
        z = np.clip((features(x, side, self.kind) - self.center) / self.scale, -5, 5)
        dist = np.mean((self.points - z) ** 2, axis=1)
        w = np.exp((dist.min() - dist) * (0.5 / self.width**2))
        cost = (w / w.sum()) @ self.loss
        if not np.isfinite(cost).all():
            raise ValueError("Nonfinite predictions")
        best = int(np.argmin(cost))
        return MODES[
            best if cost[best] + self.margin < cost[self.anchor] else self.anchor
        ]
