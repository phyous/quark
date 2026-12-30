"""Predict the effect of a step from similar first strides, then score a new goal."""

import numpy as np

from quark.mind.phase_stop import features
from quark.mind.placement import Placement
from quark.mind.stride_choice import FINISH

RADIUS = 0.045
APERTURE = 0.24
MARGIN = APERTURE / 2 - RADIUS


def state(observation, side):
    return features(observation, side, "body")


def weights(starts, states, point, reading, scales, options):
    width, gain = options
    positional = np.sum(((starts - point) / width) ** 2, axis=1)
    distance = positional
    if gain:
        response = np.mean(np.minimum(((states - reading) / scales) ** 2, 16.0), axis=1)
        distance = positional + gain * response
    p = np.exp((distance.min() - distance) * 0.5)
    return p / p.sum()


def costs(paths, target, task):
    """Score predicted XY displacements at the controller rate."""
    if task == "mark":
        gap = np.linalg.norm(paths[..., -1, :] - target, axis=-1)
        return np.minimum(gap, 0.6) - 0.30 * np.exp(-0.5 * (gap / 0.085) ** 2)
    if task != "gate":
        raise ValueError("Unknown destination")
    # Require the whole ball to pass a painted transverse line. Favor
    # crossings with clearance and account for a path that curls back.
    x, y = target
    near = np.abs(paths[..., 0] - x) <= RADIUS
    lateral = np.max(np.where(near, np.abs(paths[..., 1] - y), 0.0), axis=-1)
    left = np.maximum(0.0, x + RADIUS - paths[..., -1, 0])
    offset = np.where(near.any(axis=-1), lateral, np.abs(paths[..., -1, 1] - y))
    return (
        left
        + 0.7 * offset
        - 0.30 * ((offset <= MARGIN) & (left == 0) & near.any(axis=-1))
    )


class Atlas:
    def __init__(self, data, paths, options):
        self.options = tuple(options)
        rows = data["rows"]
        self.starts = np.array([r["origin"] for r in rows])
        self.z = np.array(
            [state(r["reading"], 1 if r["origin"][1] > 0 else -1) for r in rows]
        )
        self.paths = np.asarray(paths)
        self.valid = np.array([[m["usable"] for m in r["moves"]] for r in rows])
        blocked = np.array([[m["blocked"] for m in r["moves"]] for r in rows])
        shape = (len(rows), len(FINISH))
        if (
            self.starts.shape != (len(rows), 2)
            or self.paths.shape != (*shape, 251, 2)
            or self.valid.shape != shape
            or blocked.shape != shape
            or blocked.dtype != bool
            or self.valid.dtype != bool
            or len(self.options) != 2
            or not 0.001 <= self.options[0] <= 0.1
            or not 0 <= self.options[1] <= 20
            or not np.isfinite(self.starts).all()
            or not np.isfinite(self.paths).all()
            or np.any(self.paths[:, :, 0] != 0)
        ):
            raise ValueError("Invalid motion table")
        self.allowed = {}
        for s in (1, -1):
            same = self.starts[:, 1] * s > 0
            allowed = np.flatnonzero(~blocked[same].any(axis=0))
            if (
                not same.any()
                or not allowed.size
                or allowed.tolist() != data["allowed"][str(s)]
            ):
                raise ValueError("Bad movement screen")
            self.allowed[s] = allowed

    def choose(self, position, goal, reading, task):
        p = Placement.point(position)
        dest = Placement.point(goal) - p
        if not (
            0.14 <= p[0] <= 0.225
            and 0.055 <= abs(p[1]) <= 0.13
            and 0.09 <= dest[0] <= 0.52
            and abs(dest[1]) <= 0.20
        ):
            raise ValueError("Outside the tested region")
        side = 1 if p[1] > 0 else -1
        idx = np.flatnonzero(self.starts[:, 1] * side > 0)
        actions = self.allowed[side]
        selected = np.ix_(idx, actions)
        z = self.z[idx]
        w = weights(
            self.starts[idx],
            z,
            p,
            state(reading, side),
            np.maximum(z.std(axis=0), 0.002),
            self.options,
        )
        loss = costs(self.paths[selected], dest, task) + 0.5 * (~self.valid[selected])
        score = w @ loss
        if not np.isfinite(score).all():
            raise ValueError("Invalid prediction")
        return int(actions[score.argmin()])
