"""Estimate whether this command usually moves the ball within one stop response."""

import numpy as np

from quark.mind import lag_reading
from quark.mind.placement import Placement

TICKS = 12
MOVED = 0.001


def chance(model, origin, reading, index, tick):
    """Fraction of similar practice paths that move by 1 mm by the horizon."""
    point = Placement.point(origin)
    if (
        not 0.14 <= point[0] <= 0.225
        or not 0.055 <= abs(point[1]) <= 0.13
        or type(tick) is not int
        or not 72 < tick < 250
        or type(index) is not int
    ):
        raise ValueError("Invalid stop context")
    side = 1 if point[1] > 0 else -1
    options, starts, long, _, paths = model.bank[side]
    action = options.index(index)
    estimate = lag_reading.estimate(model.delay, reading, side)
    dist = np.sum(((starts - point) / model.width) ** 2, axis=1)
    logw = -0.5 * dist - model.penalty * (long != estimate)
    weight = np.exp(logw - logw.max())
    xy = paths[:, action, : tick + TICKS + 1]
    moved = (np.linalg.norm(xy, axis=-1) >= MOVED).any(axis=1)
    hit = weight[moved].sum()
    return float(hit / (hit + weight[~moved].sum()))


def response(probability):
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Invalid impact estimate")
    return "firm" if probability >= 0.5 else "hold"
