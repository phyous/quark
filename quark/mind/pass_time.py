"""Choose a learned movement for crossing an opening during a requested interval."""

import numpy as np

from quark.mind import lag_reading, stride_map
from quark.mind.placement import Placement


def loss(paths, point, window):
    """Scored in controller ticks. Penalize early and late first crossings."""
    lo, hi = window
    x, y = point
    horizontal = paths[..., 0] - x
    crossed = horizontal >= 0
    first = np.where(crossed.any(axis=-1), crossed.argmax(axis=-1), 251)
    error = np.maximum(0, np.maximum(lo - first, first - hi))
    near = np.abs(horizontal) <= stride_map.RADIUS
    gap = np.max(np.where(near, np.abs(paths[..., 1] - y), 0.0), axis=-1)
    spatial = (
        (horizontal[..., -1] >= stride_map.RADIUS)
        & near.any(axis=-1)
        & (gap <= stride_map.MARGIN)
    )
    # Rank predictions that meet both conditions, avoiding a perfect
    # timing score for a roll which never goes through the opening.
    return (
        stride_map.costs(paths, point, "gate")
        + 0.32 * np.minimum(error / 22.0, 1.0)
        - 0.48 * (spatial & (error == 0))
    )


class PassTime:
    def __init__(self, model, window, *, sense=True):
        if (
            len(window) != 2
            or any(type(t) is not int for t in window)
            or not 72 < window[0] < window[1] <= 250
            or type(sense) is not bool
        ):
            raise ValueError("Invalid opening interval")
        self.model = model
        self.window = tuple(window)
        self.sense = sense

    def choose(self, origin, request, observation):
        if request["target"] != "gate":
            raise ValueError("Expected a crossing")
        p = Placement.point(origin)
        point = Placement.point(request["gate"]) - p
        if not (
            0.14 <= p[0] <= 0.225
            and 0.055 <= abs(p[1]) <= 0.13
            and 0.09 <= point[0] <= 0.52
            and abs(point[1]) <= 0.20
        ):
            raise ValueError("Outside calibration range")
        side = 1 if p[1] > 0 else -1
        options, starts, long, _, paths = self.model.bank[side]
        dist = np.sum(((starts - p) / self.model.width) ** 2, axis=1)
        logw = -0.5 * dist
        if self.sense:
            current = lag_reading.estimate(self.model.delay, observation, side)
            logw -= self.model.penalty * (long != current)
        w = np.exp(logw - logw.max())
        score = (w / w.sum()) @ loss(paths, point, self.window)
        if not np.isfinite(score).all():
            raise ValueError("Invalid motion proposal")
        return options[int(score.argmin())]
