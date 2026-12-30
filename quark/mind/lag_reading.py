"""Estimate a change in motor response from angular tracking during the lead-in."""

import numpy as np

INDICES = np.array([0, 1, 2, 3, 4, 9, 10, 11, 12, 13])


def error(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (107,) or not np.isfinite(x).all():
        raise ValueError("Invalid stride packet")
    # Use leg angles, angular speeds and the action-history slot only.
    return np.r_[x[13 + INDICES] - 0.6 * x[41 + INDICES], x[27 + INDICES]]


def calibrate(rows):
    result = {}
    for side in (1, -1):
        cases = [r for r in rows if r["side"] == side]
        long = np.array([r["long"] for r in cases])
        if long.dtype != bool or not long.any() or long.all():
            raise ValueError("Expected two response times on both sides")
        x = np.array([error(r["reading"]) for r in cases])
        result[str(side)] = {
            "center": [x[~long].mean(axis=0).tolist(), x[long].mean(axis=0).tolist()],
            "scale": np.maximum(x.std(axis=0), 0.002).tolist(),
        }
    return result


def estimate(table, x, side):
    if side not in (1, -1):
        raise ValueError("Bad approach side")
    fit = table[str(side)]
    center, scale = np.asarray(fit["center"]), np.asarray(fit["scale"])
    if (
        center.shape != (2, 20)
        or scale.shape != (20,)
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or np.any(scale < 0.002)
    ):
        raise ValueError("Bad response table")
    dist = np.mean(((center - error(x)) / scale) ** 2, axis=1)
    if not np.isfinite(dist).all():
        raise ValueError("Invalid response distances")
    return bool(dist[1] < dist[0])
