"""Recall a previous roll as evidence for a new, separately permitted approach."""

import numpy as np

from quark.mind.approach_choice54 import WINDOWS


def deviation(tracker, gate, wait):
    """Distance from the spatial and timing requirements on a previous immediate roll."""
    frames = np.asarray(tracker, dtype=float)
    target = np.asarray(gate, dtype=float)
    if (
        frames.shape != (62, 4)
        or not np.isfinite(frames).all()
        or target.shape != (2,)
        or not np.isfinite(target).all()
        or type(wait) is not int
        or wait not in WINDOWS
        or wait == 0
        or not np.array_equal(frames[:, 0], range(5, 250, 4))
        or not np.array_equal(frames[:, 1], frames[:, 0] - 4)
    ):
        raise ValueError("Expected a completed practice observation")
    x, y = (frames[:, 2:] - target).T
    near = abs(x) <= 0.045
    crossed = np.flatnonzero(x >= 0)
    lo, hi = WINDOWS[wait]
    predicted = float(frames[crossed[0], 1] + wait) if len(crossed) else None
    lateral = float(abs(y[near]).max()) if near.any() else None
    short = float(0.045 - np.median(x[-4:]))
    # Express timing error as equivalent displacement at 0.30 m/s.
    delay = 1.0 if predicted is None else 0.006 * max(0, lo - predicted, predicted - hi)
    error = max(short, (lateral - 0.075 if lateral is not None else 1.0), delay)
    return {"error": error, "lateral": lateral, "short": short, "cross": predicted}


def route(signal, rule):
    limit, near, far = rule
    if (
        limit not in (0.0, 0.01, 0.025, 0.050, 0.10)
        or near not in ("original", "fixed", "sensed")
        or far not in ("original", "fixed", "sensed")
        or not np.isfinite(signal["error"])
        or signal["error"] < 0
    ):
        raise ValueError("Bad recall policy")
    return near if signal["error"] <= limit else far


class Remember:
    def __init__(self, prior, rule, models):
        self.prior = np.array(prior, dtype=float, copy=True)
        self.rule = tuple(rule)
        self.models = models

    def __call__(self, origin, gate, wait, index, readings):
        selected = route(deviation(self.prior, gate, wait), self.rule)
        return (
            "original"
            if selected == "original"
            else self.models[selected](origin, gate, wait, index, readings)
        )
