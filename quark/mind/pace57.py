"""Estimate imminent contact at the end of the first stride. Simulation only."""

import numpy as np

from quark.mind import approach_choice54, arc_step


def signals(origin, gate, wait, index, x):
    obs = approach_choice54.state(origin, gate, wait, index, x)
    return [
        *obs["point"],
        float(obs["side"]),
        float(wait),
        *arc_step.motion(index, 0, 1),
        *obs["reading"],
    ]


def probability(model, history):
    n = 12 if model["sensed"] else 7
    value = np.asarray(history, dtype=float)
    mean, scale, weight = (
        np.array(model[k], dtype=float) for k in ("mean", "scale", "weight")
    )
    if (
        type(model["sensed"]) is not bool
        or value.shape != (12,)
        or any(a.shape != (n,) for a in (mean, scale, weight))
        or not all(np.isfinite(a).all() for a in (value, mean, scale, weight))
        or np.any(scale <= 0)
        or not np.isfinite(model["bias"])
        or not 0 < model["cut"] < 1
    ):
        raise ValueError("Uncalibrated stride")
    z = np.clip((value[:n] - mean) / scale, -5, 5) @ weight + model["bias"]
    if not np.isfinite(z):
        raise ValueError("Invalid stride score")
    return float(1 / (1 + np.exp(-np.clip(z, -50, 50))))


def choose(model, *args):
    return "ease" if probability(model, signals(*args)) >= model["cut"] else "original"
