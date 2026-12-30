"""Predict whole-ball clearance through a laterally translating light on the floor."""

import numpy as np

from quark.mind import lag_reading
from quark.mind.approach_choice54 import WINDOWS


# The supplied center is where the opening will be at the midpoint of the interval.
# Clamp the projected light at each end of a 140 mm sweep.
def sweep(ticks, wait, velocity):
    if (
        type(wait) is not int
        or wait not in WINDOWS
        or type(velocity) not in (float, int)
        or not np.isfinite(velocity)
        or abs(velocity) > 0.18
    ):
        raise ValueError("Invalid moving gate schedule")
    mid = sum(WINDOWS[wait]) / 2
    return np.clip((np.asarray(ticks) - mid) * 0.02 * velocity, -0.07, 0.07)


def predict(paths, delta, wait, velocity):
    """Evaluate each demonstrated path relative to the projected center at each instant."""
    lo, hi = WINDOWS[wait]
    times = np.arange(paths.shape[-2]) + wait
    x = paths[..., 0] - delta[0]
    y = paths[..., 1] - delta[1] - sweep(times, wait, velocity)
    overlaps = abs(x) <= 0.045
    error = np.where(overlaps, abs(y), 0.0).max(axis=-1)
    short = np.maximum(0.045 - x[..., -1], 0.0)
    crossed = x >= 0
    arrived = np.where(crossed.any(axis=-1), crossed.argmax(axis=-1) + wait, 350)
    late = np.maximum(np.maximum(lo - arrived, arrived - hi), 0.0)
    ok = overlaps.any(axis=-1) & (error <= 0.075) & (short == 0)
    timed = ok & (late == 0)
    # An approximate motion onset is available from practice XY tracks.
    motion = np.sum(paths**2, axis=-1) > 0.001**2
    starts = np.where(motion.any(axis=-1), motion.argmax(axis=-1), 300)
    static = (
        short + 0.7 * np.where(overlaps.any(axis=-1), error, abs(y[..., -1])) - 0.3 * ok
    )
    return static, np.minimum(late * 0.003, 0.12) - 0.30 * timed, starts, timed


def estimates(bank, point, slow, delta, wait, velocity, width, penalty, include=None):
    _choices, locations, delays, charges, paths = bank
    logw = -0.5 * np.sum(((locations - point) / width) ** 2, axis=1) - penalty * (
        delays != slow
    )
    if include is not None:
        logw[~include] = -np.inf
    if not np.isfinite(logw).any():
        raise ValueError("Missing practice examples")
    w = np.exp(logw - logw.max())
    w /= w.sum()
    spatial, time, onset, _ = predict(paths, delta, wait, velocity)
    # Keep the V53 choice as the reference even for moving openings.
    plain = spatial if velocity == 0 else predict(paths, delta, wait, 0.0)[0]
    ref = int((w @ plain).argmin())
    earlier = (onset < onset[:, ref, None] - 1) & (onset[:, ref, None] < 300)
    return ref, w @ spatial, w @ time, w @ earlier, w @ charges


def decide(summary, params):
    time_weight, brake, limit = params
    if (
        time_weight not in (0.5, 1.0, 2.0)
        or brake not in (0.0, 0.04, 0.12)
        or limit not in (0.0, 0.1, 0.25, 1.0)
    ):
        raise ValueError("Invalid selection policy")
    ref, spatial, time, early, loads = summary
    score = spatial + time_weight * time + brake * loads
    if not np.isfinite(score).all() or not np.isfinite(early).all() or early[ref] != 0:
        raise ValueError("Invalid comparison")
    score[early > limit] = np.inf
    return int(score.argmin())


class Moving:
    def __init__(self, base, wait, velocity, params):
        sweep(0, wait, velocity)
        self.base = base
        self.wait = wait
        self.velocity = velocity
        self.params = tuple(params)

    def choose(self, origin, request, reading):
        if request.get("target") != "gate":
            raise ValueError("Expected a gate")
        ref = self.base.choose(origin, request, reading)
        point = np.asarray(origin, dtype=float)
        delta = np.asarray(request["gate"], dtype=float) - point
        if not (0.09 <= delta[0] <= 0.20 and abs(delta[1]) <= 0.15):
            raise ValueError("Unknown placement")
        side = 1 if point[1] > 0 else -1
        delay = lag_reading.estimate(self.base.delay, reading, side)
        bank = self.base.bank[side]
        values = estimates(
            bank,
            point,
            delay,
            delta,
            self.wait,
            self.velocity,
            self.base.width,
            self.base.penalty,
        )
        if bank[0][values[0]] != ref:
            raise ValueError("Different reference action")
        return bank[0][decide(values, self.params)]
