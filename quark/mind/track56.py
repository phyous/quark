"""Plan a late correction from delayed light, foot and ball measurements."""

import numpy as np

from quark.mind import arc_step
from quark.mind.approach_choice54 import WINDOWS
from quark.mind.suffix56 import ACTIONS, PIVOT

NOISE = 0.0025
EXTENT = 0.070


def sweep(age, velocity, turn=None):
    """Offset from the launch position. The light waits when it reaches an end."""
    if (
        type(velocity) not in (int, float)
        or not 0.09 <= abs(velocity) <= 0.16
        or (turn is not None and (type(turn) is not int or turn < 1))
    ):
        raise ValueError("Invalid sweep")
    elapsed = np.maximum(0, np.asarray(age, dtype=float))
    if not np.isfinite(elapsed).all():
        raise ValueError("Invalid clock")
    step = 0.02 * velocity
    forward = np.clip(elapsed * step, -EXTENT, EXTENT)
    if turn is None:
        return forward
    peak = np.clip(turn * step, -EXTENT, EXTENT)
    return np.where(
        elapsed <= turn,
        forward,
        np.clip(peak - (elapsed - turn) * step, -EXTENT, EXTENT),
    )


def infer(frames, wait, velocity):
    """Compare no reversal with every possible observed reversal time. No preview."""
    if type(wait) is not int or wait not in WINDOWS:
        raise ValueError("Unknown interval")
    start = 50 + wait
    end = start + PIVOT
    a = np.asarray(frames, dtype=float)
    deliveries = np.arange(5, end + 1, 4)
    if (
        a.shape != (len(deliveries), 3)
        or not np.isfinite(a).all()
        or not np.array_equal(a[:, 0], deliveries)
        or not np.array_equal(a[:, 1], deliveries - 4)
        or np.max(abs(a[:, 2])) > 0.095
    ):
        raise ValueError("Incomplete light history")
    age = a[:, 1] - start
    valid = age >= 0
    z = a[valid, 2]
    ticks = age[valid]
    last = int(ticks[-1])
    speed = 0.02 * velocity
    expected = sweep(ticks, velocity)
    turns = np.arange(1, last)[:, None]
    peak = np.clip(turns * speed, -EXTENT, EXTENT)
    reverse = np.where(
        ticks <= turns,
        expected,
        np.clip(peak - (ticks - turns) * speed, -EXTENT, EXTENT),
    )
    residual = (np.vstack((expected, reverse)) - z) / NOISE
    logp = -0.5 * np.sum(residual**2, axis=1)
    # Half the prior mass on continuing. Spread the rest over possible capture ticks.
    logp[1:] -= np.log(len(turns))
    weights = np.exp(logp - logp.max())
    probability = float(1 - weights[0] / weights.sum())
    guess = int(logp[1:].argmax()) + 1 if probability >= 0.75 else None
    return {"age": last, "turn": guess, "probability": probability}


def features(point, gate, wait, index, x, forecast):
    origin = np.asarray(point, dtype=float)
    center = np.asarray(gate, dtype=float)
    obs = np.asarray(x, dtype=float)
    if (
        type(wait) is not int
        or wait not in WINDOWS
        or obs.shape != (51 + wait + PIVOT, 107)
        or origin.shape != (2,)
        or center.shape != (2,)
        or not np.isfinite(obs).all()
        or not np.isfinite(origin).all()
        or not np.isfinite(center).all()
        or not 0.14 <= origin[0] <= 0.225
        or not 0.055 <= abs(origin[1]) <= 0.13
        or not 0.09 <= center[0] - origin[0] <= 0.2
        or abs(center[1] - origin[1]) > 0.15
    ):
        raise ValueError("Uncalibrated trajectory")
    side = 1 if origin[1] > 0 else -1
    foot = int(side < 0)
    now = forecast.at(obs, origin)
    earlier = forecast.at(obs[:-5], origin)
    gap = now["estimate"][foot]
    return {
        "origin": [float(origin[0]), float(abs(origin[1]))],
        "delta": ((center - origin) * [1, side]).tolist(),
        "side": side,
        "wait": wait,
        "action": index,
        "motion": list(arc_step.motion(index, PIVOT - 22, 1)),
        "sense": [
            gap,
            gap - earlier["estimate"][foot],
            now["ms"] * 0.001,
            now["near"],
            float(np.mean(obs[-6:, 104])),
            float(obs[-1, 97 + foot]),
        ],
    }


class Bank:
    def __init__(self, rows, paths, eligible, stop, risk):
        self.rows = rows
        self.xy = np.asarray(paths, dtype=float)
        self.eligible = np.asarray(eligible)
        self.cost = np.asarray(stop, dtype=float)
        self.risk = np.asarray(risk)
        shape = len(rows), len(ACTIONS)
        if (
            len(rows) < 2
            or self.xy.shape != (*shape, 251, 2)
            or self.eligible.shape != shape
            or self.cost.shape != shape
            or self.risk.shape != shape
            or self.eligible.dtype != bool
            or self.risk.dtype != bool
            or not np.isfinite(self.xy).all()
            or not np.isfinite(self.cost).all()
            or (self.cost < 0).any()
            or self.xy[:, :, 0].any()
        ):
            raise ValueError("Incomplete movement bank")
        self.waits = np.array([r["wait"] for r in rows])
        self.ticks = np.arange(251)[None, None, :] - self.waits[:, None, None]

    def predict(self, q, offsets):
        def dist(key, scale):
            xs = np.array([r[key] for r in self.rows])
            return np.minimum(((xs - q[key]) / scale) ** 2, 16.0).sum(axis=1)

        position = (
            dist("origin", [0.018, 0.016]) + 0.5 * ((self.waits - q["wait"]) / 18) ** 2
        )
        side = np.array([r["side"] for r in self.rows])
        movement = dist("motion", [0.021, 0.030, 0.25]) + 0.7 * (side != q["side"])
        senses = dist("sense", [0.017, 0.014, 0.12, 0.22, 0.04, 1]) / 6
        x = self.xy[..., 0] - q["delta"][0]
        y = self.xy[..., 1] - q["delta"][1] - offsets
        near = abs(x) <= 0.045
        error = np.where(near, abs(y), 0.0).max(axis=-1)
        end = np.maximum(0.045 - x[..., -1], 0.0)
        hit = x >= 0
        t = np.where(
            hit.any(axis=-1), hit.argmax(axis=-1) + q["wait"] - self.waits[:, None], 300
        )
        lo, hi = WINDOWS[q["wait"]]
        lag = np.maximum(0, np.maximum(lo - t, t - hi))
        clear = near.any(axis=-1) & (error <= 0.075) & (end == 0)
        close = np.exp(-end / 0.05 - np.maximum(0, error - 0.075) / 0.032 - lag / 14.0)
        value = (
            0.35 * close + 0.20 * clear + 0.45 * (clear & (lag == 0))
        ) * self.eligible
        return position + 0.5 * movement, senses, value

    def decide(self, pred, params, omit=None):
        width, sensor, penalty, margin = params
        if (
            width not in (0.65, 1.25, 2.0)
            or sensor not in (0.0, 1.0, 3.0)
            or penalty not in (0.0, 0.15, 0.4, 1.0)
            or margin not in (0.0, 0.025, 0.075, 0.15)
        ):
            raise ValueError("Invalid policy")
        pos, sense, value = pred
        include = (
            np.arange(len(self.rows)) != omit
            if omit is not None
            else np.ones(len(self.rows), bool)
        )
        if not include.any():
            raise ValueError("No examples")
        banned = self.risk[include].any(axis=0)
        if banned[0]:
            raise ValueError("Reference failed screening")
        d = (pos + sensor * sense)[include]
        weights = np.exp(-0.5 * (d - d.min()) / width**2)
        value = (weights / weights.sum()) @ (
            value[include] - penalty * self.cost[include]
        )
        if not np.isfinite(value).all():
            raise ValueError("Bad scores")
        value[0] += margin
        value[banned] = -np.inf
        return int(value.argmax())


class Planner:
    def __init__(self, bank, forecast, velocity, params, observe=True):
        self.bank = bank
        self.forecast = forecast
        self.velocity = velocity
        self.params = tuple(params)
        self.observe = observe

    def __call__(self, origin, gate, wait, index, x, frames):
        q = features(origin, gate, wait, index, x, self.forecast)
        estimate = infer(frames, wait, self.velocity) if self.observe else None
        offsets = sweep(
            self.bank.ticks - 50, self.velocity, estimate["turn"] if estimate else None
        )
        pred = self.bank.predict(q, offsets * q["side"])
        pick = self.bank.decide(pred, self.params)
        return ACTIONS[pick], {"estimate": estimate, "state": q}
