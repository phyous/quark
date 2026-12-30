"""Estimate residual ball-contact risk at interruption, without actuator access."""

import math
from dataclasses import dataclass

import numpy as np

from quark.mind import foot_range

NAMES = (
    "gap",
    "raw_gap",
    "gap_change_40",
    "gap_change_100",
    "gap_change_200",
    "recent_min",
    "approach_40",
    "approach_100",
    "height",
    "rise_40",
    "lateral",
    "support",
    "support_other",
    "ms",
    "near",
    "lag",
    "gyro",
    "moving",
    "tracker_offset",
    "tracking_80",
)


@dataclass(frozen=True)
class Alert:
    tick: int
    score: float
    threshold: float

    def valid_at(self, now):
        return (
            type(self.tick) is int
            and 73 <= self.tick <= 142
            and self.tick / 50 == now
            and all(
                type(v) is float and 0 <= v <= 1 for v in (self.score, self.threshold)
            )
        )


def signals(forecast, tick, obs, delivered, walking):
    """One synchronized query. Never read the rest of an uninterrupted approach."""
    if type(tick) is not int or not 73 <= tick <= 142 or len(obs) != tick + 1:
        raise ValueError("Missing synchronized history")
    if len(delivered) != len(range(5, tick + 1, 4)):
        raise ValueError("Missing frame")
    for frame, t in zip(delivered, range(5, tick + 1, 4), strict=True):
        if (
            len(frame) != 4
            or type(frame[0]) is not int
            or type(frame[1]) is not int
            or frame[0] != t
            or frame[1] != t - 4
        ):
            raise ValueError("Wrong frame time")
    xy = np.asarray([r[2:] for r in delivered], dtype=float)
    cmd = np.asarray(walking, dtype=float)
    if not np.isfinite(xy).all() or cmd.shape != (3,) or not np.isfinite(cmd).all():
        raise ValueError("Invalid observation")
    start = np.median(xy[:12][-8:], axis=0)  # deliveries 21..49 before grant
    gap, state = foot_range.signals(obs, start)
    est, ms, near, _ = forecast.predict(gap, state)
    foot = est[-1].argmin()
    g = est[:, foot]
    h = state[:, 4 + 3 * foot + 2]
    x = np.asarray(obs[-1], dtype=float)
    joints = foot_range.ENCODERS[5 * foot : 5 * (foot + 1)]
    return [
        float(v)
        for v in (
            g[-1],
            gap[-1, foot],
            g[-1] - g[-3],
            g[-1] - g[-6],
            g[-1] - g[-11],
            g[-6:].min(),
            min(0, g[-1] - g[-3]),
            min(0, g[-1] - g[-6]),
            h[-1],
            h[-1] - h[-3],
            abs(state[-1, 10 + 3 * foot + 1]),
            x[97 + foot],
            x[98 - foot],
            ms[-1],
            near[-1],
            np.linalg.norm(x[13 + joints] - 0.6 * x[41 + joints]),
            np.linalg.norm(x[:3]),
            bool(cmd.any()),
            np.linalg.norm(xy[-1] - start),
            np.linalg.norm(xy[-1] - xy[-2]),
        )
    ]


def fit(rows):
    """Small ridge logistic model. Each row is (sensor features, contact label)."""
    x = np.asarray([r[0] for r in rows], dtype=float)
    y = np.asarray([r[1] for r in rows], dtype=float)
    if (
        x.shape != (len(rows), len(NAMES))
        or not np.isfinite(x).all()
        or set(y) != {0, 1}
    ):
        raise ValueError("Need observations with and without contact")
    center = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-5)
    a = np.column_stack((np.ones(len(x)), np.clip((x - center) / scale, -4, 4)))
    penalty = np.diag([0] + [5.0] * len(NAMES))
    beta = np.zeros(a.shape[1])
    for _ in range(12):
        p = 1 / (1 + np.exp(-np.clip(a @ beta, -40, 40)))
        gradient = a.T @ (p - y) + penalty @ beta
        hessian = (a.T * (p * (1 - p))) @ a + penalty
        beta -= np.linalg.solve(hessian, gradient)
    return {"center": center.tolist(), "scale": scale.tolist(), "beta": beta.tolist()}


def score(model, features):
    x = np.array(features, dtype=float)
    center, scale, weights = (
        np.array(model[k], dtype=float) for k in ("center", "scale", "beta")
    )
    if (
        x.shape != (len(NAMES),)
        or x.shape != center.shape
        or x.shape != scale.shape
        or weights.shape != (len(NAMES) + 1,)
        or (scale <= 0).any()
        or not all(np.isfinite(v).all() for v in (x, center, scale, weights))
    ):
        raise ValueError("Invalid readings or parameters")
    z = np.clip((x - center) / scale, -4, 4)
    logit = weights[0] + weights[1:] @ z
    if not math.isfinite(logit):
        raise ValueError("Unbounded logit")
    return 1 / (1 + math.exp(-float(np.clip(logit, -40, 40))))


def assess(model, forecast, tick, obs, delivered, walking):
    """Optional status. Unavailable estimates cannot grant a request or delay a veto."""
    try:
        x = signals(forecast, tick, obs, delivered, walking)
        alert = Alert(tick, score(model, x), model["threshold"])
        if alert.valid_at(tick / 50):
            return alert
    except (
        ValueError,
        TypeError,
        OverflowError,
        IndexError,
        KeyError,
        FloatingPointError,
    ):
        pass
    return None


@dataclass(frozen=True)
class Noise:
    """Assumed upper bounds for stationary per-axis errors with AR(1) correlation."""

    sigma: float
    rho: float

    def valid(self):
        return (
            all(
                type(v) in (float, int) and math.isfinite(v)
                for v in (self.sigma, self.rho)
            )
            and 0 < self.sigma < 1
            and 0 <= self.rho <= 1
        )

    def bound(self, n):
        # A nonnegative covariance between disjoint windows lowers the
        # variance of their difference. Ignore it for a conservative bound.
        inflation = 1 + 2 * sum((1 - k / n) * self.rho**k for k in range(1, n))
        return 5 * max(self.sigma, 0.0025) * math.sqrt(2 * inflation / n)


NOMINAL = Noise(0.0025, 0)


class Shift:
    """Compare disjoint post-interruption windows, initially and most recently."""

    sizes = (2, 4, 8)

    def __init__(self, at, noise=None):
        if not math.isfinite(at) or at < 0:
            raise ValueError("Unknown cancellation time")
        self.at = at
        self.bounds = (
            {n: noise.bound(n) for n in self.sizes}
            if isinstance(noise, Noise) and noise.valid()
            else {}
        )
        self.samples = []
        self.previous = self.notice = None

    def observe(self, tick, frame):
        if not self.bounds or self.notice is not None:
            return False
        if self.previous is not None and tick != self.previous + 1:
            self.samples.clear()
        self.previous = tick
        due = tick % 4 == 1
        if not due and frame is None:
            return False
        if not (
            due
            and isinstance(frame, (list, tuple))
            and len(frame) == 3
            and type(frame[0]) is int
            and frame[0] == tick - 4
            and frame[0] / 50 >= self.at
            and all(
                type(x) in (float, int) and math.isfinite(x) and abs(x) < 10
                for x in frame[1:]
            )
        ):
            self.samples.clear()
            return False
        self.samples.append(tuple(frame[1:]))
        if len(self.samples) > 2 * max(self.sizes):
            self.samples.pop(max(self.sizes))
        for n in self.sizes:
            if len(self.samples) < 2 * n:
                break
            delta = [
                sum(q[j] for q in self.samples[-n:])
                - sum(q[j] for q in self.samples[:n])
                for j in range(2)
            ]
            norm = math.hypot(*delta)
            bound = self.bounds[n]
            if norm <= n * bound:
                continue
            # One outlier in either window cannot be enough on its own.
            aligned = sum(
                sum(delta[j] * (b[j] - a[j]) for j in range(2)) > 0.5 * bound * norm
                for a, b in zip(self.samples[:n], self.samples[-n:], strict=True)
            )
            if aligned >= 2:
                self.notice = tick
                return True
        return False
