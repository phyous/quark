"""Estimate gate and stopping outcomes from nearby first strides in simulation."""

import numpy as np

from quark.mind import approach54, arc_step, foot_range

OPTIONS = approach54.OPTIONS
WINDOWS = {0: (110, 140), 14: (130, 160), 28: (150, 180)}


def state(origin, gate, wait, index, x):
    p = np.asarray(origin, dtype=float)
    goal = np.asarray(gate, dtype=float)
    x = np.asarray(x, dtype=float)
    if (
        p.shape != (2,)
        or goal.shape != (2,)
        or type(wait) is not int
        or wait not in WINDOWS
        or type(index) is not int
        or not 0 <= index < arc_step.SIZE
        or x.shape != (23, 107)
        or not np.isfinite(x).all()
        or not np.isfinite(p).all()
        or not np.isfinite(goal).all()
        or not 0.14 <= p[0] <= 0.225
        or not 0.055 <= abs(p[1]) <= 0.13
    ):
        raise ValueError("Invalid first stride")
    s = 1 if p[1] > 0 else -1
    offset = (goal - p) * [1, s]
    if not 0.09 <= offset[0] <= 0.2 or abs(offset[1]) > 0.15:
        raise ValueError("Uncalibrated gate")
    # Integrate from the first moving tick. Earlier standing drift is unavailable.
    gap, _ = foot_range.signals(x, p)
    legs = foot_range.ENCODERS
    errors = x[-6:, 13 + legs] - 0.6 * x[-6:, 41 + legs]
    reading = [
        float(np.mean(abs(errors))),
        float(np.mean(abs(x[-6:, 27 + legs]))),
        float(gap[-1, int(s < 0)]),
        float(gap[-1, int(s < 0)] - gap[-6, int(s < 0)]),
        float(np.mean(x[-6:, 104])),
    ]
    return {
        "point": [float(p[0]), float(abs(p[1]))],
        "delta": offset.tolist(),
        "side": s,
        "wait": wait,
        "action": index,
        "reading": reading,
    }


def features(states):
    a = np.array([r["reading"] for r in states])
    xy = np.array([r["point"] for r in states])
    gate = np.array([r["delta"] for r in states])
    side = np.array([r["side"] for r in states])
    wait = np.array([r["wait"] for r in states])
    motion = np.array([arc_step.motion(r["action"], 0, 1) for r in states])
    return a, xy, gate, side, wait, motion


def distance(rows, query):
    a, xy, gate, side, wait, motion = features([*rows, query])

    def dist(x, scale):
        return np.sum(((x[:-1] - x[-1]) / scale) ** 2, axis=1)

    place = (
        dist(xy, [0.019, 0.016])
        + dist(gate, [0.065, 0.080])
        + 0.8 * (side[:-1] != side[-1])
        + ((wait[:-1] - wait[-1]) / 23) ** 2
    )
    move = dist(motion, [0.024, 0.043, 0.36])
    sensors = np.mean(
        np.minimum(
            (
                (a[:-1] - a[-1])
                / np.maximum(a[:-1].std(axis=0), [0.003, 0.003, 0.012, 0.006, 0.01])
            )
            ** 2,
            9.0,
        ),
        axis=1,
    )
    return place, move, sensors


def outcome(paths, query, waits):
    """Re-evaluate each demonstrated displacement against the requested gate."""
    lo, hi = WINDOWS[query["wait"]]
    x, y = query["delta"]
    dx = paths[..., 0] - x
    hit = dx >= 0
    arrival = (
        np.where(hit.any(axis=-1), hit.argmax(axis=-1), 350)
        + query["wait"]
        - waits[:, None]
    )
    near = np.abs(dx) <= 0.045
    lateral = np.max(np.where(near, np.abs(paths[..., 1] - y), 0.0), axis=-1)
    left = np.maximum(0.0, 0.045 - dx[..., -1])
    miss = np.maximum(0.0, lateral - 0.075)
    goal = near.any(axis=-1) & (left == 0) & (miss == 0)
    delay = np.maximum(0, np.maximum(lo - arrival, arrival - hi))
    quality = np.exp(-left / 0.06 - miss / 0.04 - delay / 20)
    return 0.5 * quality + 0.25 * goal + 0.25 * (goal & (delay == 0))


class Policy:
    def __init__(self, records, params):
        self.rows = [r["state"] for r in records]
        self.xy = np.asarray([r["xy"] for r in records], dtype=float)
        self.risk = np.array([r["risk"] for r in records])
        self.brake = np.asarray([r["brake"] for r in records], dtype=float)
        self.waits = np.asarray([r["wait"] for r in self.rows])
        self.params = params
        n = len(records)
        if (
            n < 2
            or self.xy.shape != (n, 4, 251, 2)
            or self.risk.shape != (n, 4)
            or self.risk.dtype != bool
            or self.brake.shape != (n, 4)
            or not np.isfinite(self.xy).all()
            or not np.isfinite(self.brake).all()
            or np.any(self.xy[:, :, 0] != 0)
            or np.any(self.brake < 0)
        ):
            raise ValueError("Invalid practice table")

    def matrices(self, query):
        return distance(self.rows, query), outcome(self.xy, query, self.waits)

    def choose(self, query, matrices=None, omit=()):
        d, quality = self.matrices(query) if matrices is None else matrices
        width, sensor, penalty, margin = self.params
        if not (
            0.3 <= width <= 3
            and 0 <= sensor <= 10
            and 0 <= penalty <= 2
            and 0 <= margin <= 0.25
        ):
            raise ValueError("Invalid adjustment weights")
        dist = d[0] + d[1] * 0.6 + sensor * d[2]
        allowed = np.ones(len(self.rows), bool)
        allowed[list(omit)] = False
        if not allowed.any():
            raise ValueError("Empty practice")
        w = np.exp(-0.5 * (dist[allowed] - dist[allowed].min()) / width**2)
        score = (w / w.sum()) @ (quality[allowed] - penalty * self.brake[allowed])
        score[0] += margin
        same = np.array([r["side"] == query["side"] for r in self.rows])
        blocked = np.any(self.risk[same & allowed], axis=0)
        if blocked.all() or not np.isfinite(score).all():
            raise ValueError("No screened approach")
        score[blocked] = -np.inf
        return OPTIONS[int(score.argmax())]

    def __call__(self, *args):
        return self.choose(state(*args))
