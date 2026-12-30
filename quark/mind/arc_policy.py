"""Score physically measured alternatives on a mark, a gate or the two together."""

from copy import deepcopy

import numpy as np

from quark.mind import arc_step, lag_reading, stride_map
from quark.mind.placement import Placement

TASKS = ("mark", "gate", "relay")


def targets(request):
    task = request["target"]
    if task not in TASKS:
        raise ValueError("Unknown task")
    points = {
        k: Placement.point(request[k]) for k in ("mark", "gate") if task in (k, "relay")
    }

    if task == "relay" and points["mark"][0] <= points["gate"][0] + stride_map.RADIUS:
        raise ValueError("The mark must follow the gate")
    return points


def cost(paths, desired):
    terms = [stride_map.costs(paths, vec, kind) for kind, vec in desired.items()]
    if len(terms) == 1:
        return terms[0]
    # A severe miss at either waypoint cannot be averaged away.
    return np.maximum(*terms) + 0.25 * (terms[0] + terms[1])


class ChooseArc:
    def __init__(self, data, paths, options):
        self.delay = deepcopy(data["delay"])
        self.bank = {}
        self.width, self.penalty, self.bonus = options
        if not (
            0.002 <= self.width <= 0.10
            and 0 <= self.penalty <= 8
            and 0 <= self.bonus <= 1
        ):
            raise ValueError("Invalid retrieval parameters")
        for side in (1, -1):
            rows = [r for r in data["rows"] if r["side"] == side]
            options = data["allowed"][str(side)]
            if (
                not rows
                or not options
                or len(set(options)) != len(options)
                or any(
                    type(i) is not int or not 0 <= i < arc_step.SIZE for i in options
                )
            ):
                raise ValueError("Invalid action list")
            trajectory = np.array(paths[str(side)], dtype=float, copy=True)
            shape = len(rows), len(options)
            starts = np.array([r["origin"] for r in rows])
            lag = np.array([r["long"] for r in rows])
            charges = np.array(
                [[r["moves"][str(i)]["charge"] for i in options] for r in rows]
            )
            if (
                trajectory.shape != (*shape, 251, 2)
                or starts.shape != (len(rows), 2)
                or lag.dtype != bool
                or lag.all()
                or not lag.any()
                or np.any(starts[:, 1] * side <= 0)
                or np.any(trajectory[:, :, 0] != 0)
                or charges.shape != shape
                or np.any(charges < 0)
                or not all(np.isfinite(v).all() for v in (trajectory, charges, starts))
            ):
                raise ValueError("Malformed motion atlas")
            for arr in (starts, lag, charges, trajectory):
                arr.setflags(write=False)
            self.bank[side] = (tuple(options), starts, lag, charges, trajectory)

    def choose(self, origin, request, observation):
        point = Placement.point(origin)
        desired = {key: p - point for key, p in targets(request).items()}
        if not (
            0.14 <= point[0] <= 0.225
            and 0.055 <= abs(point[1]) <= 0.13
            and all(
                0.09 <= vec[0] <= 0.52 and abs(vec[1]) <= 0.20
                for vec in desired.values()
            )
        ):
            raise ValueError("Uncalibrated position")
        side = 1 if point[1] > 0 else -1
        options, starts, lag, charges, paths = self.bank[side]
        current = lag_reading.estimate(self.delay, observation, side)
        dist = np.sum(((starts - point) / self.width) ** 2, axis=1)
        logw = -0.5 * dist - self.penalty * (lag != current)
        weight = np.exp(logw - logw.max())
        loss = cost(paths, desired) + self.bonus * charges
        score = (weight / weight.sum()) @ loss
        if not np.isfinite(score).all():
            raise ValueError("Unbounded choice")
        return options[int(score.argmin())]
