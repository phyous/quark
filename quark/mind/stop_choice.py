"""Choose one withdrawal from the last delivered measurement. Simulation only."""

import math

from quark.mind import (
    contact_prediction,
    guarded_brake,
    heel_stop,
    support_stop,
    withdrawal,
)

ARMS = ("hold", "firm", "brace", *heel_stop.PULL, *support_stop.OPTIONS)
GRIDS = {
    "gap_mm": tuple(range(5, 66, 5)) + (100, 1000),
    "delay_ms": tuple(range(20, 401, 20)),
}


def feature(query, key):
    if key == "gap_mm":
        left, right = query["estimate"]
        if not all(math.isfinite(v) for v in (left, right)):
            raise ValueError("Missing clearance")
        return min(left, right) * 1000
    if key == "delay_ms" and 0 <= query["ms"] <= 400:
        return query["ms"]
    raise ValueError("Unknown predictor")


def choose(rule, query):
    default = contact_prediction.response(query)
    if rule is None:
        return default
    key, cut, arm = rule
    if key not in GRIDS or cut not in GRIDS[key] or arm not in ARMS:
        raise ValueError("Unknown intervention")
    return arm if feature(query, key) <= cut else default


def build(name, hold):
    if name == "hold":
        return hold
    if name == "firm":
        return withdrawal.Withdraw(name)
    if name == "brace":
        return guarded_brake.Brace()
    if name in heel_stop.PULL:
        return heel_stop.Pull(name)
    return support_stop.Steady(name)
