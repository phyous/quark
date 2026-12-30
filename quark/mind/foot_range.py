"""Foot locations from absolute encoders, attitude and estimated stance changes."""

from functools import lru_cache

import numpy as np

from robot.shape import Shape

DT = 0.020
RADIUS = 0.045
# Rounded outer envelope of the two nominal contact meshes in the foot site frame.
LOW = np.array([-0.041, -0.023, -0.003])
HIGH = np.array([0.065, 0.025, 0.054])
ENCODERS = np.r_[0:5, 9:14]


@lru_cache(maxsize=1)
def robot():
    return Shape()


def reach(limb, angle):
    """Vectorized form of Shape.reach, one leg through a clocked history."""
    rot = np.broadcast_to(np.eye(3), (len(angle), 3, 3))
    point = np.zeros((len(angle), 3))
    for pos, turn, servo in zip(limb["pos"], limb["rot"], limb["servo"], strict=True):
        point = point + rot @ pos
        rot = rot @ turn
        if servo >= 0:
            a = angle[:, servo, None]
            c, s = np.cos(a), np.sin(a)
            x, y = rot[:, :, 0].copy(), rot[:, :, 1].copy()
            rot[:, :, 0] = c * x + s * y
            rot[:, :, 1] = c * y - s * x
    return point + rot @ limb["end"], rot @ limb["end_rot"]


def level(x):
    up = x[:, 101:104]
    size = np.linalg.norm(up, axis=1, keepdims=True)
    if np.any((size < 0.9) | (size > 1.1)):
        raise ValueError("Bad attitude")
    up = up / size
    right_angle = np.hypot(up[:, 1], up[:, 2])
    if np.any(right_angle < 0.7):
        raise ValueError("Excessive lean")
    side = (
        np.stack((np.zeros(len(x)), up[:, 2], -up[:, 1]), axis=1) / right_angle[:, None]
    )
    ahead = np.cross(side, up)
    # Yaw rate of the horizontal projection of the body forward axis.
    rate = np.sum(x[:, 1:3] * up[:, 1:3], axis=1) / (right_angle**2)
    yaw = (np.cumsum(rate) - rate[0]) * DT
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    return np.stack((c * ahead - s * side, s * ahead + c * side, up), axis=1), yaw


def footpaths(x):
    """Integrate the change in stance position from packet zero, without true pose."""
    shape = robot()
    angle = x[:, 13:27] + shape.home
    frame, yaw = level(x)
    pos = []
    orient = []
    for leg in shape.legs:
        p, r = reach(leg, angle)
        pos.append((frame @ p[:, :, None])[:, :, 0])
        orient.append(frame @ r)
    p = np.stack(pos, axis=1)
    rot = np.stack(orient, axis=1)
    contacts = x[:, 97:99] > 0.5
    # Prefer a sole that reports support at both ends of the interval.
    support = contacts[1:] & contacts[:-1]
    height = p[1:, :, 2] + p[:-1, :, 2]
    idx = np.argmin(height - 1.0 * support, axis=1)
    delta = (p[:-1, :, :2] - p[1:, :, :2])[np.arange(len(idx)), idx]
    delta[~(contacts[1:] | contacts[:-1]).any(axis=1)] = 0
    xy = np.vstack((np.zeros((1, 2)), np.cumsum(delta, axis=0)))
    p[:, :, :2] += xy[:, None, :]
    p[:, :, 2] += 0.003 - p[:, :, 2].min(axis=1, keepdims=True)
    return p, rot, yaw


def shift(x, k):
    return x[np.maximum(np.arange(len(x)) - k, 0)]


def signals(observations, origin):
    x = np.asarray(observations, dtype=float)
    ball = np.asarray(origin, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != 107
        or not 1 <= len(x) <= 250
        or ball.shape != (2,)
        or not np.isfinite(x).all()
        or not np.isfinite(ball).all()
        or not (0.14 <= ball[0] <= 0.225 and 0.055 <= abs(ball[1]) <= 0.13)
    ):
        raise ValueError("Bad packet history")
    p, rot, yaw = footpaths(x)
    local = np.einsum("tki,tkij->tkj", np.r_[ball, RADIUS] - p, rot)
    diff = local - np.clip(local, LOW, HIGH)
    gap = np.linalg.norm(diff, axis=2) - RADIUS
    tick = np.arange(len(x))
    # Short horizons expose swing speed and phase while a long one
    # distinguishes a stationary leg from one which is reversing.
    features = np.column_stack(
        [
            np.broadcast_to(ball, (len(x), 2)),
            tick,
            yaw,
            p.reshape(len(x), -1),
            local.reshape(len(x), -1),
            gap,
            gap - shift(gap, 2),
            gap - shift(gap, 5),
            gap - shift(gap, 10),
            (local - shift(local, 4)).reshape(len(x), -1),
            rot[:, :, 2, :2].reshape(len(x), -1),
            x[:, :3],
            x[:, 6:9],
            x[:, 97:107],
            x[:, 13 + ENCODERS],
            x[:, 27 + ENCODERS],
            x[:, 13 + ENCODERS] - 0.6 * x[:, 41 + ENCODERS],
        ]
    )
    if not np.isfinite(features).all():
        raise ValueError("Unbounded estimate")
    return gap, features
