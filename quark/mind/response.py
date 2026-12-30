"""Short-horizon inverse dynamics for a moving goal. Inputs use the walking clock."""

import math
from collections import deque

import numpy as np

H = 40
AGES = (10, 22, 40)
BLOCKS = ((-40, -10), (-10, 0), (0, 20), (20, 40))
SCALE = np.array([1.0, 1.0, 0.2])
LIMIT = np.array([0.13, 0.11, 0.65])


def relative(delta, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    x, y, a = delta
    return np.array([c * x + s * y, c * y - s * x, 0.2 * math.remainder(a, math.tau)])


def history(poses, commands):
    p = poses[-1]
    v = [relative(p - poses[-t - 1], p[2]) / (t * 0.02) for t in AGES]
    v.extend(
        (
            (commands[30] - commands[0]) / 30 * SCALE,
            (commands[40] - commands[30]) / 10 * SCALE,
        )
    )
    return np.concatenate(v)


class Control:
    """Run once per tick. The caller supplies the previous delivered command."""

    def __init__(self, weights, *, adaptive=True, gain=1.0, feed=0.78, smoothing=0.28):
        self.w = np.asarray(weights)
        if self.w.shape != (21, 3) or not np.isfinite(self.w).all():
            raise ValueError("Movement model shape")
        self.adaptive = adaptive
        self.gain = gain
        self.feed = feed
        self.smoothing = smoothing
        # Solve a regularized least-squares problem with a constant command
        # over both future blocks. All velocity components have common units.
        a = self.w[15:18] + self.w[18:]
        self.inv = a.T @ np.linalg.inv(a @ a.T + 0.075 * np.eye(3))
        self.poses = deque(maxlen=H + 1)
        self.cumulative = deque(maxlen=H + 1)
        self.past = deque(maxlen=H)
        self.bias = np.zeros(3)
        self.updates = 0
        self.quiet = False

    def state(self, pose, previous):
        if not self.poses:
            self.poses.extend([pose.copy()] * H)
            self.cumulative.extend([np.zeros(3)] * H)
        self.poses.append(pose.copy())
        u = self.cumulative
        u.append(u[-1] + previous)
        x = history(self.poses, u)
        if len(self.past) == H and self.adaptive:
            # Only compare past predictions after the entire interval
            # has been observed. Use the commands actually issued.
            future = np.concatenate(
                ((u[20] - u[0]) * SCALE / 20, (u[40] - u[20]) * SCALE / 20)
            )
            estimated = self.past[0] + future @ self.w[15:]
            measured = relative(pose - self.poses[0], self.poses[0][2]) / (H * 0.02)
            error = np.clip(measured - estimated, -0.06, 0.06)
            self.bias += 0.025 * (error - self.bias)
            self.updates += 1
        base = x @ self.w[:15]
        self.past.append(base)
        return base

    def request(self, pose, previous, goal, motion):
        pose = np.array(pose, dtype=float)
        previous = np.array(previous, dtype=float)
        if (
            pose.shape != (3,)
            or previous.shape != (3,)
            or not np.isfinite([pose, previous]).all()
        ):
            raise ValueError("Invalid sensed motion")
        base = self.state(pose, previous)
        if goal is None:
            self.quiet = False
            return np.zeros(3)
        if np.shape(goal) != (3,) or not np.isfinite(goal).all():
            raise ValueError("Invalid goal")
        delta = goal - pose
        delta[2] = math.remainder(delta[2], math.tau)
        if motion is not None:
            shift, v = motion
            if np.shape(motion) != (2, 3) or not np.isfinite(motion).all():
                raise ValueError("Invalid target prediction")
            delta += self.feed * (shift + (0.02 * H - 0.26) * v)
        dist = math.hypot(*delta[:2])
        if dist > 0.053 or abs(delta[2]) > 0.18:
            self.quiet = False
        if dist < 0.024 and abs(delta[2]) < 0.085:
            self.quiet = True
        if self.quiet:
            return np.zeros(3)
        target = relative(delta, pose[2]) * (self.gain / (H * 0.02))
        raw = (target - base - 0.7 * self.bias) @ self.inv / SCALE
        raw[:2] /= max(1.0, math.hypot(*(raw[:2] / LIMIT[:2])) / 0.88)
        raw[2] = np.clip(raw[2], -0.55, 0.55)
        return np.clip(
            raw * (1.0 - self.smoothing) + self.smoothing * previous, -LIMIT, LIMIT
        )
