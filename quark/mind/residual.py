"""Estimate and compensate for the remaining tracking error of a walking controller."""

from collections import deque

import numpy as np

from quark.mind.response import SCALE, Control, H, relative

WIDTH = 27
T = H * 0.02


class Signals:
    """One stream per walk. Clear goal-derived history on any loss of permission or sight."""

    def __init__(self):
        self.poses = deque(maxlen=H + 1)
        self.memory = deque(maxlen=21)
        self.average = np.zeros(3)
        self.samples = 0

    def step(self, pose, previous, goal, motion):
        if goal is None:
            self.poses.clear()
            self.memory.clear()
            self.average.fill(0.0)
            self.samples = 0
            return None
        pose = np.array(pose, dtype=float)
        self.poses.append(pose)
        if motion is None:
            self.memory.clear()
            return None
        a = np.array(motion, dtype=float)
        if a.shape != (2, 3) or not np.isfinite(a).all():
            raise ValueError("Bad motion estimate")
        self.memory.append(a)
        changes = [
            a - self.memory[-n - 1] if len(self.memory) > n else np.zeros_like(a)
            for n in (10, 20)
        ]
        course = np.column_stack((a.T, changes[0].T, changes[1].T))
        yaw = pose[2]
        gap = goal - pose
        # The older estimator predicts position at +0.26 s. Estimate the
        # present error before accumulating it in world axes.
        current = gap + a[0] - 0.26 * a[1]
        current[2] = np.arctan2(np.sin(current[2]), np.cos(current[2]))
        self.average += 0.055 * (
            np.clip(current, [-0.1, -0.1, -0.4], [0.1, 0.1, 0.4]) - self.average
        )
        self.samples += 1
        z = [
            relative(gap, yaw),
            relative(a[0], yaw),
            relative(a[1], yaw) * T,
            relative(changes[0][1], yaw) * T,
            relative(changes[1][1], yaw) * T,
            previous * SCALE * T,
            relative(self.average, yaw),
        ]
        for lag in (10, H):
            z.append(
                relative(pose - self.poses[-lag - 1], yaw)
                if len(self.poses) > lag
                else np.zeros(3)
            )
        return np.concatenate(z), course


class Pursuit(Control):
    """Causal error correction, restricted to current, authorized target forecasts."""

    def __init__(self, weights, *, lead, residual, fraction=0.0, **kw):
        super().__init__(weights, **kw)
        self.signals = Signals()
        self.lead = np.array(lead, dtype=float)
        self.residual = np.array(residual, dtype=float)
        if (
            self.lead.shape != (3, 6)
            or self.residual.shape != (WIDTH, 3)
            or not np.isfinite(self.lead).all()
            or not np.isfinite(self.residual).all()
            or not 0.0 <= fraction <= 1.0
        ):
            raise ValueError("Invalid pursuit parameters")
        self.fraction = fraction

    def request(self, pose, previous, goal, motion):
        state = self.signals.step(pose, previous, goal, motion)
        if state is None:
            return super().request(pose, previous, goal, None)
        x, course = state
        shift = np.einsum("ij,ij->i", course, self.lead)
        shift[:2] /= max(1.0, np.linalg.norm(shift[:2]) / 0.11)
        shift[2] = np.clip(shift[2], -0.42, 0.42)
        if self.fraction:
            error = x @ self.residual
            error[:2] /= max(1.0, np.linalg.norm(error[:2]) / 0.05)
            error[2] = np.clip(error[2], -0.035, 0.035)
            # Rotate learned body-frame error back to world coordinates.
            c, s = np.cos(pose[2]), np.sin(pose[2])
            dx, dy, turn = error
            correction = np.array([c * dx - s * dy, s * dx + c * dy, turn / SCALE[2]])
            # When the target is at rest and near, let the existing
            # settling and hysteresis logic work without an extra nudge.
            effort = np.linalg.norm(x[:9])
            shift += self.fraction * min(1.0, effort / 0.055) * correction
        return super().request(pose, previous, goal, (shift, np.zeros(3)))
