"""Learn a small local correction to the velocity response during a single walk."""

import numpy as np

from quark.mind.residual import Pursuit, T
from quark.mind.response import SCALE, H, relative


class Calibrated(Pursuit):
    """Fit command-dependent errors on completed windows with a decaying ridge fit."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response = self.w[15:18] + self.w[18:21]
        self.gram = np.zeros((3, 3))
        self.product = np.zeros((3, 3))
        self.change = np.zeros((3, 3))
        self.fits = 0

    def state(self, pose, previous):
        # Save the forecast and bias before the old 40-tick window expires.
        start = self.past[0] if len(self.past) == H else None
        bias = self.bias.copy()
        base = super().state(pose, previous)
        if start is None or not self.adaptive or (self.updates - 1) % 10:
            return base

        u = self.cumulative
        # Inputs are the two blocks of commands actually issued, including
        # any restrictions during braking and rejoining.
        blocks = np.concatenate([(u[j + 20] - u[j]) * SCALE / 20 for j in (0, 20)])
        predicted = start + blocks @ self.w[15:] + 0.7 * bias
        measured = relative(pose - self.poses[0], self.poses[0][2]) / T
        innovation = np.clip(measured - predicted, -0.04, 0.04)
        command = 0.5 * (blocks[:3] + blocks[3:])
        self.gram *= 0.94
        self.product *= 0.94
        self.gram += np.outer(command, command)
        self.product += np.outer(command, innovation)
        fit = np.linalg.solve(self.gram + 0.04 * np.eye(3), self.product)
        self.change = fit / max(1.0, np.linalg.norm(fit) / 0.12)
        response = self.response + self.change
        self.inv = response.T @ np.linalg.inv(response @ response.T + 0.075 * np.eye(3))
        self.fits += 1
        return base
