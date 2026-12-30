"""Measure the usefulness of online velocity corrections before applying them."""

from collections import deque

import numpy as np

from quark.mind.calibrated import Calibrated
from quark.mind.residual import T
from quark.mind.response import SCALE, H, relative


class Trust(Calibrated):
    """Learn one bounded gain for the combined bias and command correction.

    Compare motion across an elapsed window with estimates saved at its start.
    The same realized commands enter both estimates. No target enters the fit.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.estimates = deque(maxlen=H)
        self.unscaled = np.zeros(3)
        self.gain_log = []
        self.strength = 0.0
        self.energy = 0.0
        self.alignment = 0.0

    def state(self, pose, previous):
        self.bias = self.unscaled.copy()
        base = super().state(pose, previous)
        self.unscaled = self.bias.copy()
        if self.adaptive and len(self.estimates) == H and (self.updates - 1) % 10 == 0:
            start, bias, change = self.estimates[0]
            u = self.cumulative
            blocks = np.concatenate([(u[j + 20] - u[j]) * SCALE / 20 for j in (0, 20)])
            observed = relative(pose - self.poses[0], self.poses[0][2]) / T
            error = np.clip(observed - start - blocks @ self.w[15:], -0.06, 0.06)
            command = 0.5 * (blocks[:3] + blocks[3:])
            correction = 0.7 * bias + command @ change
            self.energy *= 0.92
            self.alignment *= 0.92
            moving = bool(np.linalg.norm(command) >= 0.015)
            if moving:
                self.energy += float(correction @ correction)
                self.alignment += float(correction @ error)
            self.strength = float(
                np.clip(self.alignment / (self.energy + 0.0006), 0, 1)
            )
            self.gain_log.append([H + self.updates - 1, moving, self.strength])
            response = self.response + self.strength * self.change
            self.inv = response.T @ np.linalg.inv(
                response @ response.T + 0.075 * np.eye(3)
            )
        self.estimates.append((base.copy(), self.unscaled.copy(), self.change.copy()))
        self.bias = self.unscaled * self.strength
        return base
