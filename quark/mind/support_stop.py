"""Experimental short braking with stance feedback. Zero requested walking throughout."""

import numpy as np

from quark.mind import settling, withdrawal

OPTIONS = ("support", "catch")


class Steady:
    def __init__(self, size):
        if size not in OPTIONS:
            raise ValueError("Unknown support rule")
        self.size = size
        self.guard = withdrawal.Withdraw("firm")

    def __call__(self, mode, side, k, obs, raw):
        self.guard(mode, side, k, obs, raw)
        legs = settling.LEGS
        delta = 0.75 * (obs[0, 13:27][legs] - 0.6 * raw[0, legs])
        for i, sign in enumerate((1, -1)):
            hip = i * 5 + 2
            # With the sole planted, advancing the leg relative to the hip
            # biases the torso backward. Draw an airborne leg toward the rear.
            stance = obs[0, 97 + i] > 0.5
            if self.size == "support":
                offset = 0.045 if stance else -0.055
            else:
                # Keep the planted foot's sagittal orientation and let the
                # knee respond to the gait controller as usual.
                offset = 0.08 if stance else 0.0
            delta[hip] += sign * offset
            delta[hip + 2] -= offset
        out = raw.copy()
        out[0, legs] += np.clip(delta, -0.12, 0.12) * min(1.0, (12 - k) / 8) / 0.6
        if not np.isfinite(out).all():
            raise ValueError("Invalid correction")
        return out
