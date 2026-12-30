"""Bounded, mirrored hip and ankle withdrawal for simulated interruption trials."""

import numpy as np

from quark.mind import settling, withdrawal

PULL = {"short": 0.055, "long": 0.11}


class Pull:
    """Shift the ball-side foot back under a firm hold. Preserve sagittal pitch before clipping."""

    def __init__(self, size):
        if size not in PULL:
            raise ValueError("Unknown pull")
        self.angle = PULL[size]
        self.guard = withdrawal.Withdraw("firm")

    def __call__(self, mode, side, k, obs, raw):
        # The inherited guard checks shape, sequence, finiteness and a zero command.
        self.guard(mode, side, k, obs, raw)
        legs = settling.LEGS
        delta = 0.75 * (obs[0, 13:27][legs] - 0.6 * raw[0, legs])
        hip = 2 if side == 1 else 7
        delta[hip] -= side * self.angle
        delta[hip + 2] += self.angle
        w = min(1.0, (12 - k) / 8)
        out = raw.copy()
        out[0, legs] += w * np.clip(delta, -0.12, 0.12) / 0.6
        if not np.isfinite(out).all():
            raise ValueError("Invalid pull")
        return out
