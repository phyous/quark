"""A bounded stop gain, chosen once on interruption."""

import numpy as np

from quark.mind import settling, withdrawal


class Brace:
    """Keep the ordinary 240 ms response schedule and ±0.12 rad envelope."""

    def __init__(self):
        self.check = withdrawal.Withdraw("firm")

    def __call__(self, mode, side, k, obs, raw):
        # Reuse the existing response's input, clock, and continuity checks.
        self.check(mode, side, k, obs, raw)
        result = raw.copy()
        legs = settling.LEGS
        error = obs[0, 13:27][legs] - 0.6 * raw[0, legs]
        w = min(1.0, (12 - k) / 8)
        result[0, legs] += w * np.clip(0.95 * error, -0.12, 0.12) / 0.6
        if not np.isfinite(result).all():
            raise ValueError("Unbounded response")
        return result
