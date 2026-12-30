"""Candidate joint responses to a canceled stride. Simulation studies only."""

import numpy as np

from quark.mind import settling

VARIANTS = ("firm", "anchor", "back")
SCALE = 0.6


class Withdraw:
    """One 240 ms leg response, latched to the first stop observation."""

    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError("Unknown response")
        self.variant = variant
        self.side = None
        self.start = None
        self.tick = 0

    def __call__(self, mode, side, elapsed, obs, raw):
        if (
            mode != "hold"
            or type(side) is not int
            or side not in (-1, 1)
            or (self.side is not None and self.side != side)
            or type(elapsed) is not int
            or elapsed != self.tick
            or not 0 <= elapsed < 12
            or not isinstance(obs, np.ndarray)
            or obs.shape != (1, 107)
            or not isinstance(raw, np.ndarray)
            or raw.shape != (1, 14)
            or obs.dtype.kind != "f"
            or raw.dtype.kind != "f"
            or not np.isfinite(obs).all()
            or not np.isfinite(raw).all()
            or np.any(obs[0, 6:9])
        ):
            raise ValueError("Bad stop input")
        self.side = side
        legs = settling.LEGS
        current = obs[0, 13:27][legs]
        if elapsed == 0:
            self.start = current.copy()
        delta = current - SCALE * raw[0, legs]
        if self.variant == "firm":
            correction = 0.75 * delta
        elif self.variant == "anchor":
            correction = 0.45 * delta + 0.30 * (self.start - current)
        else:
            correction = 0.45 * delta
            # Pull the ball-side hip back, preserving the nominal sole angle.
            hip = 2 if side == 1 else 7
            correction[hip] += side * 0.06
            correction[hip + 2] -= 0.06
        weight = min(1.0, (12 - elapsed) / 8)
        out = raw.copy()
        out[0, legs] += np.clip(correction, -0.12, 0.12) * weight / SCALE
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite leg command")
        self.tick += 1
        return out
