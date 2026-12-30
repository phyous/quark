"""A short settling response to a withdrawn roll request in simulation."""

import numpy as np

# (Hip pitch, knee, ankle) in radians relative to the policy, mirrored on
# the right. These stay upstream of the rest policy, clipping and motor lag.
OFFSETS = {
    "clear": (0.0, 0.0, 0.0),
    "small": (0.035, 0.0, -0.035),
    "level": (0.078, 0.0, -0.078),
    "fold": (0.035, 0.06, -0.095),
    "pitch": (0.09, 0.0, 0.0),
    "damp": (0.0, 0.0, 0.0),
}


class FootBrake:
    """Only engage on actual withdrawal while the step was still active."""

    def __init__(self, legs, mode):
        if mode not in OFFSETS:
            raise ValueError("Unknown brake")
        self.legs = legs
        self.mode = mode
        self.reset()

    def reset(self):
        self.legs.reset()
        self.side = None
        self.tick = 0
        self.log = []

    def engage(self, side):
        if side not in (-1, 1) or self.side is not None:
            raise ValueError("Invalid brake event")
        self.side = side

    def __call__(self, obs, cmd):
        if self.side is None:
            return self.legs(obs, cmd)
        if np.any(cmd) or obs.shape != (1, 107):
            raise ValueError("Expected a latched stop")
        # Remove the previous velocity request from the current policy input.
        # Keep the physical actuator queue and previous joint actions intact.
        k = self.tick
        self.tick += 1
        if k >= 12:
            return self.legs(obs, cmd)
        x = obs.copy()
        x[0, 6:9] = 0
        raw = self.legs(x, cmd)
        out = raw.copy()
        w = min(1.0, (12 - k) / 8)
        if self.mode == "damp":
            idx = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
            out[0, idx] += 0.25 * w * (x[0, 41:55][idx] - raw[0, idx])
        else:
            i = 2 if self.side == 1 else 11
            change = np.array(OFFSETS[self.mode]) * w
            change[0] *= self.side
            out[0, i : i + 3] += change / 0.6
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite brake response")
        self.log.append([self.side, k, (out[0] - raw[0]).tolist()])
        return out
