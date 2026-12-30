"""One decision at withdrawal, upstream of the ordinary joint limits and motor queue."""

import numpy as np

from quark.mind.foot_brake import FootBrake

MODES = ("prior", "damp", "fold", "slow", "tuck", "hold")
LEGS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]


def correction(mode, side, elapsed, obs, raw):
    """A 240 ms response, fading over the final 160 ms."""
    if mode not in MODES[3:] or side not in (-1, 1) or not 0 <= elapsed < 12:
        raise ValueError("Unknown correction")
    w = min(1.0, (12 - elapsed) / 8)
    out = raw.copy()
    if mode == "tuck":
        i = 2 if side == 1 else 11
        out[0, i : i + 3] += np.array([side * 0.085, 0.035, -0.12]) * w / 0.6
    elif mode == "hold":
        # Joint angles relative to the default pose, in radians.
        error = obs[0, 13:27][LEGS] - 0.6 * raw[0, LEGS]
        out[0, LEGS] += np.clip(0.45 * error, -0.12, 0.12) * w / 0.6
    else:
        out[0, LEGS] += 0.5 * w * (obs[0, 41:55][LEGS] - raw[0, LEGS])
    return out


class Settle:
    def __init__(self, legs, select):
        self.legs = legs
        self.select = select
        self.reset()

    def reset(self):
        # The legacy constructor resets the gait expert. Construct only at
        # the start of a simulation, never when the warning arrives.
        self.existing = FootBrake(self.legs, "damp")
        self.mode = None
        self.side = None
        self.reading = None
        self.response = None
        self.log = []
        self.failed = False

    def engage(self, side):
        if type(side) is not int or side not in (-1, 1) or self.side is not None:
            raise ValueError("Unexpected stop")
        self.side = side

    def __call__(self, obs, cmd):
        if self.side is None:
            return self.legs(obs, cmd)
        if (
            self.failed
            or not isinstance(cmd, np.ndarray)
            or cmd.shape not in ((3,), (7,))
            or cmd.dtype.kind not in "iuf"
            or np.any(cmd)
            or not isinstance(obs, np.ndarray)
            or obs.dtype.kind not in "iuf"
            or obs.shape != (1, 107)
            or not np.isfinite(obs).all()
        ):
            self.failed = True
            raise ValueError("Invalid stop observation or motion request")
        if self.mode is None:
            self.failed = True
            self.reading = obs[0].copy()
            mode = self.select(self.reading.copy(), self.side)
            if type(mode) is not str or mode not in MODES:
                raise ValueError("Unknown response")
            self.mode = mode
            if mode in ("damp", "fold"):
                # Preserve all state, including the current gait expert.
                self.response = self.existing
                self.response.mode = mode
                self.response.engage(self.side)
                self.log = self.response.log
            self.failed = False
        if self.response is not None:
            return self.response(obs, cmd)
        if self.mode == "prior" or len(self.log) >= 12:
            return self.legs(obs, cmd)
        x = obs.copy()
        x[0, 6:9] = 0
        raw = self.legs(x, cmd)
        k = len(self.log)
        out = correction(self.mode, self.side, k, x, raw)
        if not np.isfinite(out).all():
            self.failed = True
            raise ValueError("Invalid response")
        self.log.append([self.side, k, (out[0] - raw[0]).tolist()])
        return out
