"""Which foot is on the floor, without switches: from how hard each leg's servos push.

A servo's load register is its position error times its gain, a few milliseconds old, in tenths of a per cent of full voltage. A small network (one hidden
layer of 48) turns both legs' loads, angles and speeds, and which way is up, into "this foot carries something". It was fitted on the emulator's own
robots walking, falling and getting up (emulator/fit_load.py), so it is as right as the emulator's servos are: ON A REAL DUCK IT HAS TO BE FITTED AGAIN."""

from __future__ import annotations

import numpy as np

from .shape import DATA

LEG = [np.r_[0:5], np.r_[9:14]]
MIRROR = np.array([-1.0, -1.0, -1.0, 1.0, 1.0])  # a right leg's joint, written as a left leg's
SIDE = np.array([1.0, -1.0, 1.0])


def features(k: int, load, angle, speed, aimed, gyro, acc) -> np.ndarray:
    """What decides about foot ``k`` (0 left, 1 right): that leg first, then the other, both written as left legs."""
    out = []
    for j in (k, 1 - k):
        s, f = LEG[j], MIRROR if j else np.ones(5)
        out += [load[s] * f * 5.0, angle[s] * f, speed[s] * f * 0.1, (aimed[s] - angle[s]) * f * 5.0]
    out += [gyro * (np.array([-1.0, 1.0, -1.0]) if k else 1.0) * 0.3, acc * (SIDE if k else 1.0) * 0.1]
    return np.concatenate(out)


class FromLoad:
    def __init__(self, shape):
        z = np.load(DATA / "load.npz")
        self.z = {k: z[k] for k in z.files}
        self.p = np.ones(2)
        self.aimed = shape.home.copy()
        self.gyro, self.acc = np.zeros(3), np.array([0.0, 0.0, 9.81])

    def know(self, aimed, gyro, acc) -> None:
        """What the servos were last told, and the IMU's reading: the body says so before it asks."""
        self.aimed, self.gyro, self.acc = aimed, gyro, acc

    def read(self, r) -> np.ndarray:
        z = self.z
        x = np.array([features(k, r.load, r.angle, r.speed, self.aimed, self.gyro, self.acc) for k in (0, 1)])
        h = np.tanh(((x - z["mean"]) / z["std"]) @ z["w0"] + z["b0"])
        p = 1.0 / (1.0 + np.exp(-(h @ z["w1"] + z["b1"])[:, 0]))
        self.p = p
        return p > 0.5
