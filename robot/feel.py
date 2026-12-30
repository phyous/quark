"""What the robot feels of itself: which way is up, how fast it goes, which way it faces and where it has got to. Only from what it measures.

up        the gyro turns it, the accelerometer pulls it back over 0.7 s while it reads about one g        \\  exactly the training's
speed     a foot on the floor stands still, so the trunk goes the way that foot seems to go backwards      /  (metal-mjx duck/env.py _sense_balance)
heading   how the whole trunk is turned, added up from the gyro and kept level by ``up``: right also after it has rolled over on the floor. It drifts; somebody who sees a landmark puts it right (``correct``)
place     from one step to the next the trunk goes the way the standing foot goes backwards, in angles rather than speeds: less noise. The standing foot is
          the LOWER one, whatever the switches say: averaged over the feet that report the floor, one that is just landing or leaving takes 9% off
          every metre; with the lower one it is 1% (robot/emulator/drift.py). It drifts too

In training the speed was worked out from the simulator's velocities, which comes to the same as joint speeds and gyro through the leg's geometry
(tests/test_same.py), and had 0.1 m/s of noise on it."""

from __future__ import annotations

import math

import numpy as np


def cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _about(k, a: float) -> np.ndarray:
    """Turning by ``a`` about ``k`` (unit)."""
    X = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(a) * X + (1.0 - math.cos(a)) * (X @ X)


# steps: a walking foot stands though it is not felt for a moment. (Contact is guessed from the servos' load; a robot that hardly lifts its feet lost one step in eight that way and thought that it had gone
# two thirds as far as it had. Twelve robots, 36 s of walking each: 15% of the way out before, 12% now.) Off the floor for longer than that it is in somebody's hands.
# The robot's own program sets it (body.py); the simulator, which reckons with this file too (quark/reckon.py), leaves it at 0, as generations 17 to 21 were counted
AIR = 5


class Feel:
    G = 9.81

    def __init__(self, shape, dt: float, air: int = 0):
        self.may_air = air
        self.shape, self.dt = shape, dt
        self.tau, self.gain = float(shape["balance_tau"]), float(shape["balance_gain"])
        self.imu_at = np.asarray(shape["imu_at"])
        self.up, self.speed = np.array([0.0, 0.0, 1.0]), np.zeros(3)
        self.xy, self.heading = np.zeros(2), 0.0
        self.lies = np.eye(3)  # trunk to room
        self.gone, self.turned = 0.0, 0.0  # metres and radians since the last correction: what its error grows with
        self.feet = np.zeros((2, 3))  # ahead, left, up of the middle of the trunk
        self._was, self.air = None, 0  # (feet, contact) one step ago; steps since a foot was last felt on the floor
        self.gyro, self.acc, self.contact = np.zeros(3), np.array([0.0, 0.0, self.G]), np.zeros(2, dtype=bool)
        self.shaking = 1.0  # rad/s: how much the gyro moves, over a second

    def forget(self, up=None) -> None:
        """Put on its feet, or given back to the walking legs: the speed starts afresh, and so does up unless it is known."""
        self.up = np.array([0.0, 0.0, 1.0]) if up is None else np.asarray(up, dtype=np.float64).copy()
        self.speed[:] = 0.0

    def step(self, gyro, acc, angle, joint_speed, contact, turning=None) -> None:
        """``turning``: the mean of the gyro over the whole step (imu.py), where there is one: for the heading, which adds it up. One look every 20 ms, always at the
        same moment of the servos' 20 ms, is half a degree a second out while it walks."""
        dt = self.dt
        self.gyro, self.acc, self.contact = np.asarray(gyro), np.asarray(acc), np.asarray(contact, dtype=bool)
        up = self.up + dt * cross(self.up, self.gyro)
        g = math.sqrt(float(self.acc @ self.acc))
        trust = min(max(1.0 - abs(g - self.G) / 3.0, 0.0), 1.0)
        up = up + (dt / self.tau) * trust * (self.acc / max(g, 1e-3) - up)
        self.up = up / math.sqrt(float(up @ up))

        feet, back = np.zeros((2, 3)), np.zeros((2, 3))
        for k, leg in enumerate(self.shape.legs):
            feet[k], _, v = self.shape.reach(leg, angle, joint_speed)
            back[k] = -(v + cross(self.gyro, feet[k] - self.imu_at))  # how the IMU goes if this foot stands
        n = int(self.contact.sum())
        if n:
            v = back[self.contact].mean(axis=0)
            self.speed = np.clip(self.speed + self.gain * (v - self.speed), -2.0, 2.0)
        else:
            self.speed = np.clip(0.98 * self.speed, -2.0, 2.0)

        turn = self._turn(self.gyro if turning is None else turning)
        if self._was is not None:
            low = int(np.argmin(feet @ self.up))
            both = np.array([low == 0, low == 1])
            self.air = 0 if self.contact.any() else self.air + 1
            if self.air < self.may_air or self.contact.any() and self._was[1].any():
                # the feet as seen from a trunk that is level and faces ahead; the step is what the standing one went backwards, the turn taken out
                a, b = self._level(self._was[0], self._was[2]), self._level(feet, self.up)
                mid = 0.5 * (a[both] + b[both]).mean(axis=0)
                step = (a[both] - b[both]).mean(axis=0) + turn * np.array([mid[1], -mid[0]])
                h = self.heading + 0.5 * turn
                c, s = math.cos(h), math.sin(h)
                self.xy = self.xy + np.array([c * step[0] - s * step[1], s * step[0] + c * step[1]])
                self.gone += float(np.hypot(*step))
        self.heading = (self.heading + turn + math.pi) % (2 * math.pi) - math.pi
        self.turned += abs(turn)
        self._was = (feet, self.contact.copy(), self.up.copy())
        self.feet = feet
        self.shaking += (dt / 0.5) * (math.sqrt(float(self.gyro @ self.gyro)) - self.shaking)

    def _turn(self, w) -> float:
        """The trunk turns by the gyro's ``w`` for one step; its lean is then put right by ``up``. How much the heading has changed."""
        dt, a = self.dt, math.sqrt(float(w @ w))
        R = self.lies
        if a > 1e-9:
            R = R @ _about(w / a, a * dt)
        u = R[2]  # what this says is up, in the trunk's frame
        axis, c = cross(self.up, u), float(self.up @ u)
        s = math.sqrt(float(axis @ axis))
        if s > 1e-9:
            R = R @ _about(axis / s, math.atan2(s, c))
        self.lies = R
        if R[0, 0] ** 2 + R[1, 0] ** 2 < 0.09:  # on its nose or its back it has no heading
            return 0.0
        return (math.atan2(R[1, 0], R[0, 0]) - self.heading + math.pi) % (2 * math.pi) - math.pi

    @staticmethod
    def _level(feet, up) -> np.ndarray:
        """Ahead and left, on the floor, of points in the leaning trunk's frame."""
        ahead = np.array([1.0, 0.0, 0.0]) - up[0] * up
        ahead = ahead / max(math.sqrt(float(ahead @ ahead)), 1e-3)
        return feet @ np.column_stack((ahead, cross(up, ahead)))

    def correct(self, xy, heading: float) -> None:
        """Somebody knows better (a landmark was seen)."""
        self.lies = _about(np.array([0.0, 0.0, 1.0]), float(heading) - self.heading) @ self.lies
        self.xy, self.heading, self.gone, self.turned = np.asarray(xy, dtype=np.float64).copy(), float(heading), 0.0, 0.0
