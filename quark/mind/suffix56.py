"""A second decision during a roll. Only measurements received so far are visible."""

import numpy as np

from quark.mind import approach54
from quark.mind.nudge import ZERO

PIVOT = 36
ACTIONS = ("stay", "outside", "inside", "soft", "forward")


def change(action, dt, side, cmd):
    v = np.asarray(cmd, dtype=float)
    bounds = np.array([0.13, 0.10, 0.55])
    if (
        action not in ACTIONS
        or type(dt) is not int
        or dt < 0
        or side not in (-1, 1)
        or v.shape != (3,)
        or not np.isfinite(v).all()
        or np.any(abs(v) > bounds)
    ):
        raise ValueError("Unknown correction")
    if not v.any():
        return ZERO
    vx, vy, yaw = v
    # A 320 ms pulse tapers over the next 120 ms.
    strength = min(1.0, max(0.0, (22 - dt) / 6))
    if action in ("outside", "inside"):
        sign = side if action == "outside" else -side
        vy += strength * sign * 0.023
        yaw += strength * sign * 0.14
    elif action == "soft":
        vx *= 1 - 0.40 * strength
    elif action == "forward":
        vx += 0.018 * strength
    if np.any(np.abs([vx, vy, yaw]) > bounds):
        raise ValueError("Out of bounds")
    return float(vx), float(vy), float(yaw)


class Follow(approach54.Approach):
    """A single extra pulse. A veto at either decision takes precedence."""

    def __init__(self, driver, grant, wait, select, choose, receive, replay=None):
        super().__init__(driver, grant, wait, select)
        self.choose = choose
        self.receive = receive
        self.replay = replay
        self.x = []
        self.frames = []
        self.pulse = None
        self.reason = None

    def step(self, tick, target, seen):
        cmd = super().step(tick, target, seen)
        if not self.valid:
            return ZERO
        self.valid = False
        pivot = self.start + PIVOT
        if tick <= pivot:
            value = self.driver.sense() if self.replay is None else self.replay[tick]
            packet = np.asarray(value, dtype=float)
            if packet.shape != (107,) or not np.isfinite(packet).all():
                raise ValueError("Missing position")
            self.x.append(packet.copy())
            frame = self.receive(tick)
            if frame is not None:
                delivered, taken, offset = frame
                if (
                    type(delivered) is not int
                    or type(taken) is not int
                    or delivered != tick
                    or taken != tick - 4
                    or not np.isfinite(offset)
                    or abs(offset) > 0.095
                    or tick % 4 != 1
                    or taken < 1
                ):
                    return ZERO
                self.frames.append([tick, taken, float(offset)])
        if not any(cmd) or tick < pivot:
            self.valid = True
            return cmd
        if tick == pivot:
            if self.pulse is not None or self.index is None or len(self.x) != tick + 1:
                raise ValueError("Changed decision input")
            self.pulse, self.reason = self.choose(
                self.driver.arc.gate.origin.copy(),
                np.array(self.driver.req["gate"]),
                self.start - self.grant,
                self.index,
                np.array(self.x),
                np.array(self.frames),
            )
        result = change(self.pulse, tick - pivot, self.side, cmd)
        self.valid = True
        return result
