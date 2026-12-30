"""A finite turn, including the time the legs take to come to rest."""
from __future__ import annotations

import math
from collections import deque


class Pivot:
    """Track realised yaw and only those requests actually sent to the legs.

    A .2 s window covers delayed commands. A short extrapolation of measured
    yaw accounts for rotation that continues even once that window is empty.
    These estimates are specific to the simulated slim body. They are not
    a permission to turn. Visibility and obstacles are checked downstream.
    """
    MAX_RATE = 1.2
    WINDOW = .20
    COAST = .32

    def __init__(self):
        self.history = deque()
        self.until = -math.inf
        self.quiet = 0.

    def request(self, t, turned, remaining, sent, dt, top, least):
        """Signed angular velocity, zero while waiting, None when settled."""
        if self.history and not 0 < t - self.history[-1][0] <= dt * 1.5:
            # A pause is not evidence of a sustained hold.
            self.history.clear()
            self.quiet = 0.
        self.history.append((t, turned, sent))
        while self.history[0][0] < t - self.WINDOW - 1e-8:
            self.history.popleft()
        rate = (turned - self.history[0][1]) / self.WINDOW
        recent = [sample[2] for sample in self.history]
        pending = .10 * rate + 1.40 * sum(recent[1:]) * dt
        near = abs(remaining) < .10
        if near and abs(rate) < .32 and max(map(abs, recent)) < .05:
            self.quiet += dt
            if self.quiet >= .08 and t - self.history[0][0] >= self.WINDOW - 1e-8:
                return None
        else:
            self.quiet = 0.
        if near or remaining * (remaining - pending) <= 0 or t < self.until:
            if abs(sent) > .12 and t >= self.until:
                self.until = t + self.COAST
            return 0.
        speed = min(top, self.MAX_RATE, max(least, 1.8 * abs(remaining - pending)))
        return math.copysign(speed, remaining)


def settle_head(head, elapsed):
    """Ease a high gaze back in after a side look.

    A neck still moving toward its previous request can add pitch even
    after the head has started lifting. Limit their sum during that handoff.
    Retain the ordinary per-joint clamps and physical rate limits.
    """
    if 0. < elapsed < 3.:
        limit = .32 + .10 * max(0., elapsed - .40)
        if head[0] + head[1] > limit:
            head[1] = max(-.78, limit - head[0])
