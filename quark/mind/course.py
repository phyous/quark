"""A bounded, cancellable request for a short straight walk in a local map.

The caller supplies its pose estimate. This has no knowledge of people,
camera frames or motor commands. Every request still goes through Decider.
"""
import math

from .decider import Choice


class StraightWalk:
    def __init__(self, origin, heading, distance, start):
        self.x, self.y = origin
        if not all(map(math.isfinite, (self.x, self.y, heading, distance, start))) or distance <= 0.:
            raise ValueError("A walk needs a finite pose, time and positive distance")
        self.start, self.heading, self.distance = start, heading, distance
        self.c, self.s = math.cos(heading), math.sin(heading)
        self.cancelled = False
        self.arrived = None

    def request(self, t, pos, yaw, *, cancel):
        """Finish or abandon this particular walk permanently on a stop."""
        idle = Choice(move="drive", drive=(0., 0., 0.), liveliness=0.)
        if self.arrived is not None or self.cancelled:
            return idle
        x, y = pos
        if cancel or not all(map(math.isfinite, (t, x, y, yaw))):
            self.cancelled = True
            return idle
        if t < self.start:
            return idle
        dx, dy = x-self.x, y-self.y
        if self.c*dx + self.s*dy >= self.distance:
            self.arrived = t
            return idle
        # Cross-track error steers back to the course. Heading feedback
        # damps the correction before overshoot. Never demand a side step.
        across = self.c*dy - self.s*dx
        angle = math.remainder(yaw - self.heading, math.tau)
        rate = max(-.38, min(.38, -2.4*across - 1.4*angle))
        return Choice(move="drive", drive=(.15, rate, 0.), liveliness=0.)

    def __call__(self, d, p):
        return self.request(p.t, d.pos, d.yaw, cancel=bool(p.stop or d.space_held or d.halt_t >= self.start))
