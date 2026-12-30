"""Yield to people moving across a step. Positions are in the robot's local map.

The camera may give the very same observation to the controller for several
ticks. Fit only distinct captures, and forecast briefly over a missed look.
"""
from __future__ import annotations

import math
import numpy as np

WINDOW = .65
HORIZON = 1.05
LOST = .55
TAIL = .30


class PersonPath:
    def __init__(self):
        self.samples = []
        self.velocity = np.zeros(2)
        self.sd = self.room = 0.

    def observe(self, pos, stamp, sd):
        if not np.isfinite(pos).all() or not math.isfinite(stamp):
            return
        if self.samples:
            before, at = self.samples[-1]
            dt = stamp - before
            if dt < .045:
                return
            # Don't join two sightings after a localisation jump or an identity change.
            if dt > LOST or math.dist(at, pos) > .22 + 2.5 * dt:
                self.samples.clear()
        self.sd = max(0., min(sd, .20))
        self.samples = [s for s in self.samples if stamp - s[0] < WINDOW]
        self.samples.append((stamp, pos.copy()))
        self.velocity[:] = 0.
        n = len(self.samples)
        span = stamp - self.samples[0][0]
        if n < 2 or span < .15:
            return
        # Least squares velocity. A barely perceptible displacement isn't
        # evidence of travel, particularly with only two noisy pictures.
        mean = sum(t for t, _ in self.samples) / n
        var = sum((t - mean)**2 for t, _ in self.samples)
        velocity = sum((t - mean) * (p - pos) for t, p in self.samples) / var
        speed = math.hypot(*velocity)
        if speed * span > max(.07, (1.5 if n == 2 else 1.) * self.sd) and .16 < speed <= 2.6:
            self.velocity = velocity

    def entering(self, t, me, direction):
        """A short pause for a close sighting before we know its velocity.

        A single image can't distinguish a passer-by from a bystander.
        Restrict that precaution to the next part of the path. Give way
        to closing motion but let a stationary or departing track clear.
        """
        if not self.samples:
            return False
        stamp, last = self.samples[-1]
        offset = last - me
        ahead = float(offset @ direction)
        distance = math.hypot(*offset)
        if not (0. <= t - stamp <= LOST and .03 <= ahead <= .62 and distance <= .83):
            return False
        if len(self.samples) == 1:
            return True
        radial = float(self.velocity @ offset) / distance
        return radial < -.06 or (radial <= .10 and t - self.samples[0][0] < .35)

    def conflicts(self, t, me, walk, room):
        if not self.samples:
            return False
        stamp, last = self.samples[-1]
        age = t - stamp
        if age > LOST or age < -.02:
            return False
        v = self.velocity
        now = last - me + v * max(0., age)
        # A step away is always available. Compare to staying where we are
        # at closest approach, not just the range to the person right now.
        relative = v - walk
        closing = -float(now @ relative)
        if closing <= 0.:
            return False
        tau = min(HORIZON, closing / max(1e-9, float(relative @ relative)))
        at = now + tau * relative
        if float((at + .5 * tau * walk) @ walk) <= 0.:
            return False
        # Keep room for ranging error and the last fraction of a stride.
        return math.hypot(*at) < room + .035 + min(.08, self.sd)


class Crossings:
    DEPARTURE = .76
    PREVIEW_LIMIT = .82

    def __init__(self):
        self.until = -math.inf
        self.toward = np.zeros(2)
        self.paths = {}
        self.tuck = 0.
        self.camera_stamp = None
        self.occlusions = ()
        self.close_bodies = ()
        self.turn_until = {-1: -math.inf, 1: -math.inf}
        self.recheck = {}
        self.leading = False
        self.scanning = 0
        self.scan_start = -math.inf
        self.side_cue = (-math.inf, 0.)
        self.departure = None
        self.waiting = False
        self.edge_hint = (-math.inf, 0.)
        self.recent_walk = -math.inf
        self.edge_frame = -math.inf
        self.last_edge = {-1: -math.inf, 1: -math.inf}
        self.last_aimed = None

    def draw_back(self, head, dt, yielding, *, walking=False, scan=False, planned=False):
        """Shorten forward reach while preserving total pitch. Off axis the
        joints don't cancel exactly, so only enter this pose looking ahead.
        The body still applies its normal speed, travel and clearance limits.
        """
        # A person entering between camera frames may be past the lens
        # before a stop can arrive. Carry the head closer during forward travel.
        want = .56 if walking else .40 if yielding else 0.
        # The ordinary side scan can cross .42 rad, which previously
        # caused the head to extend and retract repeatedly during a look.
        # An explicit side look extends farther than the ordinary scan.
        # Keep the neck tucked there too while retaining the roll limit.
        side_limit = self.PREVIEW_LIMIT if planned else .64
        if abs(head[2]) >= (side_limit if scan and walking else .42) or abs(head[3]) >= .22:
            want = 0.
        self.tuck += max(-dt, min(1.6 * dt, want - self.tuck))
        shift = max(0., min(self.tuck, head[1] + .64, .93 - head[0]))
        head[0] += shift
        head[1] -= shift

    def walk_pose(self, head, dt, yielding, *, compact=False):
        """Keep the head closer to the trunk through an ordinary side look.
        Reduce the downward pitch as the neck folds back. The legs still
        apply travel, rate and self-clearance limits to the resulting pose.
        """
        active = abs(head[2]) < 1.18 and abs(head[3]) < .22
        neck, pitch, total = (.985, .77, .265) if compact else (.93, .74, .23)
        want = neck if active else .40 if yielding else 0.
        self.tuck += max(-dt, min(1.6 * dt, want - self.tuck))
        shift = max(0., min(self.tuck, head[1] + pitch, neck - head[0]))
        head[0] += shift
        head[1] -= shift
        if active:
            head[0] = max(head[0], self.tuck)
            if head[0] > .72:
                head[1] = min(head[1], total - head[0])
            if yielding:
                head[2] = 0.

    def observe(self, d, p):
        view = getattr(p, "camera_view", None)
        if view is not None and d.cfg.get("watch_steps", 0.) >= .5:
            # Once a camera has been reported, a missing packet cannot
            # turn this back into a simulation with no exposure clock.
            stamp, bearing = view
            self.camera_stamp = stamp if stamp <= p.t and math.isfinite(bearing) else -math.inf
            if d.cfg.get("edge_glance", 0.) >= .5:
                self._edges(p)
        # A first glimpse can warrant braking. It cannot start a social
        # interaction or tell us who, if anyone, is talking.
        if d.cfg["watch_route"] >= .5:
            cues = getattr(p, "occlusions", ())
            if d.cfg["turn_care"] >= .5:
                cues = (*cues, *getattr(p, "perimeter", ()))
                if d.cfg["settle_turn"] >= .5:
                    self.close_bodies = tuple((a, stamp) for a, stamp in getattr(p, "close_bodies", ())
                                              if 0 <= p.t - stamp <= LOST and math.isfinite(a))
            self.occlusions = tuple((a, stamp) for a, stamp in cues
                                    if 0. <= p.t - stamp <= LOST and math.isfinite(a))
        for s in (*p.seen, *getattr(p, 'glimpses', ())):
            if s.kind != "person":
                continue
            stamp = getattr(s, "captured", None)
            stamp = p.t if stamp is None else stamp
            if not -.02 <= p.t - stamp <= LOST:
                continue
            angle = d.yaw + s.bearing
            pos = d.pos + s.distance * np.array([math.cos(angle), math.sin(angle)])
            if s.id not in self.paths:
                self.paths[s.id] = PersonPath()
            path = self.paths[s.id]
            path.observe(pos, stamp, s.sd)
            path.room = max(d.cfg["personal_space"], .60 if s.size == "small" else 0.)
        for name, path in list(self.paths.items()):
            if not path.samples or p.t - path.samples[-1][0] > LOST:
                del self.paths[name]

    def _edges(self, p):
        """Allow one pause per side encounter. Never infer a safe distance."""
        stamp = self.camera_stamp
        if not 0. <= p.t - stamp <= LOST or stamp <= self.edge_frame:
            return
        self.edge_frame = stamp
        # Recognition may redeliver an exposure on several decision ticks.
        # A continuing sighting delays rearming but cannot extend the pause.
        angles = []
        for angle, capture in getattr(p, "partial_bearings", ()):
            if capture != stamp or not .35 < abs(angle) < 1.85:
                continue
            side = 1 if angle > 0. else -1
            if stamp - self.last_edge[side] > 1.05:
                angles.append(angle)
            self.last_edge[side] = stamp
        if angles:
            aim = 0. if len(angles) > 1 else max(-.80, min(.80, .72 * angles[0]))
            self.edge_hint = stamp, aim

    def before_walk(self, d, t, forward):
        """Scan while stationary before the first step of a continuous request.

        Time alone cannot clear a real camera that has not delivered a new
        image. Abstract perceptions omit the camera clock. A crossing yield
        leaves the current request intact, but cancelling it loses this scan.
        """
        if not forward:
            self.departure = None
            self.waiting = False
            return None
        if self.departure is None:
            self.departure = t
        age = t - self.departure
        stamp = self.camera_stamp
        self.waiting = (age < self.DEPARTURE - 1e-6 or
                        (stamp is not None and stamp < self.departure + .15))
        captured, direction = self.edge_hint
        if not self.waiting and t >= self.until + .32 and 0. <= t - captured <= LOST:
            self.waiting = True
            return direction
        if age >= 1.68 and d._cmd[0] <= .05:
            return None
        # First look left then right. By the return to centre the gait
        # has started. Narrow the continuing scan to limit head overhang.
        aim = .83 * math.sin(math.pi * (age + .56) / 1.12)
        if age > 1.68:
            aim = .48 * math.sin(math.pi * (age - 1.68) / 1.4)
        if age > self.DEPARTURE:
            aim = self.side_look(d, t, aim)
        # The head's corners project farther forward when turned sideways.
        return 0. if t < self.until + .32 else aim

    def side_look(self, d, t, ordinary):
        """Keep a recent lateral sighting in view over a missed exposure.

        Only remember a side and the original capture time. The cue cannot
        start a walk, turn the base, or assign attention to a speaker.
        """
        c, s = math.cos(d.yaw), math.sin(d.yaw)
        best = 2.8
        for path in self.paths.values():
            stamp, last = path.samples[-1]
            dx, dy = last - d.pos
            ahead, across = c*dx + s*dy, c*dy - s*dx
            distance = math.hypot(dx, dy)
            if (0. <= t - stamp < LOST and .05 < ahead < 1.4 and abs(across) > .25
                    and distance < best):
                # Aim slightly inside the bearing so the route stays in view.
                angle = min(.67, .78 * math.atan2(abs(across), ahead))
                self.side_cue = stamp, math.copysign(angle, across)
                best = distance
        stamp, aim = self.side_cue
        return aim if 0. <= t - stamp <= 1.05 else ordinary

    def stale(self, t):
        # The live adapter sends -inf until the first processed exposure.
        # Abstract sensor simulations never supply an exposure clock.
        return self.camera_stamp is not None and not 0. <= t - self.camera_stamp <= .65

    def glance(self, p, rate, *, confirm=False):
        """Return a direction to look and whether the pivot should wait.
        A request that ends cannot be stored and executed later.
        """
        side = 0 if abs(rate) < .35 else (1 if rate > 0 else -1)
        if side != self.scanning:
            self.scanning, self.scan_start = side, p.t
            self.last_aimed = None
            self.leading = False
        if not side:
            return 0, False
        view = getattr(p, "camera_view", None)
        if self.stale(p.t) or (view is None and self.camera_stamp is not None):
            self.last_aimed = None
            self.leading = False
            return side, True
        if view is None:  # simulation with abstract senses and no exposure clock
            return side, p.t - self.scan_start < .60
        stamp, bearing = view
        # First look well into the turn. As the trunk catches up, the
        # exposure must still point ahead of it in the requested direction.
        was_leading = self.leading
        lead = .12 if was_leading else .50
        self.leading = ready = (self.scan_start <= stamp <= p.t and p.t - stamp <= .65
                                and lead <= side * bearing <= math.pi/2)
        # A single missed detection on the first look can give the
        # legs time for a full step into a person. Require another picture
        # in the same sector before the first planned step.
        if confirm:
            previous = self.last_aimed
            self.last_aimed = stamp if ready else None
            self.leading = (ready and previous is not None and 0. <= stamp - previous <= .65
                            and (stamp > previous or was_leading))
        # After a warning, one missed detection is weak evidence of
        # clearance. Count distinct images aimed into the intended turn.
        if ready and side in self.recheck:
            last, count = self.recheck[side]
            if stamp > last:
                count = count + 1 if stamp - last <= .65 else 1
                self.recheck[side] = stamp, count
            if count < 3:
                return side, True
            del self.recheck[side]
        return side, not self.leading

    def turn_blocked(self, d, t, rate, *, remember=False):
        """The front of the head sweeps sideways even during a pivot.
        Check which side it would move into. Occupancy is uncertain, so
        include a near-front band but leave the opposite turn available.
        """
        if abs(rate) < 1e-6:
            return False
        if self.stale(t):
            return True
        side = 1 if rate > 0. else -1

        def toward(bearing):
            # Looking across a person can put the bill just beyond them.
            # The base still has to turn through the occupied direction.
            return any(math.cos(a) > -.4 and side * math.sin(a) > -.10
                       for a in (bearing, bearing - d.bill_angle))

        risk = any(0 <= t - stamp <= LOST and toward(a)
                   for a, stamp in (*self.occlusions, *self.close_bodies))
        for path in self.paths.values():
            stamp, last = path.samples[-1]
            age = t - stamp
            if not 0 <= age <= LOST:
                continue
            # A fresh close position suffices even if a noisy velocity
            # estimate predicts the person will leave the swept area.
            for xy in (last, last + (age + .35)*path.velocity):
                dx, dy = xy - d.pos
                margin = (.45 + min(.15, path.sd) if d.cfg.get("settle_turn", 0.) >= .5
                          else .42 + min(.08, path.sd))
                if math.hypot(dx, dy) <= margin and toward(math.atan2(dy, dx) - d.yaw):
                    risk = True
                    break
        if risk and remember:
            self.turn_until[side] = t + .50
            self.recheck[side] = t, 0
            if self.scanning == side:
                self.leading = False
        return risk or t < self.turn_until[side]

    def blocked(self, d, t, vx, vy, *, remember=True):
        speed = math.hypot(vx, vy)
        if speed < 1e-6:
            return False
        c, s = math.cos(d.yaw), math.sin(d.yaw)
        walk = np.array([vx*c - vy*s, vx*s + vy*c])
        # A cropped body carries no reliable range. Don't walk toward it,
        # but do allow a step away, including the port's final adjustment.
        hidden = any(0. <= t - stamp <= LOST and vx*math.cos(a) + vy*math.sin(a) > .25 * speed
                     for a, stamp in self.occlusions)
        if self.stale(t) and (vx >= 0. or abs(vy) > 1e-9):
            hidden = True
        if d.cfg.get("watch_steps", 0.) >= .5 and vx > 0.:
            direction = walk / speed
            if any(path.entering(t, d.pos, direction) for path in self.paths.values()):
                hidden = True
        if d.cfg.get("room_ahead", 0.) >= .5 and vx > .01:
            # A nearly full frame can put the torso at the edge even if
            # the detection box doesn't quite reach the image boundary.
            hidden |= any(0. <= t - stamp <= LOST and vx*math.cos(a) + vy*math.sin(a) > .20 * speed
                          for a, stamp in (*self.occlusions, *self.close_bodies))
            for path in self.paths.values():
                stamp, last = path.samples[-1]
                offset = last - d.pos
                distance = math.hypot(*offset)
                if (0. <= t - stamp <= LOST and .02 < float(offset @ walk) / speed < .65 and distance < .95
                        and (len(path.samples) == 1 or float(path.velocity @ offset) < -.06 * distance)):
                    hidden = True
                    break
        if hidden or any(path.conflicts(t, d.pos, walk, path.room) for path in self.paths.values()):
            if remember:
                self.until = t + TAIL
                self.toward = walk / speed
            return True
        # Suppress rapid start-stop cycles, never latch an escape in the
        # opposite direction or start walking when the request disappears.
        return t < self.until and float(walk @ self.toward) > .4 * speed
