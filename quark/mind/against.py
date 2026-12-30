"""Standing against something, and noticing it (generation 22; decider ``gives_way``).

Until generation 20 the furniture of the simulated house let the robot through. Since it is solid (quark/grow.py ``solid_house``) one sees what its ways are worth. 768 errands by 96 robots nobody had
used (``python -m quark.wall_trials``): 2,083 times it came against furniture, 66 in 100 because its map had nothing there (on all twelve maps the kitchen counter was 40 to 130 cm too short; its way led
through the missing end, and there it walked on the spot against the wood for up to 40 s), 23 because it was not where it thought, by 19 cm in the middle, 11 where it knew better. Of 45 falls 18
were against furniture, half of those among a chair's legs, 19 on the strip in the kitchen's doorway, and 13 of these in the very step back and aside that was to free it.

So: its map has things as long as it has seen them (where.py ``whole``), its ways keep off them where there is room (skills.py ``way``), and it notices when it has met something all the same. It has no
feeler, and needs none. What it meets first is nearly always its beak, and the servo that leans its head to the side, which has nothing to do otherwise, feels that: its load changes by more than 1.3% of
its strength in 9 touches of 10, and in 1 of 10 when it was held up by something else. And its own reckoning (the feet, robot/feel.py) says how far it gets: free, it makes half to two thirds of what is asked of it;
against something, next to nothing. Either alone is wrong too often; both together: something stands there. It stands for a moment, remembers the place, and plans its way anew, and that turns it away
on the spot, gently. (A step back first is what one would expect. On the strip, which it can take for a thing, 4 in 100 of those end in a fall; of the turns away beside a wall, a counter, a chair and a
table's leg 1 in 1,152 did.) What it has touched in line with a wall or a counter that it knows is the rest of that: such things go on.

768 errands, 96 other robots, without and with all this: falls 32 and 12, times against something 2,500 and 627, errands done 653 and 685, 48.2 and 47.2 s each."""

from __future__ import annotations

import math

import numpy as np

TAU = 0.4  # s: over which it compares what was asked and what it made
LATE = 12  # steps: so much later the legs do what is asked
LEAST, SHARE = 0.09, 0.25  # m/s asked, and the share of it below which it is held up
LEANS, NECK, LATELY = 8, 0.013, 1.0  # the servo that leans the head (robot/shape.py: the ninth), by how much of its strength its load has to change to say that it has met something, and for how long that counts, s
NODS, HARD, BLIND = 5, 0.5, 1.0  # the two that nod: with more than this in one of them its head has met its own back (looking up in a hurry), and for a second the ninth says nothing
AHEAD = 0.17  # m from its middle: where it touches things (its beak: 14 to 18 cm)
HOLD_S = 0.3  # s: it stands, before it turns away
GENTLY, SOFT_S = 0.8, 2.5  # rad/s: no turn on the spot is faster than this for so many s after, nor where it stands close to things by its map (2 falls in 768 instead of 5, eight robots that fall easily)
HUNG_S = 2.5  # s of getting nowhere without feeling anything: hung by a foot (a strip in a doorway, a rug's edge)
SPUN, SPUN_S, ROUND_S = 0.6, 0.5, 8.0  # rad/s asked of a turn on the spot, and for so many s it hardly turns: its beak is in the way; s: for so long at the most it goes the other way round
BACK_V, BACK_S = 0.10, 0.9  # m/s, s: the step back, when it cannot turn either way
MORE = 0.30  # m: so much further than where it touched it such a thing is taken to go on
LONG = ("wall", "counter", "sofa", "bookshelf", "banister", "stairs_up")  # things that may go on further than it has seen
ON, BAND = 1.3, 0.16  # m: by so much at the most; so far off their line it is still they


class Against:
    def __init__(self):
        self.was = self.yaw = None
        self.clear()
        self.usual, self.neck, self.met_t, self.nod_t = 0.0, 0.0, -1e9, -1e9  # what the ninth servo has carried of late, and how much that changes; when it last met something; when its head last met its back
        self.hold_t = -1e9  # until when it stands
        self.soft_t, self.close, self.n = -1e9, False, 0  # until when it turns gently; does it stand close to something; steps
        self.back_t = -1e9  # until when it steps back
        self.other, self.other_t = 0.0, -1e9  # the side (1 left, -1 right) to which it cannot turn, and until when it goes the other way round
        self.posts: list[tuple] = []  # places where it has met something that is not on its map: (x, y)
        self.felt: list[tuple] = []  # the same, and what lies between two of them: the map to plan on has it (skills.py ``ground``)
        self.longer: dict[str, tuple] = {}  # things that go on further than it knew: how it had them before
        self.log: list[tuple] = []  # (when, where)

    def forget(self, d) -> None:
        """There is no way left with all that: then some of it was no furniture."""
        for i, (pos, box) in self.longer.items():
            if i in d.tracks:
                d.tracks[i].pos, d.tracks[i].box = pos, box
        self.posts, self.felt, self.longer, d._shapes = [], [], {}, (0, None, None)
        if hasattr(getattr(d, "walked", None), "met"):
            d.walked.forget()

    def feel(self, t: float, dt: float, load, lean: float) -> None:
        x = float(load[LEANS])
        if max(abs(float(load[k])) for k in (NODS, NODS + 1)) > HARD or abs(lean) > 0.05:
            self.nod_t = t
        change = 0.0 if t - self.nod_t < BLIND else abs(x - self.usual)
        self.usual += dt / 0.5 * (x - self.usual)
        self.neck += dt / 0.06 * (change - self.neck)
        if self.neck > NECK:
            self.met_t = t

    def step(self, d, p, cmd: np.ndarray, load=None, *, stopped: bool = False) -> np.ndarray:
        """Once a step, with what the legs are to be asked for: the same, or to stand."""
        t, k = p.t, d.dt / TAU
        c, s = math.cos(d.yaw), math.sin(d.yaw)
        v = np.zeros(2) if self.was is None else d.pos - self.was
        self.was = d.pos.copy()
        if float(np.hypot(*v)) < 0.02:  # (further than that at once is no step: it has seen where it is)
            self.made = self.made + k * (np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]]) / d.dt - self.made)
        self.want = self.want + k * (self.asked[0] - self.want)
        self.spun += k * ((0.0 if self.yaw is None else (d.yaw - self.yaw + math.pi) % (2 * math.pi) - math.pi) / d.dt - self.spun)
        self.yaw = d.yaw
        self.spin += k * (self.turns[0] - self.spin)
        if load is not None:
            self.feel(t, d.dt, load, float(cmd[6]))
        if stopped or d.down or getattr(getattr(d.body, "kick", None), "phase", ""):
            self.hold_t = self.back_t = -1e9
            self.other = 0.0
            self.clear()
            if stopped:
                # Keep the controller's smooth deceleration. No pending turn or reverse may override it or resume later.
                return cmd
        elif t < self.hold_t or t < self.back_t:
            cmd = cmd.copy()
            cmd[:3] = 0.0 if t < self.hold_t or p.edge_behind is not None else -BACK_V, 0.0, 0.0
            self.clear()
        else:
            n = float(np.hypot(*self.want))
            held = n > LEAST and float(np.hypot(*cmd[:2])) > 0.06 and self.want[0] > 0.0 and float(self.made @ self.want) < SHARE * n * n
            self.slow_t = None if not held else t if self.slow_t is None else self.slow_t
            if held and (t - self.met_t < LATELY or t - self.slow_t > HUNG_S):
                self.touched(d, t, self.want / n)
            else:
                held = abs(self.spin) > SPUN and abs(float(cmd[2])) > SPUN and n < LEAST and self.spun * self.spin < SHARE * self.spin**2
                self.turn_t = None if not held else t if self.turn_t is None else self.turn_t
                if held and t - self.turn_t > SPUN_S and self.met_t > self.turn_t:
                    self.log.append((t, *d.pos))
                    self.round(t)
        if t < self.back_t and d.cfg.get("checks_behind", 0.0) > 0.5 and (
                p.edge_behind is not None or d._reverse_blocked(t) or
                (d.crossings and d.crossings.blocked(d, t, -BACK_V, 0.0))):
            # Cancel even on the tick that scheduled the maneuver. One missing report must not restart it.
            self.hold_t, self.back_t = max(self.hold_t, self.back_t), -1e9
            cmd = cmd.copy()
            cmd[:3] = 0.0
        still = float(np.hypot(*cmd[:2])) < 0.08
        if self.other and (not still or float(cmd[2]) * self.other < 0.0 or t > self.other_t):  # (by now this is the shorter way, or it walks)
            self.other = 0.0
        if self.other and abs(float(cmd[2])) > 0.0:
            cmd = cmd.copy()
            cmd[2] = -self.other * GENTLY
        elif still and abs(float(cmd[2])) > GENTLY:
            self.n += 1
            if self.n % 10 == 1:
                self.close = d.cfg["skills"] > 0.5 and float(d.skills.ground(d, t, people=False).room(d.pos)[0]) < 0.0
            if self.close or t < self.soft_t:
                cmd = cmd.copy()
                cmd[2] = math.copysign(GENTLY, cmd[2])
        self.asked, self.turns = [*self.asked[1:], np.array(cmd[:2], dtype=float)], [*self.turns[1:], float(cmd[2])]
        return cmd

    def round(self, t: float) -> None:
        """It wants to turn on the spot, and its beak is in the way: then the other way round. If there is something on that side as well, straight back to where it came from. (Of its steps aside and back
        more ended in a fall than of all the rest together: four of five.)"""
        self.soft_t = t + SOFT_S
        if self.other:
            self.other, self.back_t = 0.0, t + BACK_S
        else:
            self.other, self.other_t = math.copysign(1.0, self.spin), t + ROUND_S
        self.clear()

    def clear(self) -> None:
        """What was asked of its legs lately, what they made of it, the same of its turning, and since when that has been next to nothing."""
        self.asked, self.want, self.made, self.slow_t = [np.zeros(2)] * LATE, np.zeros(2), np.zeros(2), None
        self.turns, self.spin, self.spun, self.turn_t = [0.0] * LATE, 0.0, 0.0, None

    def touched(self, d, t: float, u: np.ndarray) -> None:
        c, s = math.cos(d.yaw), math.sin(d.yaw)
        at = d.pos + AHEAD * np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])
        self.log.append((t, *at))
        self.note(d, at)
        self.hold_t, self.soft_t, self.met_t = t + HOLD_S, t + SOFT_S, -1e9
        d._shapes = (0, None, None)
        if d.cfg["skills"] > 0.5:
            d.plan.route, d.plan.plan_t = None, -9.0

    def note(self, d, at: np.ndarray) -> None:
        best = None
        if hasattr(getattr(d, "walked", None), "met"):  # (a floor that it knows by having walked on it: trodden.py)
            d.walked.met(at)
        for k in d.tracks.values():
            if k.kind == "obstacle" and k.solid and k.box and k.size in LONG:
                over = np.abs(at - k.pos) - np.asarray(k.box)
                for a in (0, 1):
                    if 0.0 < over[a] < ON and over[1 - a] < BAND and (k.box[a] >= k.box[1 - a] or k.size in ("counter", "stairs_up")) and (best is None or over[a] < best[0]):
                        best = (float(over[a]), k, a)
        if best is None:
            self.posts.append((float(at[0]), float(at[1])))
            self.felt += [(0.5 * (q[0] + self.posts[-1][0]), 0.5 * (q[1] + self.posts[-1][1])) for q in self.posts if math.hypot(q[0] - at[0], q[1] - at[1]) < 0.5]  # (and between two such places near one another there is no way through either)
            return
        over, k, a = best
        self.longer.setdefault(k.id, (k.pos.copy(), tuple(k.box)))
        side, box, pos = math.copysign(1.0, at[a] - k.pos[a]), list(k.box), k.pos.copy()
        more = over + MORE
        pos[a] += side * more / 2
        box[a] += more / 2
        if hasattr(getattr(d, "walked", None), "met"):  # (how wide it is, it has only from its sheet, and that may hang on its narrow end: here it has met its side. With the wrong width drawn on along
            # the whole counter, there was no way left past it)
            e, s = 1 - a, 1.0 if d.pos[1 - a] > at[1 - a] else -1.0
            far, near = pos[e] - s * box[e], pos[e] + s * box[e]
            if s * (near - at[e]) > 0.0 and s * (at[e] - far) > 0.1:
                pos[e], box[e] = (far + at[e]) / 2, abs(at[e] - far) / 2
        k.pos, k.box = pos, tuple(box)
