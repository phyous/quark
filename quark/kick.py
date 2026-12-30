"""Kicking a ball: walk up to it, stop, look down at it, swing, stand (see duck/kick.py for swings).

A swing is a table, not a network: where the leg servos go, a line every tenth of a second, and eight gains that answer leaning over. It sends the ball
the way the robot faces, at the speed it was searched for, if the ball lies within a centimetre or two of its place in front of the foot.
Bringing it there is the work, and is done here with the walking legs:

    walk    to a point a third of a metre behind the ball, round it if need be, eyes on it
    creep   up to it, facing the way it is to go, sideways as much as is needed; the head goes down until the ball is in the picture before the toes
    look    stand still for a moment and look again; not in its place: creep once more
    swing   and stand; then the walking policy goes on

Everything is worked out from what the robot has: the picture (25 a second, late, one or two centimetres out), its feel for its own
movement, its gyro.  ``ask`` starts it; ``phase`` is "" when it is over and ``log`` says how it went.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .steer import Keeper, Steer, wrap

WALK = dict(
    behind=0.32,  # m: where it lines up, behind the ball
    clear=0.27,  # m: how far its middle keeps from the ball on the way round
    fast=0.26, creep=0.12,  # m/s
    near_k=1.6, side_k=2.0, side=0.10,  # per second; m/s
    ahead=(-0.012, 0.030), across=0.010, turned=0.05,  # m, m, rad: near enough to stop
    inside=0.0,  # m: it brings the ball this much nearer to its middle than the swing's place: a ball too far out is caught by the corner of the foot and goes wide, one too far in is not
    slack=1.4,  # and near enough to swing, in these
    still=0.5,  # s of standing before the second look counts
    least=(0.04, 0.05, 0.35),  # m/s, m/s, rad/s: what the legs still answer
    drift=(0.10, 0.10),  # s: how much further it goes once told to stop, in seconds of what it was doing
    lost=0.6,  # s without the ball in the picture, close to where it should lie: it is not there
    patience=25.0,  # s: then it gives up
    square=False,  # does it wait five centimetres short of its place until it is turned the right way too, and not only beside it? With generation 21's legs: one that still turns with the ball at its toes walks into it
)


SLOWS = 0.31  # m/s^2: how a rolling ball of the house's loses its speed


class Kicker:
    def __init__(self, path: str | Path, seed: int = 0):
        from duck import kick as K

        self.K, d = K, json.loads(Path(path).read_text())
        self.name, self.legs = Path(path).stem, d.get("legs")
        self.rest, self.look = np.array(d["rest"]), np.array(d["look"])
        self.swings = sorted(d["swings"], key=lambda s: s["speed"])
        self.left_top = d.get("left_top", 9.0)  # m/s: the hardest the left foot kicks
        self.inside = d.get("inside", WALK["inside"])
        self.rng = np.random.default_rng(seed + 70_000)  # its own draws: those of the walking robot stay as they are
        self.phase, self.log, self.lag, self.cfg = "", [], int(self.rng.integers(0, 4)), dict(WALK, **{**d.get("walk", {}), "inside": self.inside})  # (the way to the ball belongs to the legs too)
        self.looks, self.foot, self.t, self.wanted = 0, 0, 0.0, None

    def belongs(self, policy: str | Path) -> None:
        """A table is searched from the way one set of legs arrives at a ball; with others it aims worse and kicks softer (generation 21, 2026-12-23: v3 with
        the next legs 14 degrees rms for 8, a fifth softer). So from table v4 on the table names its legs, and those legs their table; a wrong pair is refused."""
        policy = Path(policy)
        side = policy.with_suffix(".json")
        wants = json.loads(side.read_text()).get("kick") if side.exists() else None
        if self.legs and hashlib.sha256(policy.read_bytes()).hexdigest() != self.legs["sha"]:
            raise ValueError(f"the kick's table {self.name} belongs to the legs {self.legs['name']}, not to {policy.name}")
        if wants and wants != self.name:
            raise ValueError(f"the legs {policy.name} kick with the table {wants}, not with {self.name}")

    def fit(self, body) -> None:
        from duck import getup as G

        self.lo, self.hi = G.reach(body.env.L.actuator_names)
        self.lo[10], self.hi[1] = max(self.lo[10], -math.radians(15)), min(self.hi[1], math.radians(15))  # the thighs keep off the body
        self.home = np.asarray(body.env.default_actuator, dtype=np.float64).reshape(-1)[:14].copy()
        if body.getup:
            self.lag = body.getup.lag

    # ---- asking

    def ask(self, body, way: float, speed: float = 0.9, ball=None, foot: int = 0) -> None:
        """Kick the ball the way ``way`` (rad, in the world) at ``speed`` (m/s). ``ball``: where it is thought to be (x, y), if not where it is.
        ``foot``: 1 left, -1 right, 0 whichever is nearer. A robot that is lying down does not begin (``log`` says "down")."""
        if not body.has_ball or body.getup and body.getup.phase or body.collapsed or body.t < body.down_until:
            self.log.append(dict(how="down" if body.has_ball else "no ball", seconds=0.0, looks=0))
            return
        self.wanted = None  # whoever asked may write the time here at every step (body.t): when that stops, so does the walk up to the ball
        self.way, self.speed, self.foot = way, speed, foot
        if foot > 0:
            self.speed = speed = min(speed, self.left_top)
        self.pick = self.blend(speed / self._strength(body))
        self.place = self.pick["place"]
        at = body.ball_state()[:2] if ball is None else np.asarray(ball, dtype=np.float64)
        self.sense = self.K.BallSense(1, self.rng)
        self.sense.start(np.ones(1, bool), self._from(body, at)[None], np.zeros((1, 2)))
        self.phase, self.t, self.stood, self.looks, self.asked, self.lined = "walk", 0.0, 0.0, 0, np.zeros(3), False
        self.kept = body.pace
        self.steer = Steer(self.kept.steer.half if isinstance(self.kept, Keeper) and self.kept.steer is not None else math.inf)  # (as the robot steers otherwise)
        if body.pace is not None:
            body.pace = Keeper(body.pace.lo, body.pace.hi, body.pace.dt)
            body.pace.steer = self.steer

    @staticmethod
    def speed_for(far: float) -> float:
        """How fast a ball must leave to roll ``far`` metres (over boards)."""
        return math.sqrt(2.0 * SLOWS * max(far, 0.0))

    def _strength(self, body) -> float:
        """What the weakest leg servo can do now against a cool one on a full battery, from the supply's volts and the servos' own thermometers."""
        return 1.0 if body.power is None else float(np.clip(body.power.torque_scale()[self.K.LEGS].min() / 0.96, 0.5, 1.0))

    def blend(self, speed: float) -> dict:
        """The swing for a speed: a mixture of the two in the table that lie either side of it."""
        S = self.swings
        v = min(max(speed, S[0]["speed"]), S[-1]["speed"])
        b = next(s for s in S if s["speed"] >= v)
        a = S[max(S.index(b) - 1, 0)]
        q = (v - a["speed"]) / (b["speed"] - a["speed"]) if b is not a else 0.0
        return {k: (1 - q) * np.array(a[k]) + q * np.array(b[k]) for k in ("knots", "gain", "aim", "place")}

    def stop(self, body, how: str) -> None:
        self.log.append(dict(how=how, seconds=round(self.t, 2), looks=self.looks))
        self.phase = ""
        body.pace = self.kept
        if body.pace is not None:
            body.pace.reset()

    def _from(self, body, xy) -> np.ndarray:
        """A place on the floor as the robot has it: ahead and to the left of its middle."""
        d, y = np.asarray(xy) - body.env.qpos[0, :2], body._yaw()
        c, s = math.cos(y), math.sin(y)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])

    # ---- walking up to it

    def _see(self, body) -> tuple[np.ndarray, float]:
        """What the picture and its own movement say of the ball: (where, how far the asked way is to its left)."""
        env, d = body.env, body._data
        z = body.ball_state()
        seen = self.K.in_picture(d.site_xpos[body._head], d.site_xmat[body._head].reshape(3, 3), z[:3])
        self.sense.step(self._from(body, z[:2])[None], env.balance[:, 3:5], body._obs[:, 2], np.array([seen]))
        return self.sense.p[0], wrap(self.way - body._yaw())

    def _clear_to_kick(self, body) -> bool:
        """Check the forward step and the intended line of the kick. Both
        use the same short probe as the standing check, in body coordinates.
        A warning during the scan can expire before the foot is lifted.
        """
        if not getattr(body, "watch_route", False):
            return True
        guard = getattr(body, "allow_adjustment", None)
        angle = self.way - body._yaw()
        if guard and guard(body.t, .1, 0.) and guard(body.t, .1 * math.cos(angle), .1 * math.sin(angle)):
            return True
        self.stop(body, "route blocked")
        return False

    def command(self, body) -> np.ndarray:
        """Once a step while walking up: what to ask of the legs and the head."""
        c, dt = self.cfg, body.dt
        self.t += dt
        if self.wanted is not None and body.t - self.wanted > 0.5:
            self.stop(body, "called off")
            return np.zeros(7)
        # The kicker supplies its own walking commands. Recheck before
        # committing to a swing, which cannot safely be interrupted halfway.
        guard = getattr(body, "allow_adjustment", None)
        watching = getattr(body, "watch_route", False)
        if watching and not guard:
            self.stop(body, "route blocked")
            return np.zeros(7)
        if guard and not guard(body.t, .1 if self.phase == "look" and not watching else 0., 0.):
            self.stop(body, "called off")
            return np.zeros(7)
        if self.phase == "look" and not self._clear_to_kick(body):
            return np.zeros(7)
        p, psi = self._see(body)
        co, si = math.cos(psi), math.sin(psi)
        b = np.array([co * p[0] + si * p[1], -si * p[0] + co * p[1]])  # the ball from here, along the asked way and to the left of it
        r = -b  # and here from the ball
        if not self.foot:
            self.foot = -1 if r[1] >= 0 or self.speed > self.left_top else 1  # standing to the left of its line it kicks with the right foot
        x0, y0 = self.place[0], self.foot * (self.place[1] - c["inside"])
        far = float(np.hypot(*p))
        self.steer.feel(body._yaw(), dt, float(self.asked[2]))
        ex, ey = b[0] - x0, b[1] - y0
        if self.phase == "walk" and -0.55 < r[0] < -x0 and abs(ey) < (0.28 if self.lined else 0.16) and abs(psi) < (0.25 if self.lined else 0.6):
            self.phase = "creep"  # (lined up but to one side of it: the rest of the way across is stepped sideways)
        if self.phase == "walk":
            to, _here = self._round(r, np.array([-c["behind"], -y0])), False
            step = to - r
            d = float(np.hypot(*step))
            if to[0] == -c["behind"] and d < 0.10 or self.lined:  # there: turn the way it is to go
                self.lined = d < 0.25
                go = np.array([0.0, 0.0, self.steer.ask(self.way, 1.6, walking=False)])
            else:
                head = self.way + math.atan2(step[1], step[0])
                off = wrap(head - body._yaw())
                go = np.array([0.0 if abs(off) > 0.7 else min(c["fast"], 0.10 + 0.8 * d) * max(0.3, math.cos(off)), 0.0, self.steer.ask(head, 1.6 if abs(off) > 0.7 else 1.0, walking=abs(off) <= 0.7)])
        elif self.phase == "creep":
            go = self._creep(ex, ey, psi, c)
            sx, sy = ex - self.asked[0] * c["drift"][0], ey - self.asked[1] * c["drift"][1]
            if c["ahead"][0] < sx < c["ahead"][1] and abs(sy) < c["across"] and abs(psi) < c["turned"]:
                if not self._clear_to_kick(body):
                    return np.zeros(7)
                self.phase, self.stood, go = "look", 0.0, np.zeros(3)
            elif b[0] < 0.0 or abs(ey) > 0.32 or b[0] > 0.8:  # it got past it, or the ball rolled away
                self.phase, self.lined = "walk", False
        else:  # look
            go = np.zeros(3)
            self.stood += dt
            if self.stood >= c["still"]:
                self.looks += 1
                k = c["slack"] * (1.0 + 0.25 * max(self.looks - 2, 0))
                if c["ahead"][0] * k < ex < c["ahead"][1] * k and abs(ey) < c["across"] * k and abs(psi) < c["turned"] * k:
                    self._begin(body, (ex, b[1] - self.foot * self.place[1], psi))
                else:
                    self.phase = "creep"
        if self.t > c["patience"] and self.phase != "swing":
            self.stop(body, "gave up")
        elif self.phase in ("creep", "look") and self.sense.age[0] > c["lost"]:  # it ought to be in the picture, and is not
            self.stop(body, "lost it")
        if watching and not self.phase:
            # On a timeout the phase has already been cleared, so the guard
            # below would otherwise skip the last nonzero step.
            return np.zeros(7)
        self.asked = np.clip(go, body._lo[:3], body._hi[:3])
        turn = getattr(body, "allow_turn", None)
        if self.phase in ("creep", "walk") and (
                (guard and not guard(body.t, *self.asked[:2])) or
                (turn and not turn(body.t, self.asked[2]))):
            self.stop(body, "route blocked" if watching else "called off")
            return np.zeros(7)
        return np.concatenate([self.asked, self._gaze(body, p, far)])

    def _creep(self, ex, ey, psi, c) -> np.ndarray:
        """Towards its place. What is out by more than it may be is asked for firmly enough that the legs do it: told to go at 1 cm/s they stand still."""
        least = lambda v, out, m: math.copysign(max(abs(v), m), v) if out else v
        along = min(c["near_k"] * ex, c["creep"])
        if abs(ey) > 1.5 * c["across"] or c["square"] and abs(psi) > 1.5 * c["turned"]:  # first beside its place, then into it
            along = min(along, c["near_k"] * (ex - 0.05))
        along = least(along, not c["ahead"][0] < ex < c["ahead"][1], c["least"][0]) if along > 0 else max(along, -0.03)  # (these legs fall when they step backwards and sideways at once)
        across = least(max(-c["side"], min(c["side"], c["side_k"] * ey)), abs(ey) > c["across"], c["least"][1])
        turn = least(self.steer.ask(self.way, 1.0), abs(psi) > c["turned"], c["least"][2])
        co, si = math.cos(psi), math.sin(psi)
        return np.array([co * along - si * across, si * along + co * across, turn])

    def _round(self, r, q) -> np.ndarray:
        """The next point on the way from ``r`` to ``q`` (both from the ball) that keeps clear of it."""
        c = self.cfg["clear"]
        s = q - r
        k = max(0.0, min(1.0, -float(r @ s) / max(float(s @ s), 1e-9)))
        if np.hypot(*(r + k * s)) > c * 0.97:
            return q
        a, to = math.atan2(r[1], r[0]), math.atan2(q[1], q[0])
        turn = wrap(to - a)
        a += math.copysign(min(abs(turn), 0.6), turn)
        return (c + 0.06) * np.array([math.cos(a), math.sin(a)])

    def route(self, xy, ball, way: float, foot: int = 0) -> list:
        """The points it will walk through from ``xy`` to the ball at ``ball`` to kick it ``way``: for whoever has to know whether there is room."""
        c, s = math.cos(way), math.sin(way)
        d = np.asarray(xy, dtype=np.float64) - np.asarray(ball)
        r, out = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]]), []
        foot = foot or (-1 if r[1] >= 0 else 1)
        q = np.array([-self.cfg["behind"], -foot * float(self.swings[0]["place"][1])])
        for _ in range(12):
            to = self._round(r, q)
            out += [r + k * (to - r) for k in (0.33, 0.67, 1.0)]
            r = to
            if r is q:
                break
        return [np.asarray(ball) + np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]]) for p in [*out, np.array([-0.105, q[1]])]]

    def _gaze(self, body, p, far) -> np.ndarray:
        """Eyes on the ball; close to it the head goes down as far as it goes."""
        if self.phase != "walk" and p[0] < 0.42:
            return np.array([*self.look[:2], 0.0, 0.0])
        y = body._yaw() + math.atan2(p[1], p[0])
        h = float(body._data.site_xpos[body._head][2]) - 0.045
        g = body.gaze_command(np.array([math.cos(y) * max(far, 0.05), math.sin(y) * max(far, 0.05), -h]))
        return np.array([g[0], g[1], g[2], 0.0])

    # ---- the swing

    def _begin(self, body, off) -> None:
        env, K = body.env, self.K
        s = self.pick
        self.knots = np.concatenate([np.zeros((1, 10)), s["knots"], np.zeros((1, 10))])
        self.gain, self.aim, self.steps = s["gain"][None], s["aim"][None], (len(self.knots) - 1) * K.KNOT + 10
        self.thought = np.array([[off[0], off[1] * -self.foot, off[2] * -self.foot]])  # as the right foot has it
        self.phase, self.i, self.target = "swing", 0, env.motor_targets[0].copy()
        self.queue = np.tile(self.target, (4, 1))
        self.up = env.balance[0, :3].copy()
        self.up0, self.gyro = self.up.copy(), body._obs[0, :3].astype(np.float64)
        self.at_swing = dict(ahead=float(off[0]), across=float(off[1]) * -self.foot, turned=float(off[2]), t=round(self.t, 2))

    def _targets(self) -> np.ndarray:
        """Where the fourteen servos are to go at this step of the swing, from the table and what the robot feels (``up``, ``gyro``)."""
        K, m = self.K, self.foot > 0  # (the table is the right foot's; the left's is its mirror image)
        flip = -1.0 if m else 1.0
        up, gy = self.up, self.gyro
        lean = np.array([[-(up - self.up0)[0], -flip * (up - self.up0)[1]]])
        spin = np.array([[gy[1], -flip * gy[0]]])
        legs = self.rest + K.pose_at(self.knots, self.i + 1) + K.balance(self.gain, lean, spin)[0] + K.aim_at(self.aim, self.thought, self.i + 1)[0]
        if m:
            s = np.array([-1.0, -1.0, -1.0, 1.0, 1.0])
            legs = np.concatenate([s * legs[5:], s * legs[:5]])
        want = self.home.copy()
        want[K.LEGS] += legs
        want[5:9] += self.look
        return np.clip(np.clip(want, self.target - K.FAST, self.target + K.FAST), self.lo, self.hi)

    def swing(self, body):
        """One step of the swing, in place of the walking policy's."""
        from duck import getup as G

        env = body.env
        self.target = self._targets()
        self.queue = np.concatenate([self.target[None], self.queue[:3]])
        body.command = np.zeros(7)
        body._apply_power()
        body._lumps.follow(*env.qpos[0, :2])
        sim = env._physics(self.queue[self.lag][None])
        env.last_force = sim.actuator_force[0].copy()
        env.last_feet = (sim.feet_vel[0].copy(), np.asarray(sim.contact[0]).copy())
        body.t += body.dt
        self.t += body.dt
        self.i += 1
        if body.power is not None:
            body.power.step(env.last_force, env.qvel[0][body._act_dof], body.dt)
        u = lambda: self.rng.uniform(-1, 1, 3)
        self.gyro = sim.gyro[0] + u() * G.NOISE["gyro"]
        self.up = G.feel_up(self.up, self.gyro, sim.accelerometer[0] + u() * G.NOISE["acc"])
        w, x, y, z = env.qpos[0, 3:7]
        if 1 - 2 * (x * x + y * y) < 0.5:
            self.stop(body, "fell")
            return None
        if self.i >= self.steps:
            self._hand_back(body, sim)
        return body.state(False)

    def _hand_back(self, body, sim) -> None:
        env = body.env
        self.stop(body, "kicked")
        env.clean_bookkeeping(np.array([True]))
        env._head_vel = None
        if body.rest is not None:
            body.rest.reset()
        env.motor_targets[0] = self.target
        env.balance[0, :3] = self.up
        env.command[0] = np.concatenate([np.zeros(3), self.look])
        body._obs = env._get_obs(sim, sim.contact)["state"]
