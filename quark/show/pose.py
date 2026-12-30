"""The whole body takes part: a player of key poses for the trunk, both soles planted (generation 21, step 1).

A piece (pieces.json) is four to eight key poses. A key says where the TRUNK is and where the HEAD looks; nothing in it is a joint angle:

    t      s from the piece's beginning                    neck   degrees, the neck drawn back (-: stretched out ahead; it goes 19 out and 63 back)
    up     mm above the easy stand (+14 to -28)            look   [to its left, up] in degrees from where YOU are: [0, 0] keeps its eyes on you
    lean   degrees, nose down (-: leaning back)            tilt   degrees, the head cocked, its top to its left
    side   mm, the trunk over to its left                  wave   {"twist": 12, "up": 5, ...}: how far each of these swings about the key, at the piece's "hz"
    roll   degrees, the trunk tipped, its top to its left  tell   nothing to the robot: what the key is for
    twist  degrees, the trunk turned to its left           ahead  mm, the weight towards its toes (0: over the middle of the soles; the toes are 51 mm ahead of that)

What a key leaves out stays as the key before had it; the first key starts from nothing, all noughts. Between two keys everything glides along one smooth curve (no jump in speed or
acceleration), and stops only where it turns round. The robot comes out of its walking crouch in the first ``begin`` seconds and goes back into it in the last ``end`` seconds, by itself.

Fifty times a second the pose is solved for the ten leg joints, with the feet where they really stand (from the joints as they were when it began), the mass kept over the middle of
the soles. The head is turned against the trunk, so that the gaze holds while the body moves. It runs on numpy and robot/shape.py alone, as the duck's own computer has them.

It takes the place of standing at ease (quark/rest.py ``Rest``) and is one itself, so nothing else has to change:

    poses = Poses.on(body)                 # body.rest is now this; asked for nothing, it does what Rest does
    poses.play("bow")                      # begins as soon as it stands quietly on level ground; if it does not within ``PATIENCE`` s, ``phase`` is "" again and ``why`` says so
    body.step(poses.command(ask))          # every step. ``ask``: the usual seven numbers; the head's four are replaced while a piece runs. A walk that is asked for ends the piece
    poses.phase                            # "" nothing, "wait", "play", "stay", "back" (into the crouch). When it is "" again: poses.why ("done", "shoved", "asked to walk", ...)
    poses.play("wag", at=1.0, size=0.7, tempo=1.2, mirror=True, you=(20, 25), stay=True)

A shove, or anything else the piece has not ordered, gives the legs back to the walking policy at once: ``why`` is then "shoved" and ``knock`` says when and which way.
On the robot's own program (robot/body.py, the emulated wires, legs v9) 240 of 240 plays ran to their end on 24 robots with nobody touching them.
What is ordered is taken off what is felt first: a wag makes 2 rad/s by itself, and rest.py takes 1.3 for a shove."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from robot.shape import Shape

from ..rest import LEGS, LEVEL, Rest

HERE = Path(__file__).resolve().parent
AXES = ("up", "lean", "side", "roll", "twist", "neck", "az", "el", "tilt", "ahead")
SIDED = np.array([1, 1, -1, -1, -1, 1, -1, 1, -1, 1.0])  # what a mirror turns round
EASY = 0.172  # m: the trunk over the floor in the easy stand: knees at about 70 degrees, room to go both ways
MID = 0.0129  # m: the middle of a sole is so far ahead of the point the leg's shape ends in
SECOND, UNSURE = 8.0, 1.0  # s
ALONG_S = 0.4  # s
BEGIN, END, BACK = 0.6, 0.6, 0.25  # s: out of the crouch, into it again, and from there over to the policy's own targets
PATIENCE, CALM = 3.0, 0.3  # s it waits for a quiet stand, s that has to last
TILT = 4.0  # degrees, any way: more is no level floor (level ones read up to 3.3, a floor of 7 at least 4.4: work/gen21/show/body/level.py)
LATE = (2, 3, 4)  # steps from an order until the trunk moves by it (40 to 80 ms, by the robot): the one that explains most counts
SLOW = 0.03  # s: and how the servos round it off
KNOCK = np.array([0.08, 0.068, 0.47, 0.52, 0.6])  # m/s ahead and sideways, rad/s of rolling, pitching and turning that nobody ordered: more is a shove (rest.py ALERT: 0.25 and 1.3
SHARE = np.array([0.15, 0.45, 0.35, 0.35, 0.35])  # of whatever is felt), on top of this share of what was ordered (a rug gives way sideways: work/gen21/show/body/ragwag.py)
HANDING = 4.0  # so many times as much is a shove while the legs are handed back to the policy (at 3.0 the quicker legs of generation 21 broke off 7 pieces in 264 in their last quarter of a second)
LEAN, OVER = 12.0, 12.0  # degrees off the lean it ordered, and a sole off the floor, both smoothed: it tips
SPARE = math.radians(3.0)  # what a leg joint keeps from its real end stop
STIFF = 39.3  # N m/rad: a servo at its factory gain (hardware/behaviour.json model.mujoco.kp)
KNEES, STRAIGHT, DEEP = (3, 12), math.radians(38.0), math.radians(100.0)  # a knee goes to 106 before the shin meets the thigh (metal-mjx duck/stops.py). The walk never asks for more than 90; a piece may
JOINT = (4.2, 90.0)  # rad/s, rad/s^2: a piece that asks a leg for more is refused by ``check``
R = math.radians


def turn(axis: int, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[[1, 0, 0], [0, c, -s], [0, s, c]], [[c, 0, s], [0, 1, 0], [-s, 0, c]], [[c, -s, 0], [s, c, 0], [0, 0, 1]]][axis], dtype=np.float64)


def about(a: float) -> np.ndarray:
    """A joint turned by so much about its own axis."""
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def solved(A: list, b: list, more: float) -> list:
    """x of (A + more on its diagonal) x = b, A symmetric and small, by Cholesky. (np.linalg.solve takes ten times as long for five unknowns, and the robot's computer has twenty milliseconds for everything.)"""
    n = len(b)
    L, x = [[0.0] * n for _ in range(n)], [0.0] * n
    for i in range(n):
        for j in range(i + 1):
            s = A[i][j] + (more if i == j else 0.0) - sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = math.sqrt(s) if i == j else s / L[j][j]
        x[i] = (b[i] - sum(L[i][k] * x[k] for k in range(i))) / L[i][i]
    for i in reversed(range(n)):
        x[i] = (x[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
    return x


def cross(a, b) -> np.ndarray:
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def vee(E) -> np.ndarray:
    return 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])


class Curve:
    """A smooth line through the keys: fifth order between two of them, no faster at a key than its neighbours allow, at rest where it turns round."""

    def __init__(self, t, y):
        self.t, self.y = np.asarray(t, dtype=np.float64), np.asarray(y, dtype=np.float64)
        h = np.diff(self.t)[:, None]
        d = np.diff(self.y, axis=0) / h
        self.v = np.zeros_like(self.y)
        if len(d) > 1:
            a, b = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
            same = d[:-1] * d[1:] > 0
            with np.errstate(divide="ignore", invalid="ignore"):
                m = (a + b) / (a / d[:-1] + b / d[1:])
            self.v[1:-1] = np.where(same, m, 0.0)

    def __call__(self, t: float) -> np.ndarray:
        T = self.t
        if t <= T[0]:
            return self.y[0].copy()
        if t >= T[-1]:
            return self.y[-1].copy()
        k = int(np.searchsorted(T, t, side="right")) - 1
        h = T[k + 1] - T[k]
        s = (t - T[k]) / h
        f = s * s * s * (10 - 15 * s + 6 * s * s)
        g0, g1 = s - s * s * s * (6 - 8 * s + 3 * s * s), -s * s * s * (4 - 7 * s + 3 * s * s)
        return (1 - f) * self.y[k] + f * self.y[k + 1] + h * (g0 * self.v[k] + g1 * self.v[k + 1])


class Piece:
    """One piece of pieces.json as a function of time: ``at(t)`` gives AXES (mm and degrees)."""

    def __init__(self, name: str, d: dict, size: float = 1.0, tempo: float = 1.0, mirror: bool = False, hz: float | None = None):
        keys = d["keys"]
        if not 2 <= len(keys):
            raise ValueError(f"{name}: a piece has keys")
        self.name, self.about = name, d.get("about", "")
        T, Y, W, y, w = [], [], [], np.zeros(len(AXES)), np.zeros(len(AXES))
        for k in keys:
            y = y.copy()
            for i, a in enumerate(AXES):
                if a in k:
                    y[i] = k[a]
            if "look" in k:
                y[6:8] = k["look"]
            if "wave" in k:
                w = np.array([float(k["wave"].get(a, 0.0)) for a in AXES])
            T.append(k["t"] / tempo)
            Y.append(y)
            W.append(w)
        sign = SIDED if mirror else np.ones(len(AXES))
        self.pose, self.wave = Curve(T, np.array(Y) * size * sign), Curve(T, np.array(W) * size * sign)
        self.seconds, self.hz = T[-1], (hz or d.get("hz", 1.0) * tempo)
        ph = d.get("phase", {})
        self.phase = np.array([R(ph.get(a, 0.0)) for a in AXES])
        self.times = np.array([d.get("times", {}).get(a, 1.0) for a in AXES])  # ("up": 2: twice for each wag)
        self.first = float(d.get("wave_from", 0.0)) / tempo  # when the swinging is at nought, going up
        self.loose = float(d.get("loose", 1.0))  # how many times as much as usual it may feel of what it did not order (a shake makes the soles slip on a smooth floor)

    def at(self, t: float) -> np.ndarray:
        return self.pose(t) + self.wave(t) * np.sin(2 * math.pi * self.hz * self.times * (t - self.first) + self.phase)


def pieces(path=HERE / "pieces.json") -> dict:
    return json.loads(Path(path).read_text())["pieces"]


class Stance:
    """Two feet planted on a floor, and the leg joints that put the trunk where it is wanted over them. The floor's frame: its origin midway between the soles' middles, x ahead."""

    W = np.array([400.0, 400.0, 400.0, 6.0, 40.0, 20.0])  # how much a metre off counts, and a radian of the sole's roll, pitch and turning

    def __init__(self, shape: Shape, lo, hi):
        self.shape, self.lo, self.hi = shape, np.asarray(lo)[LEGS], np.asarray(hi)[LEGS]
        d = shape.d
        self.tree = [(int(d["body_parent"][b]), d["body_pos"][b], d["body_rot"][b], int(d["body_servo"][b]), d["body_com"][b], float(d["body_kg"][b])) for b in range(len(d["body_kg"]))]
        self.kg = sum(b[5] for b in self.tree)
        kg = d["body_kg"]
        self.above = [0.5 * (self.kg - float(kg[1 + j : 6].sum() + kg[10 + j : 15].sum())) for j in range(5)]  # what each joint carries: everything above it, by half
        self.ahead = 0.0
        self.plant(shape.home)

    def plant(self, angle, up=None) -> np.ndarray:
        """The feet stand where these fourteen joint angles have them, heels and toes on the floor; the trunk's roll is as felt (``up``). Gives back the trunk's pose over them:
        x, y, z (m), lean, roll, twist (rad). (A leg has no joint for the sole's roll: feet that stand wide lean on their edges, and stay as they are.)"""
        at = [self.shape.reach(leg, angle) for leg in self.shape.legs]
        n = at[0][1][:, 2] + at[1][1][:, 2]
        n = n / np.linalg.norm(n)
        if up is not None:
            n = np.array([n[0], up[1], n[2]]) / math.sqrt(n[0] ** 2 + up[1] ** 2 + n[2] ** 2)
        x = at[0][1][:, 0] + at[1][1][:, 0]
        x = x - (x @ n) * n
        x = x / np.linalg.norm(x)
        T = np.stack([x, cross(n, x), n])  # trunk to floor
        p = np.array([T @ a[0] for a in at])
        o = p.mean(axis=0) + np.array([MID, 0.0, 0.0])
        self.feet, self.sole = p - o, []
        for a in at:
            F = T @ a[1]
            self.sole.append(turn(2, math.atan2(F[1, 0], F[0, 0])) @ turn(0, math.atan2(F[2, 1], F[2, 2])))
        self.q = np.asarray(angle, dtype=np.float64)[LEGS].copy()
        return np.array([*(-o), math.asin(-T[2, 0]), math.atan2(-T[2, 1], T[2, 2]), math.atan2(T[1, 0], T[0, 0])])

    @staticmethod
    def trunk(pose) -> np.ndarray:
        """Trunk to floor, for x, y, z, lean (nose down), roll (top to its left), twist (to its left)."""
        return turn(2, pose[5]) @ turn(1, pose[3]) @ turn(0, -pose[4])

    def _leg(self, k: int, q):
        limb = self.shape.legs[k]
        p, T, ax, at = np.zeros(3), np.eye(3), [], []
        for pos, rot, s in zip(limb["pos"], limb["rot"], limb["servo"]):
            p = p + T @ pos
            T = T @ rot
            if s >= 0:
                ax.append(T[:, 2])
                at.append(p)
                T = T @ about(float(q[len(ax) - 1]))
        return p + T @ limb["end"], T @ limb["end_rot"], np.array(ax), np.array(at)

    def solve(self, pose, tries: int = 2) -> np.ndarray:
        """The ten leg joints for this trunk pose, from the last ones found. ``off`` says how far the soles are from flat and in place (mm, degrees)."""
        T, x0 = self.trunk(pose), np.asarray(pose[:3])
        self.off = [0.0, 0.0]
        for k in (0, 1):
            j = slice(5 * k, 5 * k + 5)
            to, S = T.T @ (self.feet[k] - x0), T.T @ self.sole[k]
            q = self.q[j]
            for i in range(tries + 1):
                p, F, ax, at = self._leg(k, q)
                e = np.concatenate([S.T @ (to - p), vee(S.T @ (S @ F.T) @ S)])
                if i == tries:
                    break
                J = np.vstack([S.T @ cross(ax.T, (p - at).T), S.T @ ax.T]) * self.W[:, None]
                free, step, lo, hi = np.ones(5, dtype=bool), np.zeros(5), self.lo[j] - q, self.hi[j] - q
                for _ in range(3):  # a joint that would go past its end stays there, and the others make the best of it
                    A, left = J[:, free], self.W * e - J[:, ~free] @ step[~free]
                    step[free] = solved((A.T @ A).tolist(), (A.T @ left).tolist(), 1e-3)
                    past = free & ((step < lo) | (step > hi))
                    if not past.any():
                        break
                    step[past] = np.clip(step, lo, hi)[past]
                    free &= ~past
                q = np.clip(q + step, self.lo[j], self.hi[j])
            self.q[j] = q
            self.off = [max(self.off[0], 1e3 * float(np.linalg.norm(e[:3]))), max(self.off[1], math.degrees(float(np.abs(e[3:5]).max())))]
        return self.q.copy()

    def sag(self, pose) -> np.ndarray:
        """How much further than the pose each leg servo has to be aimed to hold the weight there (rad): it is a spring of ``STIFF``. Half the weight on each foot, under the middle of the mass."""
        T, out = self.trunk(pose), np.zeros(10)
        up, c = T.T @ np.array([0.0, 0.0, 9.81]), T.T @ (np.array([self.ahead, pose[1], 0.0]) - pose[:3])
        for k in (0, 1):
            p, _, ax, at = self._leg(k, self.q[5 * k : 5 * k + 5])
            on = np.array([c[0], p[1], p[2]])
            out[5 * k : 5 * k + 5] = [-a @ cross(on - r, up * kg) / STIFF for a, r, kg in zip(ax, at, self.above)]
        return out

    def mass(self, angle) -> np.ndarray:
        """Where the middle of the mass is, in the trunk's frame."""
        P, T, c = [], [], np.zeros(3)
        for up, pos, rot, s, com, kg in self.tree:
            p, F = (P[up] + T[up] @ pos, T[up] @ rot) if up >= 0 else (pos, rot)
            if s >= 0:
                F = F @ about(float(angle[s]))
            P.append(p)
            T.append(F)
            c += kg * (p + F @ com)
        return c / self.kg


def head_for(trunk: np.ndarray, neck: float, az: float, el: float, tilt: float) -> np.ndarray:
    """Neck pitch, head pitch, yaw, roll (rad) that make a head on this trunk look ``az`` to the left and ``el`` up in the floor's frame, its top ``tilt`` to its left."""
    M = trunk.T @ turn(2, az) @ turn(1, -el) @ turn(0, -tilt)
    yaw = math.asin(max(-1.0, min(1.0, M[1, 0])))
    return np.array([neck, math.atan2(M[2, 0], M[0, 0]) - neck, yaw, math.atan2(M[1, 2], M[1, 1])])


class Poses(Rest):
    def __init__(self, default, scale: float, dt: float, shape: Shape | None = None, table: dict | None = None, level_only: bool = True, head_waits: int = 0, guessed: bool = False):
        """``guessed``: which foot is down is a guess from the servos' load (quark/rest.py): it has to be told, or it never stands at ease. ``head_waits``: steps by which the simulator brings the legs' orders later than the head's (quark/body.py delays the policy's actions only). On the robot: 0."""
        self.shape = shape or Shape()
        self.table = pieces() if table is None else table
        self.level_only, self.head_waits, self.guard = level_only, head_waits, True  # (guard: False only to see what it would have felt)
        self.phase, self.why, self.now, self.clock, self.reaches = "", "", "", 0.0, []
        self.wide = 1.0  # (more where the senses hiss louder than the robot's own do: quark/body.py, by quark/show/whole.py)
        self.asks = None  # the head's four numbers that were asked for last
        self.knock = None  # (its own clock, m/s ahead, m/s to its left): the last thing nobody ordered
        super().__init__(default, scale, dt, guessed=guessed)
        lo, hi = self.shape["stops"][:, 0] + SPARE, self.shape["stops"][:, 1] - SPARE  # (the policy's own reach, 34 degrees either way, is too short for a bow)
        out = float(self.shape["roll_out"])
        hi[1], lo[10] = min(hi[1], out), max(lo[10], -out)
        lo[list(KNEES)], hi[list(KNEES)] = STRAIGHT, DEEP
        self.stance = Stance(self.shape, lo, hi)
        self.far = np.asarray(self.shape["asked"], dtype=np.float64).T.copy()
        self.far[1, list(KNEES)] = np.maximum(self.far[1, list(KNEES)], DEEP)
        self.speed, self.accel = (float(v) for v in self.shape["gentle_head"])

    @classmethod
    def on(cls, body, **kw) -> "Poses":
        """Put it in place of a quark/body.py Body's standing at ease."""
        poses = body.rest = cls(body.env.default_actuator, body.env.cfg.action_scale, body.env.cfg.ctrl_dt, **kw)
        poses.reaches = [(m, m.actuator_ctrlrange[:, 1].copy()) for m in {id(m): m for m in body.env.models}.values()]
        return poses

    def _reach(self, deep: bool) -> None:
        """The simulator's servos let themselves be told no knee beyond 90 degrees: only while a piece runs, a little further. (On the robot robot/body.py asks for ``reach``.)"""
        for m, top in self.reaches:
            for k in KNEES:
                m.actuator_ctrlrange[k, 1] = max(DEEP, top[k]) if deep else top[k]

    @property
    def reach(self):
        """(lowest, highest) angle of every servo while a piece has the legs, else None: robot/body.py lets a knee go no further than 90 degrees, a piece bends it to 100."""
        return self.far if self.phase in ("play", "stay", "back") else None

    def reset(self) -> None:
        super().reset()
        if self.phase:
            self._over("set down")
        self.unsure = 0.0  # s in which it does not go by what it is told of its feet
        self.tired, self.second = 0.0, False  # s since it gave up standing at ease; has it tried again?
        self.settling, self.still, self.seen = 0.0, 0.0, None  # s of quiet; s without a foot told down; the joints' angles, smoothed
        self.head, self.head_v = None, np.zeros(4)
        self.gone = []

    # ---- asking for a piece

    def play(self, piece, at: float = 0.0, size: float = 1.0, tempo: float = 1.0, mirror: bool | None = None, you=(0.0, 15.0), stay: bool = False, hz: float | None = None) -> None:
        """``piece``: a name in pieces.json, or a piece like those. ``at``: begin so many seconds into it. ``you``: where the person's eyes are, degrees to its left and up.
        ``mirror``: left for right. The pieces are written for somebody who stands a little to its LEFT (it leans over to them, turns away from them); None: mirrored for one to its right.
        ``stay``: hold the last key until the next ``play`` or ``stop``. While another piece runs, the new one begins from wherever the body is."""
        if hasattr(piece, "at"):  # something that knows by itself where the body is to be: ``at(t)`` gives AXES, and it has ``name``, ``seconds``, ``loose`` (quark/show/act.py Groove)
            name, d, p = piece.name, vars(piece), piece
        else:
            name, d = (piece, self.table[piece]) if isinstance(piece, str) else (piece.get("name", "?"), piece)
            p = Piece(name, d, size, tempo, you[0] < 0 if mirror is None else mirror, hz)
        self.next, self.at, self.stays, self.why, self.name = p, float(at), stay, "", name
        self.you = np.radians(np.asarray(you, dtype=np.float64))
        self.begin, self.end = float(d.get("begin", BEGIN)), float(d.get("end", END))
        if self.phase in ("play", "stay", "back"):
            self.give, self.done = 0.0, False
            self._start(*self.ordered)
        else:
            self.phase, self.waited = "wait", 0.0

    def stop(self) -> None:
        """Enough: from wherever it is back into the crouch, and the legs to the policy."""
        if self.phase == "wait":
            self._over("called off")
        elif self.phase in ("play", "stay"):
            self._leave()

    def _over(self, why: str) -> None:
        self.phase, self.why, self.now = "", why, ""
        self._reach(False)

    @staticmethod
    def looks(trunk, h) -> np.ndarray:
        """Where a head with these four angles on this trunk looks, in the floor's frame: neck, az, el, tilt."""
        F = trunk @ turn(1, -(h[0] + h[1])) @ turn(2, h[2]) @ turn(0, -h[3])
        return np.array([h[0], math.atan2(F[1, 0], F[0, 0]), math.asin(max(-1.0, min(1.0, F[2, 0]))), math.atan2(F[2, 1] * -1.0, F[2, 2])])

    @staticmethod
    def level(pose) -> np.ndarray:
        """A pose as it is ordered: its first number is how far the mass is ahead of the middle, not where the trunk is."""
        return np.array([0.0, *pose[1:]])

    def _start(self, pose, head) -> None:
        self._reach(True)
        self.on = False  # (not at ease, though it may have been a step ago: robot/feet.py takes a robot at ease for one that does not move, and one that moves "at ease" for one in somebody's hands)
        self.piece, self.t, self.phase, self.now = self.next, self.at, "play", self.next.name
        self.from_pose, self.from_head, self.mix, self.along = np.array(pose), np.array(head), 0.0, np.zeros(2)

    def _leave(self) -> None:
        if self.asks is not None:  # the head goes back to where it is asked to look now, not to where it looked when the piece began
            self.home_head = self.looks(self.stance.trunk(self.home_pose), self.asks)
        self.phase, self.left, self.from_pose, self.from_head = "back", 0.0, *(x.copy() for x in self.ordered)

    # ---- the pose now

    def _want(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """AXES (mm, degrees) as the trunk's pose over the feet (x still 0) and the head's four numbers in the floor's frame: neck, az, el, tilt."""
        return (np.array([1e-3 * a[9], 1e-3 * a[2], EASY + 1e-3 * a[0], R(a[1]), R(a[3]), R(a[4])]), np.array([R(a[5]), self.you[0] + R(a[6]), self.you[1] + R(a[7]), R(a[8])]))

    def _place(self, pose, head) -> np.ndarray:
        """Fourteen joint angles for it; ``pose`` has how far ahead of the soles' middle the mass is wanted, and gets the trunk's x for that, as far as ``self.free`` (0 to 1) lets it."""
        s = self.stance
        T = s.trunk(pose)
        h = self.shape.clear_head(np.clip(head_for(T, *head), self.shape["head_limits"][:, 0], self.shape["head_limits"][:, 1]))
        full = self.default.copy()
        full[LEGS], full[5:9] = s.q, self.default[5:9] + h
        x = float(pose[0]) - float((T @ s.mass(full))[0])
        pose[0] = x if self.free >= 1.0 else self.free * x + (1 - self.free) * self.home_pose[0]
        s.ahead = self.free * float(pose[0] + (T @ s.mass(full))[0])
        full[LEGS] = s.solve(pose) + s.sag(pose)
        self.now_pose, self.now_head = pose.copy(), np.array(head)
        return full

    def command(self, ask) -> np.ndarray:
        """What to give body.step (or the robot's Duck.ask) in this step: ``ask``, with the head where the piece has it. It leads the head's own speed limit so that the head is in time."""
        out = np.asarray(ask, dtype=np.float64).copy()
        self.asks = self.shape.clear_head(np.clip(out[3:7], self.shape["head_limits"][:, 0], self.shape["head_limits"][:, 1]))
        if self.phase in ("", "wait") or self.head is None or np.any(np.abs(out[:3]) > 1e-3):
            self.head = None
            return out
        queue, dt = self.heads, self.dt
        want = queue[min(self.head_waits, len(queue) - 1)]
        v = np.clip((want - self.head) / dt, self.head_v - self.accel * dt, self.head_v + self.accel * dt)
        room = np.sqrt(2 * self.accel * np.abs(want - self.head))  # what it may still brake from
        v = np.clip(v, -np.minimum(self.speed, np.maximum(room, self.accel * dt)), np.minimum(self.speed, np.maximum(room, self.accel * dt)))
        out[3:7] = self.head + np.sign(v) * np.maximum(v * v / (2 * self.accel), np.abs(v) * dt)
        self.head, self.head_v = self.head + v * dt, v
        return out

    # ---- once a step, after the policy

    def adjust(self, action: np.ndarray, obs: np.ndarray, asked: np.ndarray) -> np.ndarray:
        self.clock += self.dt
        q, up, v, gyro = obs[13:27] + self.default, obs[101:104], obs[104:107], obs[0:3]
        self.seen = q.astype(np.float64) if self.seen is None else self.seen + (self.dt / 0.12) * (q - self.seen)
        walks = bool(np.any(np.abs(asked) > 1e-3))
        if self.phase == "wait":
            if walks:
                self._over("asked to walk")
            else:
                self._wait(obs, up, v, gyro)
        if self.phase in ("", "wait"):
            if walks:
                self.tired, self.second = 0.0, False
            elif self.wait and not self.second:  # it began to stand at ease and tipped. On the edge of a rug that is the ground; but three robots in six did it when they were set down, because their idea of
                self.tired += self.dt  # "up" was still finding its place, and then stood in the crouch until somebody sent them somewhere. So once more, a while later, and not a third time
                if self.tired > SECOND:
                    self.wait, self.second = False, True
            if self.unsure > 0.0:  # something has stirred it out of standing at ease: perhaps hands. While it bends its knees the servos' guess says "a foot is down" in the air as well, and 2 robots in 96 took
                self.unsure -= self.dt  # that for the floor, stood at ease in somebody's hands, and never looked again. So nothing it is told in the next second counts for standing at ease
                self.calm = self.told = 0.0
            was = self.on
            out = super().adjust(action, obs, asked)
            if was and not self.on and not walks:
                self.unsure = UNSURE
            return out
        if walks:
            self._over("asked to walk")
        elif self._shoved(obs, up, v, gyro):
            self._over(self.reason)
        if not self.phase:
            super().reset()
            self.head = None
            return action
        full = self._step()
        out = action.copy()
        want = (full[LEGS] + self.rest_of * self.fade - self.default[LEGS]) / self.scale
        w = self.give  # 0: all the pose's, 1: all the policy's
        low, top = ((self.shape["asked"][LEGS, k] - self.default[LEGS]) / self.scale for k in (0, 1))
        out[LEGS] = (1 - w) * want + w * np.clip(np.asarray(action)[LEGS], low, top)
        self._expect()
        if self.done:
            self._over("done")
            super().reset()
        return out

    def _wait(self, obs, up, v, gyro) -> None:
        self.waited += self.dt
        lean = math.degrees(math.atan2(up[0], up[2]))
        q = self.seen
        self.soles = lean + np.degrees([q[2] + q[3] + q[4], q[12] + q[13] - q[11]])
        quiet = up[2] > math.cos(R(18.0)) and float(np.hypot(v[0], v[1])) < 0.12 and float(np.linalg.norm(gyro)) < 0.7
        roll = math.degrees(math.atan2(-up[1], up[2]) - self.stance.plant(q)[4])  # the floor's, across: what it feels of its roll less what its legs give it
        level = not self.level_only or (np.abs(self.soles).max() < LEVEL and math.hypot(float(self.soles.mean()), roll) < TILT)
        self.settling = self.settling + self.dt if quiet and level else 0.0
        if self.settling >= CALM:
            aimed = np.clip(obs[83:97].astype(np.float64), self.shape["asked"][:, 0], self.shape["asked"][:, 1])  # (the walk often aims a knee past 90 degrees, and no servo is told so)
            pose = self.stance.plant(self.seen, up)
            self.home_pose, self.free, self.fade, self.give, self.done = pose.copy(), 0.0, 1.0, 0.0, False
            full = self.default.copy()
            full[LEGS] = self.stance.solve(pose, 4)
            self.stance.ahead = float((pose[:3] + self.stance.trunk(pose) @ self.stance.mass(full))[0])
            self.rest_of = aimed[LEGS] - full[LEGS] - self.stance.sag(pose)
            h = aimed[5:9] - self.default[5:9]
            self.head, self.head_v, self.heads = h.copy(), np.zeros(4), [h.copy()]
            self.home_head = self.looks(self.stance.trunk(pose), h)
            self.zero = np.array([math.atan2(-up[0], up[2]) - pose[3], math.atan2(-up[1], up[2]) - pose[4]])  # the floor's slope and a sensor askew
            self.gone, self.tip, self.leans = [], np.zeros(2), np.zeros(2)
            self.sole0 = self.soles.copy()
            self._start(self.level(pose), self.home_head)
        elif self.waited > PATIENCE:
            self._over("the floor is not level" if quiet else "it does not stand still")

    def _step(self) -> np.ndarray:
        """One step on, and the joint angles for it."""
        dt = self.dt
        ease = lambda s: s * s * s * (10 - 15 * s + 6 * s * s)
        if self.phase == "back":
            self.left += dt
            f = ease(min(self.left / self.end, 1.0))
            pose, head = (1 - f) * self.from_pose + f * self.level(self.home_pose), (1 - f) * self.from_head + f * self.home_head
            self.free = min(self.free, 1 - f)
            self.fade = max(self.fade, f)
            self.give = ease(min(max(self.left - self.end, 0.0) / BACK, 1.0))
            self.done = self.left >= self.end + BACK
        else:
            self.t += dt
            self.mix = min(self.mix + dt / self.begin, 1.0) if self.begin > 0 else 1.0
            f = ease(self.mix)
            pose, head = self._want(self.piece.at(self.t))
            pose, head = (1 - f) * self.from_pose + f * pose, (1 - f) * self.from_head + f * head
            self.free, self.fade = max(self.free, f), min(self.fade, 1 - f)  # (it began with its weight, and the servos' errors, where the walk had left them)
            if self.phase == "play" and self.t >= self.piece.seconds:
                if self.stays:
                    self.phase = "stay"
                else:
                    self.ordered = pose.copy(), head.copy()
                    self._leave()
        self.ordered = pose.copy(), head.copy()
        full = self._place(pose, head)
        self.heads = [full[5:9] - self.default[5:9], *self.heads[:4]]
        return full

    # ---- what was ordered, and what was not

    def _expect(self) -> None:
        """How the trunk will turn and go by this order: kept for the steps in which it will be felt."""
        p, k = self.now_pose, self.dt / (self.dt + SLOW)
        s = p if not self.gone else self.gone[-1][0] + k * (p - self.gone[-1][0])
        T = self.stance.trunk(s)
        at = s[:3] + T @ self.shape["imu_at"]
        if self.gone:
            _, T0, at0, *_ = self.gone[-1]
            w, go = vee(T0.T @ T) / self.dt, T.T @ (at - at0) / self.dt
        else:
            w = go = np.zeros(3)
        self.gone = [*self.gone[-7:], (s, T, at, w, go)]

    def _shoved(self, obs, up, v, gyro) -> bool:
        """Is what it feels what it ordered?"""
        if len(self.gone) < 2:
            return False
        lags = [self.gone[-min(k, len(self.gone))] for k in LATE]
        told, k = lags[1][3], self.dt / ALONG_S  # does the trunk turn and lean as the legs are told to make it? On the floor 0.8 to 1.2 of it, also when it is pushed; in somebody's hands nothing: there the legs swing
        self.along = self.along + k * (np.array([told @ gyro, told @ told]) - self.along)  # and not the trunk. (Which foot bears weight is a guess from the servos' load, and dancing in the air they load each other:
        # five of 24 robots picked up in their dance danced on for five seconds, their feet at somebody's fingers)
        self.dv = min((np.asarray(v[:2]) - g[4][:2] for g in lags), key=lambda e: float(e @ e))
        dw = min((gyro - g[3] for g in lags), key=lambda e: float(e @ e))
        self.dw = float(np.linalg.norm(dw))
        go, spin = (max(float(np.linalg.norm(g[k])) for g in self.gone) for k in (4, 3))  # the most that was ordered in the last 0.16 s
        self.odd = float((np.abs(np.concatenate([self.dv, dw])) / (KNOCK + SHARE * np.array([go, go, spin, spin, spin]))).max())  # over 1: nobody ordered that
        s = lags[1][0]
        lean, roll = math.atan2(-up[0], up[2]) - self.zero[0] - s[3], math.atan2(-up[1], up[2]) - self.zero[1] - s[4]
        self.leans = self.leans + (self.dt / 0.2) * (np.degrees([lean, roll]) - self.leans)
        self.off_lean = float(np.hypot(*self.leans))
        q = self.seen  # (soles: the felt lean and the joints together, whatever is ordered)
        a = math.degrees(math.atan2(up[0], up[2]))
        soles = a + np.degrees([q[2] + q[3] + q[4], q[12] + q[13] - q[11]]) - self.sole0
        self.tip = self.tip + (self.dt / 0.08) * (soles - self.tip)
        self.still = 0.0 if obs[97] or obs[98] else self.still + self.dt
        # (While the legs are handed back, ``give`` over 0, they do what the policy wants and not what was ordered: only a hard knock counts then)
        self.reason = ("shoved" if self.odd > self.piece.loose * self.wide * (HANDING if self.give > 0.0 else 1.0) else "a sole turns over" if np.abs(self.tip).max() > OVER else "it tips" if self.off_lean > LEAN
                       else "no floor" if self.still > 0.5 or self.give == 0.0 and self.along[1] > 0.1 and self.along[0] < 0.4 * self.along[1] else "")
        if self.reason:
            self.knock = (self.clock, float(self.dv[0]), float(self.dv[1]))
        return bool(self.reason) and self.guard


def _easy(pose) -> np.ndarray:
    return np.array([pose[0], 0.0, EASY, 0.0, 0.0, 0.0])


def check(name: str, d: dict, shape: Shape | None = None, default=None, scale: float = 0.6, dt: float = 0.02, **kw) -> dict:
    """What a piece asks of the robot of the drawings, without physics: speeds and accelerations of the joints, how far the soles are from flat, how far the mass is from the middle of
    the soles, how far the gaze is from where the piece has it. ``wrong`` lists what no servo or neck could do."""
    shape = shape or Shape()
    P = Poses(shape.home if default is None else default, scale, dt, shape, {name: d})
    s = P.stance
    P.play(name, **kw)
    s.solve(_easy(s.plant(shape.home)), 6)
    flat = shape.home.copy()
    flat[LEGS] = s.q
    P.home_pose = s.plant(flat)
    P.free, P.fade, P.give, P.done, P.rest_of, P.zero, P.gone = 0.0, 1.0, 0.0, False, np.zeros(10), np.zeros(2), []
    P.home_head, P.heads, P.head = np.zeros(4), [np.zeros(4)], np.zeros(4)
    P._start(P.level(P.home_pose), P.home_head)
    Q, H, off, mass, gaze, poses = [], [], [], [], [], []
    while not P.done:
        full = P._step()
        P.command(np.zeros(7))
        Q.append(full[LEGS])
        H.append(P.head.copy())
        off.append(list(s.off))
        T = s.trunk(P.now_pose)
        mass.append((P.now_pose[:3] + T @ s.mass(full))[:2])
        h = P.head
        F = T @ turn(1, -(h[0] + h[1])) @ turn(2, h[2]) @ turn(0, -h[3])
        want = np.array([math.cos(P.now_head[2]) * math.cos(P.now_head[1]), math.cos(P.now_head[2]) * math.sin(P.now_head[1]), math.sin(P.now_head[2])])
        gaze.append(math.degrees(math.acos(min(1.0, float(F[:, 0] @ want)))))
        poses.append(P.now_pose.copy())
        P._expect()
    Q, mass, off = np.array(Q), 1e3 * np.array(mass), np.array(off)
    v = np.gradient(Q, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    out = dict(name=name, seconds=round(len(Q) * dt, 2), speed=float(np.abs(v).max()), accel=float(np.abs(a).max()), sole_mm=float(off[:, 0].max()), sole_deg=float(off[:, 1].max()),
               mass_ahead=(float(mass[25:-25, 0].min()), float(mass[25:-25, 0].max())), mass_aside=float(np.abs(mass[:, 1]).max()), gaze_deg=float(np.median(gaze)), gaze_worst=float(np.max(gaze)),
               knee=(float(np.degrees(Q[:, [3, 8]].min())), float(np.degrees(Q[:, [3, 8]].max()))), curve=np.array(poses), joints=Q, heads=np.array(H))
    out["wrong"] = [w for w, bad in (("a leg joint is asked for more speed than it has", out["speed"] > JOINT[0]), ("a leg joint is jerked", out["accel"] > JOINT[1]),
                                     ("the soles cannot stay flat and in place", out["sole_mm"] > 3.0 or out["sole_deg"] > 3.0),
                                     ("the mass goes too near a sole's edge", out["mass_ahead"][0] < -25 or out["mass_ahead"][1] > 30 or out["mass_aside"] > 45)) if bad]
    return out


def main() -> None:
    """python -m quark.show.pose: what each piece asks of the robot of the drawings."""
    for name, d in pieces().items():
        c = check(name, d)
        print(f"{name:10s} {c['seconds']:.1f} s with its way in and out | legs to {c['speed']:.1f} rad/s, {c['accel']:.0f} rad/s2 | knees {c['knee'][0]:.0f} to {c['knee'][1]:.0f} degrees | soles off by {c['sole_mm']:.1f} mm, "
              f"{c['sole_deg']:.1f} degrees | mass {c['mass_ahead'][0]:.0f} to {c['mass_ahead'][1]:.0f} mm ahead of the middle | gaze off by {c['gaze_worst']:.0f} degrees at worst | {'; '.join(c['wrong']) or 'nothing wrong'}")


if __name__ == "__main__":
    main()
