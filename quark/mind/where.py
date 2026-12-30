"""Where it is, worked out by itself (generation 20). Runs on the robot as it stands: numpy only, nothing of the simulator.

Until generation 19 the simulator told it, to the millimetre, and handed it the plan of the house. With its reckoning 40 cm and 6 degrees out, two laps of the table in three failed
and it reported all of them done (work/critique19/asks.md, 1).

The cheapest thing that works with the parts there are: seven or eight printed tags (tag36h11, black square 12 cm, one to a sheet of paper) stuck at its eye level, 25 to 40 cm up, on
its dock, by the doors and on a few large pieces of furniture; and a tour. The owner says "come with me" and "this is the kitchen", and it walks along, looks round and draws its map.

``Where``       the pose with what it may be out by, and with it the places of the tags as it has learnt them (one filter for both, so that seeing the dock again puts right what it
                learnt on the way). ``move`` for every step, ``see`` for every tag read, ``feel_round`` for the edges of the free floor against the furniture on its map
``correct``     the same for a known map, as a function: pose, cov, sightings -> pose, cov
``Map``         what it has learnt on the tour: the tags, the things with their outlines, the places with their names. It draws the decider's tracks; a file keeps it
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np

TAG = 0.12  # m: the black square of a printed tag
FOCUS = 720.0  # px a radian: the OS05A10 USB camera (2.88 mm, 2 micrometres a pixel: 1440) with its whole 2592 x 1944 picture halved on the Pi: 84 by 68 degrees (hardware/slim/camera.json)
DRIFT = dict(ahead=0.09, side=0.05, still=0.0004, turn=0.012, clock=math.radians(0.03))  # sd: of each metre, to the side of each metre; m a second; of each radian; rad a second
LOST = dict(at=0.45, way=math.radians(14.0))  # m, rad (sd): further out than this it does not know where it is
UNSURE = dict(at=0.16, way=math.radians(6.0))  # and from here on it had better look for something it knows


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclasses.dataclass
class Sighting:
    """One tag in one picture. Angles in rad: ``bearing`` from the body's heading (+ left), ``facing`` how far to the side of its normal it is seen from (0: square on; + to ITS left), or None."""

    id: str
    bearing: float
    elevation: float = 0.0
    distance: float | None = None
    facing: float | None = None
    t: float = 0.0
    sd_bearing: float = math.radians(1.2)
    sd_distance: float = 0.05
    sd_facing: float = math.radians(6.0)
    eye: tuple = (0.0, 0.0)  # m: where the camera is, ahead and to the left of the middle of the body


class Where:
    def __init__(self, pose=(0.0, 0.0, 0.0), sd=(0.02, 0.02, math.radians(1.0))):
        self.m, self.P = np.array(pose, dtype=float), np.diag(np.square(np.asarray(sd, dtype=float)))
        self.tags: dict[str, int] = {}  # tag -> where its x, y, yaw stand in the state
        self.learning = False  # on a tour: tags it has not seen before are put on the map
        self.since = 0.0  # m walked since it last saw anything it knows
        self.maybe: dict[str, list] = {}  # tags that it has seen once or twice and not yet put on the map
        self.moved_t = -1e9  # when it last found that it was somewhere else altogether
        self.wrong = 0  # tags one after the other that did not fit
        self.free, self.lately = np.zeros(3), []  # its steps alone, never put right; and the tags of the last few seconds with where that was
        self.t_known, self.odd = -1e9, 0.0  # when that was; how badly what it sees fits lately (0 to 1)
        self.fixed: list[tuple[str, float]] = []

    # ---- what others want to know

    @property
    def pose(self) -> tuple[float, float, float]:
        return float(self.m[0]), float(self.m[1]), wrap(float(self.m[2]))

    @property
    def cov(self) -> np.ndarray:
        return self.P[:3, :3]

    @property
    def out(self) -> tuple[float, float]:
        """How far out it may be (sd): m, rad."""
        return math.sqrt(max(float(np.linalg.eigvalsh(self.P[:2, :2])[-1]), 0.0)), math.sqrt(max(float(self.P[2, 2]), 0.0))

    @property
    def lost(self) -> bool:
        a, w = self.out
        return a > LOST["at"] or w > LOST["way"] or self.odd > 0.65

    @property
    def unsure(self) -> bool:
        a, w = self.out
        return a > UNSURE["at"] or w > UNSURE["way"] or self.odd > 0.4

    # ---- steps

    def move(self, ahead: float, left: float, turn: float, dt: float = 0.02, cov=None) -> None:
        """One step of its own reckoning, in the frame of the trunk."""
        a = self.m[2] + 0.5 * turn
        c, s = math.cos(a), math.sin(a)
        dx, dy = c * ahead - s * left, s * ahead + c * left
        self.m[0] += dx
        self.m[1] += dy
        self.m[2] += turn
        a = self.free[2] + 0.5 * turn
        self.free += [math.cos(a) * ahead - math.sin(a) * left, math.sin(a) * ahead + math.cos(a) * left, turn]
        far, D = math.hypot(ahead, left), DRIFT
        P = self.P
        P[0, :] -= dy * P[2, :]
        P[1, :] += dx * P[2, :]
        P[:, 0] -= dy * P[:, 2]
        P[:, 1] += dx * P[:, 2]
        if cov is None:  # (what grows with the way is mostly the same error all along it, so for a way of a metre or so it grows with its square: 0.4 m is about how far it goes between two looks)
            va, vs = D["ahead"] ** 2 * far * 0.4, D["side"] ** 2 * far * 0.4
            c, s = math.cos(self.m[2]), math.sin(self.m[2])
            P[0, 0] += c * c * va + s * s * vs + D["still"] ** 2 * dt
            P[1, 1] += s * s * va + c * c * vs + D["still"] ** 2 * dt
            P[0, 1] += c * s * (va - vs)
            P[1, 0] += c * s * (va - vs)
            P[2, 2] += D["turn"] ** 2 * abs(turn) * 1.5 + D["clock"] ** 2 * dt * 0.1
        else:
            P[:3, :3] += cov
        self.since += far

    def shaken(self, at: float = 0.12, way: float = 0.15) -> None:
        """It has fallen and got up, or was picked up: it may be somewhere else."""
        self.P[:3, :] *= 1.0
        self.P[0, 0] += at**2
        self.P[1, 1] += at**2
        self.P[2, 2] += way**2

    # ---- tags

    def see(self, sightings: list[Sighting]) -> None:
        for z in sightings:
            if not self.learning and z.id in self.tags and z.distance is not None:
                self.lately = [q for q in self.lately if z.t - q[1].t < 12.0 and not (q[1].id == z.id and z.t - q[1].t < 0.5)][-24:] + [(self.free.copy(), z)]
                if (self.wrong >= 4 or self.lost) and self._anew():
                    continue
            i = self.tags.get(z.id)
            if i is None:
                if self.learning and z.distance is not None and z.facing is not None and z.distance < 1.8 and abs(z.facing) < 1.0 and self._three_agree(z):
                    self._add(z)
                continue
            self._tag(z, i)

    def _three_agree(self, z: Sighting) -> bool:
        """A tag goes on the map only once three looks at it, one after the other, put it in the same place and turned the same way: a small tag can be taken for its mirror image, and one put
        down so would turn the whole map (two maps in twelve were 11 degrees askew for it)."""
        cam, _ = self._camera(z.eye)
        b = self.m[2] + z.bearing
        self.maybe[z.id] = L = (self.maybe.get(z.id, []) + [(cam[0] + z.distance * math.cos(b), cam[1] + z.distance * math.sin(b), b + math.pi - z.facing)])[-3:]
        return len(L) == 3 and max(math.hypot(p[0] - q[0], p[1] - q[1]) for p in L for q in L) < 0.15 and max(abs(wrap(p[2] - q[2])) for p in L for q in L) < math.radians(12)

    def _camera(self, eye):
        c, s = math.cos(self.m[2]), math.sin(self.m[2])
        e = np.array([c * eye[0] - s * eye[1], s * eye[0] + c * eye[1]])
        return self.m[:2] + e, np.array([-e[1], e[0]])  # where it is, and how it moves as the body turns

    def _tag(self, z: Sighting, i: int) -> None:
        cam, de = self._camera(z.eye)
        v = self.m[i : i + 2] - cam
        r = max(float(np.hypot(*v)), 0.05)
        b = math.atan2(v[1], v[0])
        n, rows, res, var = len(self.m), [], [], []
        # bearing
        g = np.array([-v[1], v[0]]) / r**2  # how b changes as the tag moves
        H = np.zeros(n)
        H[:2], H[2], H[i : i + 2] = -g, -(g @ de) - 1.0, g
        rows.append(H)
        res.append(wrap(z.bearing - (b - self.m[2])))
        var.append(z.sd_bearing**2)
        if z.distance is not None:
            H = np.zeros(n)
            H[:2], H[2], H[i : i + 2] = -v / r, -(v @ de) / r, v / r
            rows.append(H)
            res.append(z.distance - r)
            var.append(z.sd_distance**2)
        if z.facing is not None:
            H = np.zeros(n)
            H[:2], H[2], H[i : i + 2], H[i + 2] = -g, -(g @ de), g, -1.0
            f = wrap(b + math.pi - self.m[i + 2])
            e = wrap(z.facing - f)
            if abs(e) < 3.0 * math.sqrt(z.sd_facing**2 + float(H @ self.P @ H)):  # (else it was taken for its mirror image)
                rows.append(H)
                res.append(e)
                var.append(z.sd_facing**2)
        H, y, R = np.array(rows), np.array(res), np.diag(var)
        S = H @ self.P @ H.T + R
        far = float(y @ np.linalg.solve(S, y)) / len(y)
        if far > 9.0:  # three sd's off: it is not where it thinks, or the tag has been moved
            self.wrong += 1
            self.odd = min(1.0, self.odd + 0.12)
            return
        self._fix(H, y, S, R)
        self.odd *= 0.7
        self.wrong = max(0, self.wrong - 2)
        self.since, self.t_known = 0.0, z.t
        self.fixed = (self.fixed + [(z.id, z.t)])[-6:]

    def _anew(self) -> bool:
        """It is not where it thought: somebody has carried it, or it went astray. From the tags of the last seconds alone, with its steps in between: the one place from which all of
        them would have been seen as they were. False if they do not say (one tag, and from which side it was seen is not known)."""
        L = self.lately
        if len({z.id for _, z in L}) < 2 and sum(z.facing is not None for _, z in L) < 3:
            return False
        now, best = self.free, None
        base = L[-10:]
        for f, z in base:
            lx, ly, lw = self.m[self.tags[z.id] : self.tags[z.id] + 3]
            for side in ([z.facing] if z.facing is not None else np.radians(np.arange(-72, 73, 6))):
                b = lw + side + math.pi  # the way from its eye to the tag, then
                th = b - z.bearing
                c, s = math.cos(th), math.sin(th)
                x, y = lx - z.distance * math.cos(b) - (c * z.eye[0] - s * z.eye[1]), ly - z.distance * math.sin(b) - (s * z.eye[0] + c * z.eye[1])
                off = 0.0
                for g, q in base:  # what it would have seen of the others
                    a = th - f[2]
                    dx, dy = math.cos(a) * (g[0] - f[0]) - math.sin(a) * (g[1] - f[1]), math.sin(a) * (g[0] - f[0]) + math.cos(a) * (g[1] - f[1])
                    w = th + g[2] - f[2]
                    k = self.tags[q.id]
                    c2, s2 = math.cos(w), math.sin(w)
                    v = self.m[k : k + 2] - [x + dx + c2 * q.eye[0] - s2 * q.eye[1], y + dy + s2 * q.eye[0] + c2 * q.eye[1]]
                    r = float(np.hypot(*v))
                    off += min((wrap(math.atan2(v[1], v[0]) - w - q.bearing) / 0.08) ** 2 + ((r - q.distance) / (0.06 + 0.05 * q.distance)) ** 2, 18.0)
                    if q.facing is not None:
                        off += min((wrap(math.atan2(v[1], v[0]) + math.pi - self.m[k + 2] - q.facing) / 0.18) ** 2, 9.0)
                off /= len(base)
                if best is None or off < best[0]:
                    a = th - f[2]
                    dx, dy = math.cos(a) * (now[0] - f[0]) - math.sin(a) * (now[1] - f[1]), math.sin(a) * (now[0] - f[0]) + math.cos(a) * (now[1] - f[1])
                    best = (off, x + dx, y + dy, wrap(th + now[2] - f[2]))
        if best[0] > 6.0:
            return False
        self.m[:3] = best[1:]
        self.P[:3, :] = 0.0
        self.P[:, :3] = 0.0
        self.P[:3, :3] = np.diag([0.15**2, 0.15**2, 0.08**2])
        self.odd, self.wrong, self.since, self.t_known, self.moved_t = 0.0, 0, 0.0, L[-1][1].t, L[-1][1].t
        return True

    def _fix(self, H, y, S, R) -> None:
        K = np.linalg.solve(S, H @ self.P).T
        self.m = self.m + K @ y
        I = np.eye(len(self.m)) - K @ H
        self.P = I @ self.P @ I.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def _add(self, z: Sighting) -> None:
        cam, de = self._camera(z.eye)
        b, r = self.m[2] + z.bearing, z.distance
        u = np.array([math.cos(b), math.sin(b)])
        n = len(self.m)
        self.tags[z.id] = n
        self.m = np.concatenate([self.m, cam + r * u, [wrap(b + math.pi - z.facing)]])
        G = np.zeros((3, n))  # how the new tag's place hangs on what was there
        G[:2, :2], G[:2, 2] = np.eye(2), de + r * np.array([-u[1], u[0]])
        G[2, 2] = 1.0
        Z = np.array([[-r * u[1], u[0], 0.0], [r * u[0], u[1], 0.0], [1.0, 0.0, -1.0]])
        Q = Z @ np.diag([z.sd_bearing**2, z.sd_distance**2, z.sd_facing**2]) @ Z.T
        A = G @ self.P
        self.P = np.block([[self.P, A.T], [A, G @ self.P @ G.T + Q]])

    # ---- the edges of the free floor

    def feel_round(self, floor: dict, boxes: np.ndarray, t: float = 0.0, known=None) -> None:
        """Where it sees the floor end, against the outlines on its map ((n, 4): middle x, y, half x, half y). A correction of the pose alone: the tags stay where they are."""
        r = np.asarray(floor["distance"], dtype=float)
        k = np.array([w not in ("person", "") and (known is None or w in known) for w in floor["what"]], dtype=bool) if len(r) else np.zeros(0, dtype=bool)
        k &= r < 2.2
        if not len(boxes) or k.sum() < 4:
            return
        b, r = np.asarray(floor["bearing"])[k], r[k]
        have = lambda m: ranges(m, floor["eye"], b, boxes)
        h0 = have(self.m[:3])
        H = np.stack([(have(self.m[:3] + d) - have(self.m[:3] - d)) / (2 * e) for d, e in ((np.array([0.01, 0, 0]), 0.01), (np.array([0, 0.01, 0]), 0.01), (np.array([0, 0, 0.01]), 0.01))], axis=1)
        sd = 0.03 + math.radians(0.8) * (0.15 + r * r) / 0.39  # (a degree of pitch: 5 cm at a metre, 19 at two)
        y = r - h0
        pre = np.sqrt(np.einsum("ij,jk,ik->i", H, self.P[:3, :3], H) + sd**2)
        ok = (np.abs(y) < 2.5 * pre) & (np.abs(y) < 0.6) & (np.abs(H).max(axis=1) < 6.0) & (h0 < 4.0)
        fits = float(ok.mean())
        if ok.sum() >= 4:
            H_, y_, R = np.zeros((int(ok.sum()), len(self.m))), y[ok], np.diag(sd[ok] ** 2) + 0.4 * np.outer(sd[ok], sd[ok])  # (they share the picture, and with it the error of the neck)
            H_[:, :3] = H[ok]
            S = H_ @ self.P @ H_.T + R
            K = np.linalg.solve(S, H_ @ self.P).T
            K[3:] = 0.0
            self.m = self.m + K @ y_
            I = np.eye(len(self.m)) - K @ H_
            P = I @ self.P @ I.T + K @ R @ K.T  # (right for any gain, this cut-down one too)
            self.P = 0.5 * (P + P.T)
            if fits > 0.6:
                self.since, self.t_known = 0.0, t
        self.odd = max(self.odd, min(0.6, self.odd + 0.04)) if fits < 0.35 else max(0.0, self.odd - 0.03) if fits > 0.6 else self.odd  # (that makes it doubt; only tags make it start afresh)

    # ---- for the decider

    def marks(self, t: float) -> list[tuple[float, np.ndarray]]:
        """Tags that it ought to be able to read from here, best first: (how good, where to look)."""
        out = []
        x, y, a = self.pose
        for i in self.tags.values():
            v = self.m[i : i + 2] - self.m[:2]
            r = float(np.hypot(*v))
            slant = abs(wrap(math.atan2(-v[1], -v[0]) - self.m[i + 2]))
            if 0.35 < r < 3.2 and slant < 1.0:
                off = abs(wrap(math.atan2(v[1], v[0]) - a))
                out.append(((1.0 - 0.25 * r) * math.cos(slant) - 0.35 * max(off - 0.8, 0.0), np.array([*self.m[i : i + 2], 0.30])))
        return sorted(out, key=lambda q: -q[0])

    def state(self, s):
        """The body's state as it believes it: turned and moved from what is so to what it reckons (the simulator's ``s``; on the robot it is filled in from ``pose`` directly)."""
        x, y, w = self.pose
        a = w - s.yaw
        c, n = math.cos(a), math.sin(a)
        R = np.array([[c, -n], [n, c]])
        pos, head, face = s.pos.copy(), s.head_pos.copy(), s.head_dir.copy()
        head[:2] = np.array([x, y]) + R @ (s.head_pos[:2] - s.pos[:2])
        pos[:2] = x, y
        face[:2] = R @ s.head_dir[:2]
        return dataclasses.replace(s, pos=pos, yaw=w, head_pos=head, head_dir=face, vel=R @ np.asarray(s.vel))


def ranges(m, eye, bearing, boxes) -> np.ndarray:
    """How far the floor would be free from there, by the map."""
    c, s = math.cos(m[2]), math.sin(m[2])
    o = np.array([m[0] + c * eye[0] - s * eye[1], m[1] + s * eye[0] + c * eye[1]])
    a = m[2] + bearing
    u = np.stack([np.cos(a), np.sin(a)], axis=1)
    u = np.where(np.abs(u) < 1e-6, 1e-6, u)
    lo_, hi_ = (boxes[None, :, :2] - boxes[None, :, 2:] - o) / u[:, None], (boxes[None, :, :2] + boxes[None, :, 2:] - o) / u[:, None]
    lo, hi = np.minimum(lo_, hi_).max(axis=2), np.maximum(lo_, hi_).min(axis=2)
    r = np.where((hi >= np.maximum(lo, 0.0)) & (lo > 0.0), lo, 9.0)
    return r.min(axis=1)


def correct(pose, cov, sightings: list[Sighting], tags: dict[str, tuple]) -> tuple[tuple, np.ndarray]:
    """For a known map (tag -> x, y, yaw): the pose put right by what is seen."""
    w = Where(pose)
    w.P = np.asarray(cov, dtype=float).copy()
    for k, at in tags.items():
        w.tags[k] = len(w.m)
        w.m = np.concatenate([w.m, at])
        w.P = np.block([[w.P, np.zeros((len(w.P), 3))], [np.zeros((3, len(w.P))), np.eye(3) * 1e-6]])
    w.see(sightings)
    return w.pose, w.cov.copy()


# ------------------------------------------------------------------------------------------------ the map it draws on a tour

DEEP = dict(sofa=0.85, bookshelf=0.35, toy_box=0.45, counter=0.3, stairs_up=1.1, stairs_down=0.9, coffee_table=0.55, goal=0.3, banister=0.05)  # m: how deep such things mostly are, for the side it has not seen
ROUND = dict(chair=0.22, table_leg=0.035)
STOP = dict(dock=0.12, front_door=0.45, stairs_down=0.6, kitchen=0.0, dining_table=0.35, rug=0.0, sofa=0.5, coffee_table=0.4, bookshelf=0.5, toy_box=0.4, counter=0.5, goal=0.45)  # m: how close it goes to one of these
NAMES = dict(stairs_up="the stairs going up", stairs_down="the stairs going down", dock="your charging dock", counter="the kitchen counter", goal="the little goal")


@dataclasses.dataclass
class Thing:
    """Something on the map. As the house's own list has it (quark/world.py Obstacle), so that whoever reads that can read this."""

    kind: str
    pos: np.ndarray
    radius: float = 0.0
    box: tuple = ()
    name: str = ""
    solid: bool = True
    stop: float | None = None
    seen_from: tuple = ()  # where it stood when it was told what this is

    def gap(self, p) -> float:
        d = np.asarray(p[:2], dtype=float) - self.pos
        if self.box:
            q = np.abs(d) - np.asarray(self.box)
            return float(np.hypot(*np.maximum(q, 0.0)) + min(max(q[0], q[1]), 0.0))
        return float(np.hypot(*d)) - self.radius


class Map:
    CAP, CUT = 1.0 / (0.02 + 0.05 * 1.2**2) ** 2, 0.03  # for ``whole``: no look counts for more than one from 1.2 m; what is left out at either end of a thing

    def __init__(self):
        self.points: dict[str, list] = {}  # what -> (x, y, how sure, seen from x, y)
        self.things: dict[str, Thing] = {}
        self.areas: list[tuple[str, float, float]] = []  # the names of rooms, each where the owner said it
        self.tags: dict = {}
        self.told: list[tuple[int, dict]] = []  # (at which step of the tour, what the owner said there)
        # A robot whose eyes do not see where the floor ends (robot/mind/tour.py) knows the floor by having walked on it: points 5 cm apart. Empty: the outlines of things say it all
        self.walked: list[tuple[float, float]] = []
        self.on: dict[str, str] = {}  # tag -> the thing it hangs on
        self.met: list[tuple[float, float]] = []  # where it has met something beside that (trodden.py)
        self.stairs_told = False  # somebody has said where stairs go down, or that there are none (robot/mind/tour.py): only then does it walk beside where it has been led (trodden.py)
        self.scale = 1.0  # by how much its gyro counts too little of a turn: found on the tour
        self.by_sheets = False  # True: how far out its place may be is reckoned by how the sheets hang to one another (``locate``; generation 23)
        self.whole = False  # True: a thing is as long as it has seen it to be, from near or far (``close``; generation 22)

    # ---- drawing it

    def note(self, where: Where, floor: dict) -> None:
        """What it sees of the furniture from where it believes it is."""
        cam, _ = where._camera(floor["eye"])
        rug = floor.get("rug", ((), ()))
        for b, r, w in [*zip(floor["bearing"], floor["distance"], floor["what"]), *((b, r, "rug") for b, r in zip(*rug))]:
            if w in ("person", "") or r > 2.3:
                continue
            a = where.m[2] + b
            self.points.setdefault(w, []).append((cam[0] + r * math.cos(a), cam[1] + r * math.sin(a), 1.0 / (0.02 + 0.05 * r * r) ** 2, cam[0], cam[1]))

    def call(self, name: str, at, area: bool = False, kind: str = "", radius: float = 0.3, solid: bool = False) -> None:
        """The owner says: "this is the ..."."""
        if area:
            self.areas.append((name, float(at[0]), float(at[1])))
        if kind:
            self.things[kind] = Thing(kind, np.array(at[:2], dtype=float), radius, (), NAMES.get(kind, f"the {kind.replace('_', ' ')}"), solid, STOP.get(kind))

    def close(self, where: Where, log: list | None = None, start=None) -> None:
        """The tour is over. It goes over all of it again in its mind, now that it knows where the tags are: what it saw before it came back to a tag it knew was drawn askew.
        Then outlines round what it has seen of each thing."""
        for again in range(3 if log else 0):
            n = len(where.m)
            w = Where(start)
            w.tags, w.learning = dict(where.tags), True
            w.m = np.concatenate([w.m, where.m[3:]])
            w.P = np.block([[w.P, np.zeros((3, n - 3))], [np.zeros((n - 3, 3)), where.P[3:, 3:] * 4.0 + np.eye(n - 3) * 0.02**2]])
            self.points = {}
            said = {i: x for i, x in self.told}
            for i, ((a, l, turn), tags, floor) in enumerate(log):
                w.move(a, l, turn)
                if tags:
                    w.see(tags)
                if floor is not None and len(floor["distance"]) and again == 2:
                    self.note(w, floor)
                if i + 1 in said and again == 2:
                    x, (px, py, pa) = said[i + 1], w.pose
                    self.call(x.get("area", ""), (px, py), area="area" in x)
                    if "kind" in x:
                        r = x.get("ahead", 0.0)
                        self.call(x["kind"], (px + r * math.cos(pa), py + r * math.sin(pa)) if x["kind"] != "dining_table" else (px, py - r), kind=x["kind"], radius=x["radius"])
                        self.things[x["kind"]].seen_from = (px, py, pa)
            where = w
        if log:
            self._square(where)
        before = set(self.things)
        for kind, pts in self.points.items():
            p = np.array(pts)
            if kind == "wall":
                for i, (mid, half) in enumerate(_walls(p)):
                    self.things[f"wall{i}"] = Thing("wall", mid, float(min(half)), tuple(half))
                continue
            for i, q in enumerate(_heaps(p, 0.16 if kind == "table_leg" else 0.30)):
                if len(q) < (6 if kind in ROUND else 12):
                    continue
                name = kind if not i and kind not in ("chair", "table_leg", "banister") else f"{kind}{i}"
                if kind in ROUND:
                    v = q[:, :2] - q[:, 3:5]
                    c = q[:, :2] + ROUND[kind] * v / np.maximum(np.hypot(*v.T), 0.05)[:, None]  # (what is seen is its near side)
                    self.things[name] = Thing(kind, np.average(c, axis=0, weights=q[:, 2]), ROUND[kind])
                    continue
                lo, hi = (_share(q[:, :2], q[:, 2], x) for x in (0.05, 0.95))
                if self.whole and kind != "rug":  # (near by it sees sharper, and so what it had once been near counted for so much that the rest fell off: the counter lost 40 to 130 cm of its 170)
                    lo, hi = (_share(q[:, :2], np.minimum(q[:, 2], self.CAP), x) for x in (self.CUT, 1 - self.CUT))
                eye, deep = np.average(q[:, 3:5], axis=0, weights=q[:, 2]), DEEP.get(kind, 0.3)
                if kind != "rug":
                    for k in (0, 1):  # a side it has only seen edge on: it goes on behind for as much as such things do
                        if hi[k] - lo[k] < 0.35 * deep:
                            if eye[k] < lo[k]:
                                hi[k] = lo[k] + deep
                            else:
                                lo[k] = hi[k] - deep
                for k in (0, 1):  # a side that it has seen from in front lies in the middle of what it saw of it, not at the edge of the scatter
                    mid = np.abs(q[:, 1 - k] - (lo[1 - k] + hi[1 - k]) / 2) < 0.4 * (hi[1 - k] - lo[1 - k]) + 0.02
                    for edge, s in ((lo, 1.0), (hi, -1.0)):
                        on = mid & (s * (q[:, k] - edge[k]) < 0.30) & (s * (edge[k] - q[:, 3 + k]) > 0.15)
                        if on.sum() >= 8:
                            edge[k] = _share(q[on][:, [k]], q[on, 2], 0.5)[0]
                self.things[name] = Thing(kind, (lo + hi) / 2, float(min(hi - lo) / 2), tuple((hi - lo) / 2), "" if kind == "banister" else NAMES.get(kind, f"the {kind.replace('_', ' ')}"), kind not in ("rug", "stairs_down"), STOP.get(kind))
        # what it has looked right through is not there (a shadow taken for the foot of a wall, time and again from the same spot)
        rays = np.array([q for k, pts in self.points.items() if k != "rug" for q in pts]).reshape(-1, 5)
        for name in [k for k, t in self.things.items() if t.solid and k not in before]:
            t = self.things[name]
            half = np.array(t.box or (t.radius, t.radius))
            v = rays[:, :2] - rays[:, 3:5]
            far = np.maximum(np.hypot(*v.T), 1e-6)
            u = np.where(np.abs(v / far[:, None]) < 1e-6, 1e-6, v / far[:, None])
            a, b = (t.pos - half - rays[:, 3:5]) / u, (t.pos + half - rays[:, 3:5]) / u
            lo, hi = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
            through = (hi > np.maximum(lo, 0.0)) & (lo > 0.0) & (far > hi + 0.25)
            hit = (hi > np.maximum(lo, 0.0)) & (np.abs(far - lo) < 0.20)
            if through.sum() > max(0.6 * hit.sum(), 8):
                del self.things[name]
        if self.whole:
            self._complete()
        legs = [t.pos for t in self.things.values() if t.kind == "table_leg"]
        if legs and "dining_table" in self.things:
            t, legs = self.things["dining_table"], np.array(legs)
            t.pos, t.radius, t.box = (legs.min(axis=0) + legs.max(axis=0)) / 2, 0.6, tuple(np.maximum((legs.max(axis=0) - legs.min(axis=0)) / 2 + 0.05, 0.3))
        if "front_door" in self.things and start is not None:  # it was shown the door from in front of it: the door is where the wall is
            t = self.things["front_door"]
            box = np.array([(*q.pos, *q.box) for q in self.things.values() if q.kind == "wall"]).reshape(-1, 4)
            if len(box):
                r = float(ranges((*t.seen_from[:2], t.seen_from[2]), (0.0, 0.0), np.zeros(1), box)[0])
                if r < 1.6:
                    t.pos = np.array([t.seen_from[0] + (r + 0.03) * math.cos(t.seen_from[2]), t.seen_from[1] + (r + 0.03) * math.sin(t.seen_from[2])])
        if "sofa" in self.things:  # "and that is the window, over the sofa"
            t = self.things["sofa"]
            self.things["window"] = Thing("window", t.pos + np.array([0.0, -t.box[1]]), 0.3, (), "the window", False, 0.6)
        self.tags = {"where": {k: i - 3 for k, i in where.tags.items()}, "m": where.m[3:].tolist(), "P": where.P[3:, 3:].tolist()}
        self.points = {}

    def _complete(self) -> None:
        """What it has not seen, and what is there all the same: a table stands on four legs, and between the end of a counter and the wall less than 65 cm further on nobody passes."""
        legs = np.array([t.pos for t in self.things.values() if t.kind == "table_leg"]).reshape(-1, 2)
        if len(legs) > 1 and (np.ptp(legs, axis=0) > 0.45).all():
            lo, hi = legs.min(axis=0), legs.max(axis=0)
            for i, q in enumerate(((lo[0], lo[1]), (lo[0], hi[1]), (hi[0], lo[1]), (hi[0], hi[1]))):
                if float(np.hypot(*(legs - q).T).min()) > 0.3:
                    self.things[f"table_leg_{i}"] = Thing("table_leg", np.array(q), ROUND["table_leg"])
        for t in [t for t in self.things.values() if t.kind in ("counter", "bookshelf", "sofa", "toy_box", "stairs_up")]:
            for w in [w for w in self.things.values() if w.kind == "wall"]:
                k = int(w.box[0] > w.box[1])  # the axis across it
                off = w.pos - t.pos
                gap = abs(off[k]) - w.box[k] - t.box[k]
                if 0.0 < gap < 0.65 and abs(off[1 - k]) < w.box[1 - k] + t.box[1 - k] + 0.5:  # (that wall goes on behind it)
                    box, side = list(t.box), math.copysign(1.0, off[k])
                    box[k] += gap / 2
                    t.pos = t.pos + side * gap / 2 * np.eye(2)[k]
                    t.box = tuple(box)

    def _square(self, where: Where) -> None:
        """Walls stand square to one another. Which way they run says how far askew the map has come out (its own first idea of east was its heading on the dock): the whole of it is turned straight."""
        p = np.array(self.points.get("wall", ()))
        if len(p) < 60:
            return

        def sharp(a: float) -> float:
            c, s = math.cos(a), math.sin(a)
            u = np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]])
            return sum(float((np.histogram(x, bins=np.arange(x.min() - 0.1, x.max() + 0.1, 0.05), weights=p[:, 2])[0] ** 2).sum()) for x in u)

        A = np.radians(np.arange(-20, 20.01, 0.5))
        S = np.convolve([sharp(a) for a in A], [0.25, 0.5, 0.25], mode="same")
        a = float(A[int(np.argmax(S))])
        c, s = math.cos(a), math.sin(a)
        R = np.array([[c, s], [-s, c]])
        for pts in self.points.values():
            pts[:] = [(*(R @ q[:2]), q[2], *(R @ q[3:5])) for q in np.array(pts)]
        for t in self.things.values():
            t.pos = R @ t.pos
            if t.seen_from:
                t.seen_from = (*(R @ np.array(t.seen_from[:2])), wrap(t.seen_from[2] - a))
        self.areas = [(n, *map(float, R @ [x, y])) for n, x, y in self.areas]
        for i in where.tags.values():
            where.m[i : i + 2], where.m[i + 2] = R @ where.m[i : i + 2], wrap(where.m[i + 2] - a)
        G = np.eye(len(where.m))
        for i in [0, *where.tags.values()]:
            G[i : i + 2, i : i + 2] = R
        where.m[:2], where.m[2] = R @ where.m[:2], where.m[2] - a
        where.P = G @ where.P @ G.T

    # ---- using it

    def tracks(self, Track) -> dict:
        """The map as the decider wants it."""
        return {k: Track(k, "obstacle", t.kind, np.asarray(t.pos, dtype=float).copy(), 0.1, -100.0, 0.0, radius=float(t.radius), box=tuple(t.box), solid=t.solid, stop=t.stop) for k, t in self.things.items()}

    def outlines(self) -> np.ndarray:
        """Everything the floor ends at, as boxes."""
        return np.array([(*t.pos, *(t.box or (t.radius, t.radius))) for t in self.things.values() if t.solid or t.kind == "stairs_down"]).reshape(-1, 4)

    def locate(self, pose, sd) -> Where:
        """A pose on this map, as well as it is known."""
        w = Where(pose, sd)
        w.tags = {k: i + 3 for k, i in self.tags["where"].items()}
        n = len(self.tags["m"])
        w.m = np.concatenate([w.m, self.tags["m"]])
        P = np.array(self.tags["P"]).reshape(n, n)
        w.P = np.block([[w.P, np.zeros((3, n))], [np.zeros((n, 3)), to_one_another(np.array(self.tags["m"]), P) if self.by_sheets and n > 6 else P]])
        return w

    def area(self, p) -> str:
        """Which room this is: the one whose name was said nearest to here."""
        if not self.areas:
            return "somewhere in the house"
        return "in " + min(self.areas, key=lambda a: math.hypot(a[1] - p[0], a[2] - p[1]))[0]

    def near(self, p) -> str:
        """Where something on the floor lies, in words."""
        k = [(t.gap(p), t.name) for t in self.things.values() if t.name and t.kind not in ("rug", "kitchen")]
        s = self.things.get("stairs_down")
        if s is not None and s.gap(p) < 0.32:  # (its map is some ten centimetres out)
            return "right at the top of the stairs going down"
        if k and min(k)[0] < 0.8:
            return f"by {min(k)[1]}"
        r = self.things.get("rug")
        if r is not None and r.gap(p) < 0:
            return "on the rug"
        return "on the floor, " + self.area(p)

    def save(self, path) -> None:
        d = dict(things={k: dict(kind=t.kind, pos=np.round(t.pos, 4).tolist(), radius=round(t.radius, 4), box=[round(float(x), 4) for x in t.box], name=t.name, solid=t.solid, stop=t.stop) for k, t in self.things.items()}, areas=self.areas, tags=self.tags)
        if self.walked:
            d["walked"] = [(round(float(x), 2), round(float(y), 2)) for x, y in self.walked]
        if self.on:
            d["on"] = self.on
        if self.met:
            d["met"] = [(round(float(x), 2), round(float(y), 2)) for x, y in self.met]
        if self.scale != 1.0:
            d["scale"] = self.scale
        if self.stairs_told:
            d["stairs_told"] = True
        Path(path).write_text(json.dumps(d))

    @classmethod
    def load(cls, path) -> "Map":
        d, m = json.loads(Path(path).read_text()), cls()
        m.things = {k: Thing(t["kind"], np.array(t["pos"]), t["radius"], tuple(t["box"]), t["name"], t["solid"], t["stop"]) for k, t in d["things"].items()}
        m.areas, m.tags = [tuple(a) for a in d["areas"]], d["tags"]
        m.walked, m.on, m.met = [tuple(p) for p in d.get("walked", [])], dict(d.get("on", {})), [tuple(p) for p in d.get("met", [])]
        m.scale, m.stairs_told = float(d.get("scale", 1.0)), bool(d.get("stairs_told", False))
        return m


def to_one_another(m: np.ndarray, P: np.ndarray) -> np.ndarray:
    """What the sheets may be out by to one another. The tour reckons from where it began, and so the sheet that it came to last may be out by 37 cm; but the floor, the things and its own place lie
    out by the same with it, and it goes by nothing else. (To one another they are 4 cm out in the middle, 9 at most, on twelve maps; it had felt unsure in the kitchen always, stood still every
    six seconds to look for a sheet, and said that it did not know whether it was there.) What is left when the whole of it may be moved and turned; twice that, for all it does not know."""
    n = len(m)
    x, y = m[0::3] - m[0::3].mean(), m[1::3] - m[1::3].mean()
    H, w = np.zeros((n, 3)), np.ones(n)
    H[0::3, 0], H[1::3, 1], H[0::3, 2], H[1::3, 2], H[2::3, 2], w[2::3] = 1.0, 1.0, -y, x, 1.0, 0.0
    S = np.eye(n) - H @ np.linalg.solve((H.T * w) @ H, H.T * w)
    return 2.0 * S @ P @ S.T + np.diag(np.where(w > 0, 0.02**2, 0.01**2))


def _share(x: np.ndarray, w: np.ndarray, q: float) -> np.ndarray:
    """The value below which that share of the weight lies, for each column."""
    out = []
    for k in range(x.shape[1]):
        i = np.argsort(x[:, k])
        c = np.cumsum(w[i])
        out.append(x[i[int(np.searchsorted(c, q * c[-1]))], k])
    return np.array(out)


def _heaps(p: np.ndarray, near: float) -> list[np.ndarray]:
    """Points that belong together: each within ``near`` of another. The largest heap first."""
    cell = np.floor(p[:, :2] / near).astype(int)
    seen: dict[tuple, int] = {}
    cells = {}
    for i, c in enumerate(map(tuple, cell)):
        cells.setdefault(c, []).append(i)
    cells = {c: v for c, v in cells.items() if len(v) >= 2}
    n = 0
    for c in cells:
        if c in seen:
            continue
        todo = [c]
        while todo:
            a = todo.pop()
            if a in seen:
                continue
            seen[a] = n
            todo += [b for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (b := (a[0] + dx, a[1] + dy)) in cells and b not in seen]
        n += 1
    heaps = [np.concatenate([p[cells[c]] for c, k in seen.items() if k == i]) for i in range(n)]
    return sorted(heaps, key=lambda h: -h[:, 2].sum())


def _walls(p: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Straight walls along the two directions of the house, from points on them: the best supported line first."""
    out, left = [], np.ones(len(p), dtype=bool)
    thick = 0.12
    for _ in range(24):
        best = None
        for k in (0, 1):
            x = p[left, k]
            if len(x) < 12:
                return out
            grid = np.arange(x.min() - 0.05, x.max() + 0.1, 0.03)
            h = np.array([np.sum(p[left, 2] * (np.abs(x - g) < 0.09)) for g in grid]) if len(grid) < 600 else np.zeros(1)
            i = int(np.argmax(h))
            if best is None or h[i] > best[0]:
                best = (h[i], k, grid[i])
        _, k, at = best
        on = left & (np.abs(p[:, k] - at) < 0.16)
        if on.sum() < 12:
            break
        at = float(np.average(p[on, k], weights=p[on, 2]))
        s = np.sort(p[on, 1 - k])
        cut = np.flatnonzero(np.diff(s) > 1.1)  # (a wall goes on behind a sofa; not through a doorway of more than a metre)
        for a, b in zip([0, *(cut + 1)], [*cut, len(s) - 1]):
            if b - a < 8 or s[b] - s[a] < 0.25:
                continue
            side = float(np.sign(np.average(p[on, 3 + k], weights=p[on, 2]) - at)) or 1.0  # it is seen from this side: its thickness lies behind
            mid, half = np.zeros(2), np.zeros(2)
            mid[k], half[k] = at - side * thick / 2, thick / 2
            mid[1 - k], half[1 - k] = (s[a] + s[b]) / 2, (s[b] - s[a]) / 2 + 0.05
            out.append((mid, half, float(p[on, 2][(p[on, 1 - k] >= s[a]) & (p[on, 1 - k] <= s[b])].sum()), k))
        left &= ~on
    keep = []
    for w in sorted(out, key=lambda w: -w[2]):  # half a metre before or behind a wall there is no second one: that is the same, seen from too far off or while it was out in its reckoning
        k = w[3]
        along = lambda v: min(w[0][1 - k] + w[1][1 - k], v[0][1 - k] + v[1][1 - k]) - max(w[0][1 - k] - w[1][1 - k], v[0][1 - k] - v[1][1 - k])
        if not any(v[3] == k and abs(v[0][k] - w[0][k]) < 0.6 and along(v) > 0.4 * w[1][1 - k] for v in keep):
            keep.append(w)
    return [(m, h) for m, h, _, _ in keep]
