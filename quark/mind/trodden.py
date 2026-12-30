"""The floor of a robot whose eyes do not see where it ends (generation 23; decider ``feels_floor``). Runs on the robot as it stands: numpy, and scipy's tree.

Its eyes read printed sheets, see people and a ball, and of walls, tables and chairs nothing. So until generation 22 its floor was where it had been led on the tour, and 20 cm to either side:
38 in 100 of the floor that it could stand on, in the simulated house. To a place 90 cm away it once went right round the house, 13 m, and gave up on the way; and whoever stood in the middle of the
room stood where there was no floor. Now there are four kinds of ground:

known      where it has walked, and WALKED to either side; led or by itself. What it walks on becomes known, and is kept in map.json
doubtful   what it has been led round, and a hand's breadth (CLOSE) beside where it was led; unless a thing stands there that it knows. It goes there if the way over known ground is much longer,
           more slowly (CAREFUL), not through gaps between things that it has not been through, and feels its way: it notices what it stands against, remembers the place and finds another way
           (against.py), and its floor sensors stop it at an edge. The further from ground that it knows the more it doubts, and the longer a way round it takes instead; behind a sheet there is a wall
elsewhere  as far as FAR from ground that it knows: only if nothing else leads there, or back from there (somebody has set it down). There are the walls
none       beyond that. And KEEP round stairs that go down and round every edge that it has found, but for where it was led there: a stair is a real fall

It trusts no ground at all unless somebody has told it on the tour whether there are stairs or steps going down (``Map.stairs_told``; robot/mind/tour.py asks): then it is as generation 22.

By the robot's own program (``python -m quark.wall_trials --wired``), 96 errands of 96 robots that nobody had used before, generation 22 as it was led until then, and this, led along the walls as well: done
48 and 90 (8 and 0 of them back to somebody else than whoever had sent it), 75.9 and 45.9 s each (100 for one not done), into things 141 and 61 times, falls 1 and 2. This floor is a part of that: of the 96
errands of 45000 to 45095 version 22 did 41, knowing whose "you" is (plan.py) 72, on the longer tour without this floor 67, with it 93. Five minutes about the stairs, 96 robots: no sole over the edge,
before and after."""

from __future__ import annotations

import math

import numpy as np

CELL = 0.05  # m
WALKED = 0.20  # m: so far to the side of where it has walked it takes the floor to go on
FAR = 1.5  # m from there: and beyond that there is none for it
KEEP = 1.0  # m round stairs and edges
CLOSE = 0.45  # m: two stretches of its way less than twice that apart are taken to close a ring
BESIDE, INSIDE, OUT, MET = 2.0, 1.0, 30.0, 20.0  # what a metre costs beside the metre itself: at WALKED from its trail, for a trail runs along things (none on the trail; the chairs at the table it
# had met in 17 of 96 errands, always at the edge of floor that it knew); well inside what it was led round; outside all that, and behind a sheet; and within ROUND of a place where it has met
# something: whoever led it round that has not said what stands there
ROUND = 1.5  # m
CAREFUL = 0.75  # its pace there, of the usual one
ALONG, ROOM = 2.5, 0.20  # m: so far to either side of a sheet its wall goes on, as long as it has not walked behind it; and so much room its body needs before that


class Trodden:
    """Stands where the decider's ``walked`` was: the tree of all places where it has walked (``query``, ``mins``, ``maxes``), and what it thinks of the ground beside them."""

    def __init__(self, map_):
        from scipy.spatial import cKDTree

        self.map, self.new, self.things = map_, [], map_.met  # (new: walked since the tree was made; things: where it has met something on doubtful ground, kept with the map)
        self.at = np.array(map_.walked, dtype=float).reshape(-1, 2)
        self.tree = cKDTree(self.at)
        self.x0, self.y0 = self.at.min(axis=0) - FAR
        n = np.ceil((self.at.max(axis=0) + FAR - (self.x0, self.y0)) / CELL).astype(int) + 1
        self.n = int(n[0]), int(n[1])
        gx, gy = np.meshgrid(self.x0 + np.arange(self.n[0]) * CELL, self.y0 + np.arange(self.n[1]) * CELL, indexing="ij")
        self.cells = np.stack([gx, gy], axis=-1)
        self.far = self.tree.query(self.cells.reshape(-1, 2))[0].reshape(self.n)  # m from where it has walked
        self._look()

    # ---- what the tree is asked for

    @property
    def mins(self):
        return self.at.min(axis=0)

    @property
    def maxes(self):
        return self.at.max(axis=0)

    def query(self, p):
        return self.tree.query(p)

    # ---- the ground beside it

    def _look(self) -> None:
        """What nothing changes but new stairs, a sheet that hangs somewhere else, or where it has walked."""
        from scipy.ndimage import label

        out, known = np.interp(self.far, (WALKED, CLOSE), (BESIDE, INSIDE)), self.far <= WALKED
        part, _ = label(self.far > CLOSE)
        rim = np.concatenate([part[0], part[-1], part[:, 0], part[:, -1]])
        out[np.isin(part, np.unique(rim[rim > 0]))] += OUT
        shut = np.zeros(self.n, dtype=bool)
        for q, n in self._walls():
            v = self.cells - q
            behind, aside = -(v @ n), v @ np.array([-n[1], n[0]])
            w = self.at - q
            b, a = -(w @ n), w @ np.array([-n[1], n[0]])
            w = a[(b > 0.10) & (b < 1.2)]  # (where it has walked behind it there is no wall)
            lo, hi = max(w[w <= 0.0].max(initial=-ALONG) + 0.4, -ALONG), min(w[w > 0.0].min(initial=ALONG) - 0.4, ALONG)
            out[(behind > -ROOM) & (aside > lo) & (aside < hi)] += OUT
            shut |= (behind > -ROOM) & (behind < 0.3) & (np.abs(aside) < 0.3)  # (right before a sheet, and behind it)
        tables = [self._gap(t) for t in self.map.things.values() if t.kind == "dining_table" and not t.solid]  # (legs and chairs stand there, it does not know where)
        for gap in tables:
            out[gap < 0.1] += OUT
        out[self.far > FAR] = np.inf
        self.edges = [t for t in self.map.things.values() if t.kind == "stairs_down"]
        for t in self.edges:
            out[self._gap(t) < KEEP] = np.inf
        for q in self.things:
            out[np.hypot(*np.moveaxis(self.cells - q, 2, 0)) < ROUND] += MET
        out[shut] = np.inf
        out[known] = BESIDE * (self.far[known] / WALKED) ** 2
        for gap in tables:
            out[known & (gap < 0.0)] += BESIDE
        self.doubts = out

    def _from(self, t, p: np.ndarray) -> float:
        q = np.abs(p - np.asarray(t.pos)[:2]) - np.asarray(t.box or (t.radius, t.radius))
        return float(np.hypot(*np.maximum(q, 0.0)) + min(q.max(), 0.0))

    def _gap(self, t) -> np.ndarray:
        q = np.abs(self.cells - np.asarray(t.pos)[:2]) - np.asarray(t.box or (t.radius, t.radius))
        return np.hypot(*np.moveaxis(np.maximum(q, 0.0), 2, 0)) + np.minimum(q.max(axis=2), 0.0)

    def _walls(self) -> list:
        """(a point on it, the way it looks) of the wall that each sheet hangs on, or the thing that it hangs on stands against."""
        from .where import DEEP

        m, out = self.map.tags.get("m", []), []
        for k, i in self.map.tags.get("where", {}).items():
            n = np.array([math.cos(m[i + 2]), math.sin(m[i + 2])])
            t = self.map.things.get(self.map.on.get(k, ""))
            out.append((np.array(m[i : i + 2]) - (DEEP.get(t.kind, 0.4) if t is not None and t.solid else 0.05) * n, n))
        return out

    def _of(self, field: np.ndarray, p, else_) -> np.ndarray:
        p = np.atleast_2d(np.asarray(p, dtype=float))[:, :2]
        i, j = np.rint((p[:, 0] - self.x0) / CELL).astype(int), np.rint((p[:, 1] - self.y0) / CELL).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < self.n[0]) & (j < self.n[1])
        out = np.full(len(p), else_)
        out[ok] = field[i[ok], j[ok]]
        return out

    def doubt(self, p) -> np.ndarray:
        """At each point what a metre there costs beside the metre itself: none on its own trail, up to BESIDE at the edge of the floor that it knows; inf, there is no floor for it."""
        return self._of(self.doubts, p, np.inf)

    def sure(self, p) -> np.ndarray:
        """Is it floor that it knows?"""
        return self._of(self.far, p, 9.0) <= WALKED

    # ---- as it goes

    def tread(self, x: float, y: float) -> bool:
        """It stands here, and is sure of its place. True: this was new to it. (Near stairs it learns nothing: it may have been called there.)"""
        p = np.array([x, y])
        if any(self._from(t, p) < KEEP for t in self.edges):  # (it may walk 20 cm beside where it was led there; were that learnt, its floor would creep towards the edge, a hand's breadth a walk)
            return False
        if np.isinf(self.doubt(p)[0]) or float(self.tree.query(p)[0]) < CELL or any(float(np.hypot(*(q - p))) < CELL for q in self.new):
            return False
        self.new.append(p)
        self.things[:] = [q for q in self.things if math.hypot(q[0] - x, q[1] - y) > WALKED]  # (it stands where something stood)
        self.map.walked.append((float(x), float(y)))
        i, j = int(round((x - self.x0) / CELL)), int(round((y - self.y0) / CELL))
        r = int(FAR / CELL) + 1
        w = np.s_[max(i - r, 0) : i + r + 1, max(j - r, 0) : j + r + 1]
        self.far[w] = np.minimum(self.far[w], np.hypot(*np.moveaxis(self.cells[w] - p, 2, 0)))
        if len(self.new) >= 6:  # (every 30 cm)
            self.learn()
        return True

    def met(self, p) -> None:
        """Something stands there."""
        p = np.asarray(p, dtype=float)[:2]
        if float(self.tree.query(p)[0]) > WALKED:
            self.things.append((float(p[0]), float(p[1])))
            self._look()

    def forget(self) -> None:
        self.things.clear()
        self._look()

    def learn(self) -> None:
        from scipy.spatial import cKDTree

        if self.new:
            self.at, self.new = np.concatenate([self.at, np.array(self.new)]), []
            self.tree = cKDTree(self.at)
        self._look()
