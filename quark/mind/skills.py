"""The two moves that take the whole body and a plan of their own (generation 18): right round something; the ball to somewhere.

The brain names them in its plans ("ring coffee_table 2 left", "push goal": quark/mind/plan.py). This is the part that knows how, and
that says afterwards how it went.

ring     The smallest loop round the thing that a duck fits through, found on a map of what it knows and sees. If something stands
         too close to it, the smallest loop goes round both; if it stands against a wall there is none, and it says so.
         Done when the angle walked about the thing's middle has passed 345 degrees a lap.
push     Many small touches, by walking into the ball. What leaves a foot that way goes 15 degrees off to either side (the spread of 1,000 touches, the
         wildest 3% left out; half of them are within 8) and rolls 0.2 to 1.1 m (STRIKE), so it never tries to score from far off. (Up to generation 19
         this said 20 degrees, whatever is done about it. Part of that was the simulator's floor, which bends the way of a rolling ball by another 5 or
         so: quark/body.py ``straight_ball``.) It gets behind the ball, with one foot on the line, taps it on, looks where it went, and aims again, for
         KICK_S at the most. Lining up is done by stepping sideways: turning to and fro it hit half as well.
         It hardly steps backwards: backwards and sideways at once is where these legs fall (1.4 times a minute; walking on, 0.07).

         With a real kick (quark/kick.py; decider ``swing``) a push is one or two of those instead, planned by where each will come to rest (line_up_kick).

Everything here works from what the decider has: where it is, the furniture it knows, and what its eyes report of the ball.
"""

from __future__ import annotations

import math

import numpy as np

from ..kick import SLOWS
from ..senses import wrap

CELL = 0.05  # m: the map's squares
FAIR = 5.0  # what a metre more or less costs on ground that it may well be sent to (trodden.py: more than that is behind a sheet, outside all that it knows, or where it has met something)
DOUBTED = 0.06  # m: so much more room it wants beside things on ground of which it is not sure (trodden.py): through no gap that it does not know
AIR = 0.12  # m: what ``Ground.way`` leaves beyond the room that its body needs, where there is that much
BODY, FEET, EDGE = 0.17, 0.12, 0.42  # m of room from its middle: past furniture and people; past a toy on the floor; from the drop at the stairs
SIDE, BACK = 0.13, 0.03  # m/s: sideways and backwards (the legs were trained up to 0.15 and 0.20)
BACKWARDS = 0.15  # m/s: straight back, with no step to the side and no turn: 2 falls in 192 stretches of 1.2 m, half of them on a rug
EASY = 0.30  # m: with this much room or more it does not mind how close things are

# How legs v8 strike a ball 9 cm across, from some 400 touches made while playing: walking speed asked, how far to the side of its middle
# the ball should lie (m), how far inwards the ball then leaves (rad), how far it rolls (m, median)
STRIKE = {"tap": (0.17, 0.083, -0.02, 0.50), "kick": (0.25, 0.090, -0.05, 0.70)}
RUNS = (0.40, 0.34, 0.28, 0.24)  # m: how far behind the ball it gets onto the line: the longest run-up there is room for
ACROSS, TURNED, NEAR = 0.35, 0.45, 0.22  # when the run begins: how far off the line (m for each metre behind), how far off the heading (rad); from where it goes at the strike's speed (m)
SCATTER, STRETCH = 0.085, 0.12  # what a real kick (quark/kick.py) is out by: rad to either side, share of the distance (standard deviations, rounded up)
OLD, SURE = 1.5, 0.6  # s: a look at the goal longer ago than this does not count (decider "by_sight"); how long it looks at the ball and the goal together before it says that it is in
KICK_T, MISS_T = 13.0, 30.0  # s: from lining up to the ball at rest and found again; what a miss costs on top
SHOT = (0.8, 2.1)  # m from the goal's line: when pushing the ball in, from here it is worth one real kick (decider "swing" 2), if the way is clear
KICK_S = 75.0  # s: as many touches as it likes in this time
LAP_S = 80.0  # s a lap, and it gives up


class Aim:
    """A place to go to, round or towards: a thing it knows (``track``), or just a point."""

    def __init__(self, at, track=None, name: str = "", look=None):
        self.at, self.track, self.name, self.look = np.asarray(at, dtype=float), track, name, look  # (look: a point high up that it is looked at by)


class Spot:
    """A bare point, where a thing is wanted."""

    kind, size, box, radius, width, solid, stop, id = "spot", "spot", (), 0.0, 0.0, False, None, "spot"

    def __init__(self, pos, name: str):
        self.pos, self.name = np.asarray(pos, dtype=float), name


class Ground:
    """The floor as it knows it: what is in the way (boxes and discs, each with the room it needs), as a map to plan on."""

    WALKED = 0.20  # m: so far to the side of where it has walked it takes the floor to go on

    def __init__(self, boxes, discs, bounds, easy: float = EASY, walked=None):
        """``walked``: a KD tree of the places it has walked over, for a robot that knows its floor by nothing else: elsewhere there is none for it (robot/mind/tour.py)."""
        self.easy, self.walked, self.doubt = easy, walked, getattr(walked, "doubt", None)  # (``doubt``: beside that there is ground of which it is not sure, from generation 23: trodden.py)
        self.boxes = np.array(boxes, dtype=float).reshape(-1, 5)  # middle x, y, half x, half y, room
        self.discs = np.array(discs, dtype=float).reshape(-1, 4)  # middle x, y, radius, room
        self.x0, self.x1, self.y0, self.y1 = bounds
        self.nx, self.ny = int(round((self.x1 - self.x0) / CELL)), int(round((self.y1 - self.y0) / CELL))
        gx, gy = np.meshgrid(self.x0 + (np.arange(self.nx) + 0.5) * CELL, self.y0 + (np.arange(self.ny) + 0.5) * CELL, indexing="ij")
        self.at = np.stack([gx.ravel(), gy.ravel()], axis=1)
        self._spare = self._graph = None

    @property
    def spare(self) -> np.ndarray:
        if self._spare is None:
            self._spare = self.room(self.at)
        return self._spare

    def room(self, p) -> np.ndarray:
        """Room to spare at each point, beyond what each thing needs: below 0 it does not fit."""
        p = np.atleast_2d(np.asarray(p, dtype=float))[:, :2]
        out = np.full(len(p), 9.0)
        if len(self.boxes):
            q = np.abs(p[:, None] - self.boxes[None, :, :2]) - self.boxes[None, :, 2:4]
            d = np.hypot(*np.moveaxis(np.maximum(q, 0.0), 2, 0)) + np.minimum(q.max(axis=2), 0.0)
            out = np.minimum(out, (d - self.boxes[None, :, 4]).min(axis=1))
        if len(self.discs):
            d = np.hypot(*np.moveaxis(p[:, None] - self.discs[None, :, :2], 2, 0)) - self.discs[None, :, 2]
            out = np.minimum(out, (d - self.discs[None, :, 3]).min(axis=1))
        if self.doubt is not None:
            u = self.doubt(p)
            out = np.where(np.isinf(u), np.minimum(out, -0.5), out - DOUBTED * ~self.walked.sure(p))
        elif self.walked is not None:
            out = np.minimum(out, self.WALKED - self.walked.query(p)[0])
        return out

    def surely(self, a, b, least: float) -> bool:
        """Is it straight from a to b as sure that there is floor as ``least``?"""
        n = max(2, int(np.hypot(*(np.asarray(b) - np.asarray(a))) / 0.04) + 1)
        return self.doubt is None or bool((self.doubt(np.linspace(a, b, n)) <= least + 0.05).all())

    def index(self, p) -> int:
        i = int(np.clip((p[0] - self.x0) / CELL, 0, self.nx - 1))
        j = int(np.clip((p[1] - self.y0) / CELL, 0, self.ny - 1))
        return i * self.ny + j

    def nearest_free(self, p) -> int:
        d = np.hypot(*(self.at - np.asarray(p)[:2]).T) + np.where(self.spare > 0, 0.0, 50.0)
        return int(np.argmin(d))

    def graph(self, cut=None, tight: float = 4.0):
        """Eight neighbours a square; a step costs its length, and more where it is tight. ``cut``: (x, y, "+x") a line from a point
        to the edge of the map that no step may cross. ``tight``: by how much more, where it only just fits."""
        from scipy.sparse import csr_matrix

        i, j = np.divmod(np.arange(self.nx * self.ny), self.ny)
        free = self.spare > 0
        dear = 1.0 + tight * np.clip((self.easy - BODY - self.spare) / (self.easy - BODY), 0.0, 1.0) ** 2  # (so it keeps to the middle of a narrow way)
        if self.doubt is not None:
            dear = dear + np.minimum(self.doubt(self.at), 99.0)
        rows, cols, cost = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            ok = (i + di < self.nx) & (j + dj >= 0) & (j + dj < self.ny)
            a = np.flatnonzero(ok)
            b = (i[a] + di) * self.ny + j[a] + dj
            keep = free[a] & free[b]
            if cut is not None:
                keep &= ~self._crosses(self.at[a], self.at[b], cut)
            a, b = a[keep], b[keep]
            rows.append(a)
            cols.append(b)
            cost.append(CELL * math.hypot(di, dj) * 0.5 * (dear[a] + dear[b]))
        r, c, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(cost)
        n = self.nx * self.ny
        return csr_matrix((np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))), shape=(n, n))

    @staticmethod
    def _crosses(a, b, cut):
        x, y, way = cut
        k = 1 if way[1] == "x" else 0  # the axis that a crossing changes
        o, s = (x, y), 1.0 if way[0] == "+" else -1.0
        over = (a[:, k] < o[k]) != (b[:, k] < o[k])
        beyond = s * (0.5 * (a[:, 1 - k] + b[:, 1 - k]) - o[1 - k]) > 0
        return over & beyond

    def far(self, p) -> np.ndarray:
        """How far it is to walk from p to every square (infinite: no way)."""
        from scipy.sparse.csgraph import dijkstra

        if self._graph is None:
            self._graph = self.graph()
        return dijkstra(self._graph, indices=self.nearest_free(p) if self.doubt is None else self.way_in(p))

    def way_in(self, p, sure: float = 0.0) -> int:
        """The nearest floor that is more than a gap between two things: it may stand where there is none for it (near stairs, set down there), or be sent there. ``sure``: rather so many m further off
        for each that the way there costs more on ground of which it is not sure."""
        from scipy.sparse.csgraph import connected_components

        _, part = connected_components(self._graph, directed=False)
        free = self.spare > 0
        large = free & (np.bincount(part, weights=free)[part] > 150)
        return int(np.argmin(np.hypot(*(self.at - np.asarray(p)[:2]).T) + np.where(large, 0.0, 50.0) + sure * np.minimum(self.doubt(self.at), 99.0)))

    def reach(self, p) -> np.ndarray:
        return np.isfinite(self.far(p)) & (self.spare > 0)

    def clear_line(self, a, b, spare: float = 0.0) -> bool:
        n = max(2, int(np.hypot(*(np.asarray(b) - np.asarray(a))) / 0.04) + 1)
        return bool((self.room(np.linspace(a, b, n)) > spare).all())

    def path(self, a, b) -> np.ndarray | None:
        """The way from a to b as points a few centimetres apart; None if there is none."""
        from scipy.sparse.csgraph import dijkstra

        a, b = np.asarray(a, dtype=float)[:2], np.asarray(b, dtype=float)[:2]
        if self.clear_line(a, b, 0.02) and self.surely(a, b, 0.0):
            return _dense(np.array([a, b]))
        if self._graph is None:
            self._graph = self.graph()
        s, g = (self.nearest_free(a), self.nearest_free(b)) if self.doubt is None else (self.way_in(a), self.way_in(b, 0.15))
        d, before = dijkstra(self._graph, indices=s, return_predecessors=True)
        if not np.isfinite(d[g]):
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(int(before[cells[-1]]))
        pts = [a, *self.at[cells[::-1]], b]
        u = np.zeros(len(pts)) if self.doubt is None else self.doubt(np.array(pts))
        out = [pts[0]]  # pulled straight wherever there is room
        k = 0
        while k < len(pts) - 1:
            m = len(pts) - 1
            while m > k + 1 and not (self.clear_line(pts[k], pts[m], 0.03) and self.surely(pts[k], pts[m], float(u[k : m + 1].max()))):
                m -= 1
            out.append(pts[m])
            k = m
        return _dense(np.array(out))

    def way(self, a, b) -> np.ndarray | None:
        """As ``path``, for a robot in a house that does not give way (generation 22): it may stand against something, or be sent to where something stands. From the nearest floor that is more than a gap
        between two things, to the nearest place there with some room about it. And pulled straight only as far as that keeps AIR from things, where there is that much: a line that just clears the
        corner on its map does not clear the corner."""
        from scipy.sparse.csgraph import connected_components, dijkstra

        a, b = np.asarray(a, dtype=float)[:2], np.asarray(b, dtype=float)[:2]
        if self._graph is None:
            self._graph = self.graph(tight=12.0)
        _, part = connected_components(self._graph, directed=False)
        free = self.spare > 0
        large = free & (np.bincount(part, weights=free)[part] > 150)  # (squares of 5 cm: 0.4 m2)
        from_a, from_b = np.hypot(*(self.at - a).T), np.hypot(*(self.at - b).T)
        off = 0.7 if self.walked is None else 1.5  # (a robot that knows its floor by having walked on it is sent beside that more often, and may be set down there)
        if not large.any() or from_a[large].min() > off:
            return None
        s = int(np.argmin(np.where(large, from_a, np.inf)))
        for t in np.unique(part[large & (from_a < 0.35)]):  # (it stands between two floors: on the one where it wants to go)
            on = large & (part == t)
            if t == part[self.index(b)]:
                s = int(np.argmin(np.where(on, from_a, np.inf)))
        on = part == part[s]
        u = np.zeros(len(self.at)) if self.doubt is None else np.minimum(self.doubt(self.at), 99.0)
        if float(self.room(b)[0]) < AIR / 2 or not on[self.index(b)] or u[self.index(b)] > FAIR:
            k = int(np.argmin(np.where(on & free, from_b + 2.0 * np.maximum(AIR / 2 - self.spare, 0.0) + 0.15 * u, np.inf)))
            if from_b[k] > off + 0.1:
                return None
            b = self.at[k]
        if self.clear_line(a, b, AIR) and self.surely(a, b, 0.0):
            return _dense(np.array([a, b]))
        g = int(np.argmin(np.where(on & free, np.hypot(*(self.at - b).T), np.inf)))
        d, before = dijkstra(self._graph, indices=s, return_predecessors=True)
        if not np.isfinite(d[g]):
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(int(before[cells[-1]]))
        pts = [a, *self.at[cells[::-1]], b]
        air = np.array([AIR, *np.minimum(self.spare[cells[::-1]] - 0.01, AIR), AIR])
        u = np.zeros(len(pts)) if self.doubt is None else self.doubt(np.array(pts))
        out, k = [pts[0]], 0
        while k < len(pts) - 1:
            m = len(pts) - 1
            while m > k + 1 and not (self.clear_line(pts[k], pts[m], float(air[k + 1 : m].min())) and self.surely(pts[k], pts[m], float(u[k : m + 1].max()))):
                m -= 1
            out.append(pts[m])
            k = m
        return _dense(np.array(out))

    def loop(self, middle) -> np.ndarray | None:
        """The shortest closed way round a point, anticlockwise; None if there is none. Found by cutting the map from the point
        to its edge: a loop is a way from one side of the cut to the other that does not cross it."""
        from scipy.sparse.csgraph import dijkstra

        best = None
        for way in ("+x", "-x", "+y", "-y"):  # the direction in which there is least to search
            k, s = 0 if way[1] == "x" else 1, 1.0 if way[0] == "+" else -1.0
            on = (np.abs(self.at[:, 1 - k] - middle[1 - k]) <= 0.5 * CELL + 1e-9) & (s * (self.at[:, k] - middle[k]) > 0) & (self.spare > 0)
            near = on & (np.abs(self.at[:, k] - middle[k]) < 2.4)
            n = int(near.sum())
            if n == 0:
                return None  # nothing free on this side at all: it stands against something
            if best is None or n < best[0]:
                best = (n, way, k, s)
        _, way, k, s = best
        g = self.graph(cut=(middle[0], middle[1], way))
        side = self.at[:, 1 - k] - middle[1 - k]
        along = s * (self.at[:, k] - middle[k])
        up = np.flatnonzero((side >= 0) & (side < CELL) & (along > 0) & (along < 2.4) & (self.spare > 0))
        down = {int(round(along[c] / CELL)): int(c) for c in np.flatnonzero((side < 0) & (side >= -CELL) & (along > 0) & (self.spare > 0))}
        if not len(up) or not down:
            return None
        d, before = dijkstra(g, indices=up, return_predecessors=True)
        pick = (np.inf, 0, 0)
        for r, u in enumerate(up):
            for o in (-1, 0, 1):
                v = down.get(int(round(along[u] / CELL)) + o)
                if v is not None and d[r, v] < pick[0]:
                    pick = (d[r, v], r, v)
        if not np.isfinite(pick[0]):
            return None
        cells = [pick[2]]
        while cells[-1] != up[pick[1]]:
            cells.append(int(before[pick[1], cells[-1]]))
        ring = self.at[cells]
        for w in (4, 3, 2, 1):  # corners rounded off as far as there is room
            soft = sum(np.roll(ring, o, axis=0) for o in range(-w, w + 1)) / (2 * w + 1)
            if self.room(soft).min() > min(0.04, self.room(ring).min() - 0.005):
                ring = soft
                break
        x, y = (ring - ring.mean(axis=0)).T
        if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() < 0:
            ring = ring[::-1]
        return ring


TURN = (1.8, 1.5)  # gentler than its legs could: a body that swings steps wide


def turn_for(err: float, top: float) -> float:
    """How fast to turn when this far off: no faster than it can stop again from in time (its legs answer a quarter of a second late).
    With the decider's ``steer`` on, quark/steer.py does this better."""
    return math.copysign(min(TURN[0] * abs(err), TURN[1] * math.sqrt(abs(err)), top), err)


def careful(d, to) -> float:
    """Its pace on the way to there: slower over ground of which it is not sure (trodden.py)."""
    from .trodden import CAREFUL

    sure = getattr(getattr(d, "walked", None), "sure", None)
    return CAREFUL if sure is not None and not sure(to)[0] else 1.0


def _dense(p: np.ndarray, step: float = 0.04) -> np.ndarray:
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(math.ceil(float(np.hypot(*(b - a))) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


def near_name(skills, d, p) -> str:
    """What is nearest to a point, in words."""
    best = (9.0, "something")
    for k in d.tracks.values():
        if (k.kind == "obstacle" and k.solid) or k.kind in ("toy", "person", "thing", "ball"):
            best = min(best, (float(np.hypot(*(skills.nearest(k, p) - np.asarray(p)[:2]))), {"wall": "the wall", "chair": "a chair", "table_leg": "the dining table"}.get(k.size, skills.name(d, k)
                              if k.kind != "person" else "somebody")))
    return best[1]


class Skills:
    what, result = "", None  # nothing begun yet
    r = 0.0

    # ------------------------------------------------------------------ what it knows of the floor

    def ground(self, d, t: float, around=None, ball: bool = False, people: bool = True, kids: float = 0.60) -> Ground:
        """What is in the way. ``around``: the track to walk round (it is in the way, whole, whatever it is). ``ball``: do not touch the ball on the way. ``kids``: how far
        it goes round a small child, m (generation 20): within 55 cm of one it stops (decider.py, child_stop), and a way that led past at 50 it never got to the end of."""
        boxes, discs, x, y = [], [], [d.pos[0]], [d.pos[1]]
        BODY = globals()["BODY"] + (0.0 if d.where is None else 0.035)  # (its own map is a few centimetres out)
        for k in d.tracks.values():
            if k.kind == "obstacle" and (k.radius > 0 or k.box):
                b = self.shape(k)
                if k.solid:
                    x += [k.pos[0] - b[0], k.pos[0] + b[0]]
                    y += [k.pos[1] - b[1], k.pos[1] + b[1]]
                if around is not None and k.id == around.id:
                    continue
                if k.size == "stairs_down":
                    boxes.append((*k.pos, *k.box, EDGE))
                elif not k.solid:
                    continue
                elif k.size == "goal" and getattr(k, "way_in", 0.0):  # (the real one stands as somebody has put it)
                    discs += [(*self.faced(k, (x_, y_), True), 0.03, 0.12) for a, b_, c, e in self.net(k) for x_ in np.linspace(a, b_, 7 if b_ - a > e - c else 1) for y_ in np.linspace(c, e, 11 if e - c >= b_ - a else 1)]
                elif k.size == "goal":  # three nets, and the way in is open
                    boxes += [((a + b_) / 2, (c + e) / 2, (b_ - a) / 2, (e - c) / 2, 0.12) for a, b_, c, e in self.net(k)]
                elif k.box:
                    boxes.append((*k.pos, *k.box, BODY))
                else:
                    discs.append((*k.pos, k.radius, BODY))
            elif around is not None and k.id == around.id:
                continue
            elif k.kind == "toy":
                discs.append((*k.pos, k.width, FEET))
            elif k.kind == "person" and people and t - k.seen_t < (3.0 if d.where is None or k.moving else 8.0):  # (whoever stood still a moment ago stands there yet)
                discs.append((*k.pos, 0.2, max(BODY + 0.10, kids - 0.2) if d.where is not None and k.size == "small" else BODY + 0.10))
            elif k.kind == "obstacle" and k.solid and t - k.seen_t < 20.0:
                discs.append((*k.pos, max(k.width, 0.05), BODY))
            elif k.kind == "ball" and ball:
                discs.append((*self.ball, 0.045, FEET + 0.02))
        if d.against is not None:  # (what it has walked into)
            discs += [(x_, y_, 0.05, BODY) for x_, y_ in d.against.felt]
        if around is not None:
            m, (hx, hy) = self.middle(around), self.shape(around)
            if around.kind == "person":
                discs.append((*m, 0.2, max(self.r, 0.42)))
            elif around.kind == "spot":
                discs.append((*m, 0.0, self.r or 0.45))
            elif around.kind == "obstacle" and (around.box or around.size in ("rug", "dining_table")):
                boxes.append((*m, hx, hy, self.r or (-0.12 if around.size == "rug" else BODY + 0.05)))  # (a foot on the rug's edge is still round it)
            else:
                discs.append((*m, max(hx, 0.03), self.r or BODY + 0.05))
        pad = 0.1 if any(k.size == "wall" for k in d.tracks.values()) else 1.5  # (out of doors there is always more ground)
        walked = getattr(d, "walked", None)
        if walked is not None:
            (a, b), (c, e) = walked.mins, walked.maxes
            x, y, pad = [*x, a, c], [*y, b, e], 0.3
        # on its own reckoning it keeps further off what it only thinks is there, wherever there is room for that; the less sure of its place, the further
        return Ground(boxes, discs, (min(x) - pad, max(x) + pad, min(y) - pad, max(y) + pad), easy=EASY if d.where is None else EASY + min(max(2.0 * d.where.out[0], 0.08), 0.20), walked=walked)

    def beside(self, d, t, k, at=None) -> np.ndarray | None:
        """The nearest place, for it to walk to, from which it can look at a thing (near ``at``, if that is given); None if there is no way there."""
        g, m, (hx, hy) = self.ground(d, t), self.middle(k), self.shape(k)
        gap = BODY + 0.10 if k.size == "front_door" else min(max(k.stop if k.stop is not None else 0.35, BODY + 0.10), 0.6)
        q = np.maximum(np.abs(g.at - m) - [hx, hy], 0.0)
        near = np.abs(np.hypot(q[:, 0], q[:, 1]) - gap) < 0.05
        if at is not None:
            near &= np.hypot(*(g.at - self.nearest(k, at)).T) < gap + 0.35
        far = np.where(near & (g.spare > 0.02), g.far(d.pos), np.inf)
        if g.walked is not None and not np.isfinite(far).any():  # (it was never led quite so near: then as near as it was)
            off = np.hypot(q[:, 0], q[:, 1])
            far = np.where((off > gap - 0.05) & (off < max(gap, 0.75)) & (g.spare > 0.02) & np.isfinite(g.far(d.pos)), off, np.inf)
        if g.doubt is not None:  # (rather a hand's breadth further off, on floor that it knows)
            off = np.hypot(q[:, 0], q[:, 1])
            at_ = (off > gap - 0.05) & (off < gap + 0.35) & (g.spare > 0.02) & (True if at is None else np.hypot(*(g.at - self.nearest(k, at)).T) < gap + 0.45)
            far = np.where(at_, g.far(d.pos) + 2.0 * np.maximum(off - gap, 0.0), np.inf)
        if d.against is not None:  # (and not into a corner, if a step or two further there is room about it)
            far = far + 5.0 * np.maximum(AIR - g.spare, 0.0)
        i = int(np.argmin(far))
        return g.at[i] if np.isfinite(far[i]) else None

    def by_them(self, d, t: float, k, stand: float, to) -> np.ndarray:
        """Where to stand with somebody, ``stand`` from them: straight before them (``to``), or if that is no floor that it knows (it sees them over the counter), where it gets to best. (Found once in
        two seconds, or when they have moved.)"""
        g, was = getattr(d, "walked", None), getattr(self, "with_", None)
        if getattr(g, "doubt", None) is None or bool(g.sure(np.linspace(d.pos, to, 12)).all()):
            return to
        if was is None or was[0] != k.id or abs(was[1] - stand) > 0.05 or t - was[2] > 2.0 or float(np.hypot(*(was[3] - k.pos[:2]))) > 0.3:
            g = self.ground(d, t)
            r = np.hypot(*(g.at - k.pos[:2]).T)
            far = np.where((np.abs(r - stand) < 0.12) & (g.spare > 0.05), g.far(d.pos), np.inf)
            i = int(np.argmin(far))
            self.with_ = was = (k.id, stand, t, k.pos[:2].copy(), g.at[i].copy() if np.isfinite(far[i]) else np.array(to))
        return was[4]

    def way_out(self, d, to, t: float) -> float | None:
        """The direction to set off in, on a way planned over the whole map; None if there is none. (Planned at most twice a second.)"""
        was = getattr(self, "out", None)
        if was is None or t - was[0] > (0.5 if getattr(getattr(d, "walked", None), "doubt", None) is None else 1.5) or float(np.hypot(*(was[1] - to))) > 0.2:
            self.out = was = (t, to.copy(), self.ground(d, t).path(d.pos, to))
        if was[2] is None:
            return None
        k = int(np.argmin(np.hypot(*(was[2] - d.pos).T)))
        v = was[2][min(k + 6, len(was[2]) - 1)] - d.pos
        return math.atan2(v[1], v[0])

    def loop_for_ball(self, d, t, k) -> np.ndarray | None:
        """A way round a thing wide enough to walk behind a ball on it."""
        for r in (0.45, 0.36, 0.28):
            self.r = r
            ring = self.ground(d, t, around=k).loop(self.middle(k))
            if ring is not None:
                return ring
        return None

    def nearest(self, k, p) -> np.ndarray:
        """The point of a thing nearest to p."""
        m, h = self.middle(k), np.asarray(self.shape(k))
        return m + np.clip(np.asarray(p)[:2] - m, -h, h)

    @staticmethod
    def shape(k) -> tuple:
        """Half its size along x and y (a rug and a table are places in the house's list, not things in the way: here they have edges)."""
        from ..house import RUG

        if k.size == "rug" and not k.box:  # (with a box: as the duck has learnt it itself, from generation 20 on)
            return (RUG[1] - RUG[0]) / 2, (RUG[3] - RUG[2]) / 2
        if k.size == "dining_table" and not k.box:
            return 0.55, 0.40
        return tuple(k.box) if k.box else (max(k.radius, k.width), max(k.radius, k.width))

    @staticmethod
    def middle(k) -> np.ndarray:
        from ..house import RUG

        return np.array([(RUG[0] + RUG[1]) / 2, (RUG[2] + RUG[3]) / 2]) if k.size == "rug" and not k.box else np.asarray(k.pos[:2], dtype=float)

    @staticmethod
    def net(k):
        from ..house import goal_net

        return goal_net(tuple(k.pos))

    # ------------------------------------------------------------------ one step

    def start(self, what: str, t: float, d, to: Aim, laps: float = 1.0, way: str = "", r: float = 0.0, once: bool = False, hard: bool = False, soft: bool = False, back: bool = False) -> None:
        """Begin: "ring" (round ``to``) or "push" (the ball there; ``once``: one touch, a kick)."""
        self.turning, self.narrow = True, False
        self.what, self.to, self.laps, self.want_way, self.r, self.once, self.hard, self.soft, self.back = what, to, laps, way, r, once, hard, soft, back
        self.result = None  # when it is over: (why it failed or "", in words, further facts)
        self.t0, self.route, self.k, self.stuck = t, None, 0, 0.0
        self.missing, self.at, self.line, self.meant = 0, None, 0.0, None
        self.looking, self.sure = None, 0.0  # looking for the goal since; seconds of having ball and goal in sight together
        self.turned, self.last, self.ring, self.phase, self.touches, self.ball, self.ball_n = 0.0, None, None, "around", 0, None, 0.0
        self.since, self.plan_t, self.lost, self.rested, self.rolling, self.plan, self.also, self.fresh, self.aim = t, -9.0, t, 0, False, None, "", -1, d.pos.copy()

    def wait(self, dt: float) -> None:
        """It was held up (somebody spoke to it): that time does not count."""
        for k in ("t0", "since", "plan_t", "lost"):
            if hasattr(self, k):
                setattr(self, k, getattr(self, k) + dt)

    def run(self, d, p, c):
        """One step of it: fills in where the eyes go and how the legs move. ``result`` is set when it is over."""
        (self.circle if self.what == "ring" else self.kick)(d, p, c)
        return c

    def over(self, d, t: float, why: str, words: str, **more) -> None:
        self.result = (why, words, more)


    def target(self, d):
        """What it is about, as the decider knows it now (people move; a thing may have been lost)."""
        if self.to.track is None:
            return Spot(self.to.at, self.to.name)
        return d.tracks.get(self.to.track.id)

    @staticmethod
    def name(d, k) -> str:
        return k.name if k.kind == "spot" else "the ball" if k.kind == "ball" else f"the {k.size.replace('_', ' ')}" if k.kind == "obstacle" else "a toy" if k.kind == "toy" else "them"

    def follow(self, d, points, closed: bool, speed: float = 1.0, face: float | None = None) -> tuple[float, float, float]:
        """Along a row of points from where it is: the speed ahead, the turning rate, the speed to the left. The point it steers for
        is a little ahead. It faces the way it is going, or ``face``."""
        me, n = d.pos, len(points)
        ahead = np.arange(self.k, self.k + 18) % n if closed else np.arange(self.k, min(self.k + 18, n))
        near = int(np.argmin(np.hypot(*(points[ahead] - me).T)))
        self.k = int(ahead[near]) if closed else min(self.k + near, n - 1)
        self.aim = points[(self.k + 5) % n if closed else min(self.k + 5, n - 1)]
        v = self.aim - me
        speed *= careful(d, self.aim)
        return self.step_to(d, v, 9.0 if closed else float(np.hypot(*(points[-1] - me))), face, speed)

    def turn_for(self, d, err: float, top: float | None = None, walking: bool = True) -> float:
        top = d.cfg["turn_max"] if top is None else top
        if d.steer is None:
            return turn_for(err, top)
        return d.steer.ask(d.yaw + max(-2.6, min(2.6, err)), top, walking)  # (as a heading, half a turn left and half a turn right are the same: it keeps to the side it was told)

    def spin(self, d, err: float) -> float:
        """How fast to turn on the spot."""
        return self.turn_for(d, err, walking=False)

    def follow_back(self, d, points) -> tuple[float, float, float]:
        """Along a closed row of points with its back in front: a turn on the spot, then a stretch straight back, and so on, taking aim afresh
        each time. Steering while it backs is what makes these legs fall (34 times in 48 rounds); by turns, hardly ever."""
        n = len(points)
        ahead = np.arange(self.k, self.k + 18) % n
        self.k = int(ahead[np.argmin(np.hypot(*(points[ahead] - d.pos).T))])
        self.aim = points[(self.k + 8) % n]
        err = wrap(math.atan2(*(self.aim - d.pos)[::-1]) + math.pi - d.yaw)
        if self.turning and abs(err) < 0.10:
            self.turning = False
        elif not self.turning and abs(err) > 0.38:
            self.turning = True
        if self.turning:
            return 0.0, self.spin(d, err), 0.0
        return -BACKWARDS, 0.0, 0.0

    def step_to(self, d, v, left: float, face: float | None = None, speed: float = 1.0) -> tuple[float, float, float]:
        """Towards v (from where it stands, over the floor), ``left`` metres to go: it can step sideways and backwards (at half its
        pace), so it need not stop to turn first."""
        way = math.atan2(v[1], v[0])
        x, y = math.cos(way - d.yaw), math.sin(way - d.yaw)
        pace = speed * min(d.cfg["vmax"] / x if x > 1e-3 else 9.0, BACK / -x if x < -1e-3 else 9.0, SIDE / abs(y) if abs(y) > 1e-3 else 9.0)
        pace = min(pace, 1.6 * left)
        turn = self.turn_for(d, wrap((way if face is None else face) - d.yaw), walking=pace > 0.03)
        calm = d.cfg["calm"] > 0.5 and face is None and (self.what != "push" or self.result is not None)  # (after the ball it has to, and gains nothing by not)
        k = max(0.0, min(1.0, (1.3 - abs(turn)) / 0.6)) if calm else 1.0
        return pace * x * (k if x < 0 else 1.0), turn, pace * y * k

    # ------------------------------------------------------------------ round a thing

    def circle(self, d, p, c) -> None:
        t, me, laps = p.t, d.pos, self.laps
        k = self.target(d)
        if k is None:
            return self.over(d, t, "lost", "you have lost sight of what you were to walk round.")
        m = self.middle(k)
        if d.where is not None and d.where.moved_t > max(self.t0, getattr(self, "again_t", -1e9)):  # it was somewhere else than it thought: what it has walked so far was round something else
            self.again_t = d.where.moved_t
            self.turned, self.last, self.ring, self.route = 0.0, None, None, None
        a = math.atan2(me[1] - m[1], me[0] - m[0])
        self.turned += wrap(a - self.last) if self.last is not None else 0.0
        self.last = a
        done = abs(self.turned) / (2 * math.pi)
        name = self.name(d, k)
        if done >= laps * (345 if d.cfg["where"] < 0.5 else 368) / 360:  # (on its own reckoning it goes a little further, to be sure that it is all the way round)
            times = {1.0: "once", 2.0: "twice", 3.0: "three times"}.get(laps, f"{laps:g} times")
            return self.over(d, t, "", f"You have walked {times if laps >= 1 else 'half way' if laps == 0.5 else 'part of the way'} round {name}"
                                       + (f", and round the {self.also} with it, because there is no way between them" if self.also else "") + ".",
                             n=laps, way="left" if self.turned > 0 else "right", also=self.also)
        if t - self.t0 > LAP_S * (1.8 if self.back else 1.0) * max(laps, 1.0) + 20.0:
            return self.over(d, t, "time", f"you gave up after {t - self.t0:.0f} seconds, having got {done:.1f} times round {name}.")
        moved = self.ring is not None and float(np.hypot(*(m - self.ring_m))) > 0.2
        if self.ring is None or moved or t - self.plan_t > 1.5:
            self.plan_t = t
            fresh = sum(1 for q in d.tracks.values() if q.kind in ("toy", "person"))
            if self.ring is None or moved or fresh != self.fresh or (k.kind != "person" and not self._still_clear(d, t, k)):
                self.fresh = fresh
                if self.back and not self.r and self.ring is None and not self.narrow:
                    self.r, self.narrow = 0.30, True  # (straight stretches cut the corners: a little further out)
                ground = self.ground(d, t, around=k)
                ring = ground.loop(m)
                if ring is None:
                    if self.ring is None and self.r > 0.0:  # (not as wide as was asked, then: as close as it fits, from the next step on)
                        self.r, self.plan_t = 0.0, -9.0
                        return
                    elif self.ring is None:
                        someone = any(q.kind == "person" for q in d.tracks.values()) and self.ground(d, t, around=k, people=False).loop(m) is not None
                        return self.over(d, t, "cannot", f"there is no way round {name} just now: somebody is standing in it." if someone
                                         else f"there is no way round {name}: it stands against something and you do not fit behind it.")
                else:
                    self.ground_, self.ring_m, self.also = ground, m, self._inside(d, ring, k)
                    way = {"left": 1, "right": -1}.get(self.want_way, self.way if self.ring is not None else 0)
                    i = int(np.argmin(np.hypot(*(ring - me).T)))
                    if not way:  # whichever way it is facing already
                        v = ring[(i + 4) % len(ring)] - ring[i]
                        way = 1 if math.cos(math.atan2(v[1], v[0]) - d.yaw) >= 0 else -1
                    self.way = way
                    self.ring = ring if way > 0 else ring[::-1]
                    self.k = int(np.argmin(np.hypot(*(self.ring - me).T)))
                    self.route = None
                    if float(np.hypot(*(self.ring[self.k] - me))) > 0.25:
                        self.route, self.k = ground.path(me, self.ring[self.k]), 0
        if self.route is not None:
            c.drive = self.follow(d, self.route, False)
            if float(np.hypot(*(self.route[-1] - me))) < 0.22:
                self.route = None
                self.k = int(np.argmin(np.hypot(*(self.ring - me).T)))
        else:
            c.drive = self.follow_back(d, self.ring) if self.back else self.follow(d, self.ring, True, speed=0.7 if float(self.ground_.room(me)[0]) < 0.05 else 1.0)  # (a tight spot: gently)
        # eyes ahead on the way it is going, and now and then on the thing itself
        c.gaze_point = np.array([*self.aim, 0.15]) if (t - self.t0) % 7.0 > 1.2 else np.array([*m, 0.3])
        d.activity = f"walking round {name}"

    def _still_clear(self, d, t, k) -> bool:
        return bool((self.ground(d, t, around=k).room(self.ring) > -0.02).all())

    def _inside(self, d, ring, k) -> str:
        """Another piece of furniture that the loop takes in, if there is one."""
        for o in d.tracks.values():
            if o.kind == "obstacle" and o.solid and o.id != k.id and o.size not in ("wall", "banister", "table_leg", "chair") and _winds(ring, o.pos):
                return o.size.replace("_", " ")
        return ""

    # ------------------------------------------------------------------ the ball

    def watch(self, d, p) -> None:
        """Where the ball is: every look at it since it last came to rest, the near ones counting for more (its eyes are out by an
        eighth of the distance at a glance, and there are fifty glances a second). If it looks where the ball should be and it is
        not there, it has gone: ``ball`` is None until it is seen again."""
        s = next((q for q in p.seen if q.id == "ball"), None)
        if s is None:
            self.rolling = False
            if self.ball is not None:
                v = np.array([*(self.ball - d.eyes), -0.34])
                in_view = float(np.dot(v, d.face)) > 0.93 * float(np.linalg.norm(v))  # within 21 degrees of where its face points
                self.missing = self.missing + 1 if in_view else self.missing
                if self.missing > 25:
                    self.ball, self.missing = None, 0
            return
        self.missing = 0
        ang = d.yaw + s.bearing
        at = d.eyes + s.distance * np.array([math.cos(ang), math.sin(ang)])  # (measured from its eyes: reckoned from its middle everything is 8 cm nearer)
        self.lost, self.rolling = p.t, bool(s.moving)
        if self.rolling:
            self.ball, self.ball_n, self.rested = (at if self.ball is None else self.ball + 0.35 * (at - self.ball)), 0.0, 0
            return
        if self.ball is None or float(np.hypot(*(at - self.ball))) > 0.12 + 0.45 * s.distance:
            self.ball, self.ball_n, self.rested = at, 0.0, 0
        self.rested += 1
        w = 1.0 / max(s.distance, 0.25) ** 2
        self.ball_n = min(self.ball_n + w, 60.0 / 0.25)  # (about the last second's worth, near by)
        self.ball = self.ball + (w / self.ball_n) * (at - self.ball)

    @staticmethod
    def faced(g, p, back: bool = False):
        """A place as the goal has it: turned about its middle so that it opens to the west, as the simulator's always does (``way_in``: which way the ball rolls into it, rad; the real duck reads that off
        its sheet). ``back``: from there into the room again."""
        w = getattr(g, "way_in", 0.0)
        if not w:
            return p
        c, s, v = math.cos(w), math.sin(w) * (-1.0 if back else 1.0), np.asarray(p, dtype=float) - g.pos[:2]
        return g.pos[:2] + np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])

    @classmethod
    def inside_goal(cls, g, ball, slack: float = 0.0) -> bool:
        from ..house import in_goal

        return in_goal((g.pos[0] + slack, g.pos[1]), cls.faced(g, ball))

    @staticmethod
    def margin(d) -> float:
        """How far over the goal line the ball has to be before it says so, m. Finding its own way it sees the goal and the ball to a few centimetres only: three times in 96 it said "in" of a ball that
        lay 1 to 12 cm before the line. A ball on the line gets one more push instead."""
        return 0.06 if d.where is not None else 0.01

    def there(self, d, g, slack: float = 0.0) -> bool:
        """Is the ball where it was wanted?"""
        if g.size == "goal":
            return self.inside_goal(g, self.ball, slack)
        q = np.maximum(np.abs(self.ball - g.pos[:2]) - np.asarray(self.shape(g)), 0.0)
        return float(np.hypot(*q)) < (0.55 if g.kind == "person" else 0.25 if g.kind == "spot" else 0.30)

    def line_up(self, d, t, g, ground) -> dict | None:
        """Which way to send the ball now, how hard, with which foot, and where to stand for it."""
        ball, me = self.ball, d.pos
        if d.cfg["swing"] > 2.5 and not self.once and self.swinger(d, g, ball, 0.0, ground) is not None:
            b = self.line_up_kick(d, g, ground)
            if b is not None:
                return b
        if g.size == "goal":
            b_ = self.faced(g, ball)
            line, off = float(g.pos[0] - g.box[0]), float(b_[1] - g.pos[1])
            near = float(np.clip((0.9 - (line - b_[0])) / 0.5, 0.0, 1.0))  # close in, anywhere between the posts will do
            want = np.array([g.pos[0], g.pos[1] + near * float(np.clip(off, -0.14, 0.14))])
            if abs(math.atan2(want[1] - b_[1], want[0] - b_[0])) > 0.8:  # from too far round the side: out in front of it first
                want = np.array([line - 0.45, g.pos[1]])
            want = self.faced(g, want, True)
        else:
            want = np.asarray(g.pos[:2], dtype=float)
        far = float(np.hypot(*(want - ball)))
        how = "kick" if (far > 1.5 or self.hard) and not self.soft else "tap"
        speed, foot, inward, roll = STRIKE[how]
        straight = math.atan2(want[1] - ball[1], want[0] - ball[0])
        feet = (1, -1)
        K = self.swinger(d, g, ball, straight, ground)
        if K is not None:
            low, top = K.swings[0]["speed"], K.swings[-1]["speed"]
            how, speed = "swing", low if self.soft else top if self.hard else min(max(K.speed_for(1.3 * far + 0.2 if g.size == "goal" else far), low), top)  # (into a net with some to spare; to somebody so that it stops at their feet)
            foot, inward, roll = K.swings[0]["place"][1] - K.cfg["inside"], 0.0, speed**2 / (2 * SLOWS)
            far = max(far - (0.45 if g.kind == "person" else 0.0), 0.1)  # (whoever it is for is not in the way; the speed is worked out already)
            feet = (1, -1) if speed <= K.left_top or d.cfg["near_foot"] > 0.5 else (-1,)
        best = None
        for off in np.radians(np.arange(-180, 180, 12)):
            line = straight + off
            for s in feet:
                a = line - s * inward
                u, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
                by = ball + s * foot * n
                spare = ground.room([by - 0.24 * u, by - 0.12 * u, by])
                if spare.min() < -0.03:  # (a moment closer to the furniture than it would walk past it)
                    continue
                run = next((r for r in RUNS if float(ground.room([by - r * u])[0]) > 0.0), None)
                if run is None:
                    continue
                back = by - run * u
                lane = ground.room(ball + np.outer(np.linspace(0.08, min(roll, max(far, 0.1)), 5), [math.cos(line), math.sin(line)])) + BODY - 0.08
                walk = float(np.hypot(*(back - me))) if (ball - me) @ u > 0.0 else 0.25 + float(np.hypot(*(back - me)))  # (it has to go round the ball)
                cost = (6.0 if self.once else 1.7) * abs(off) + 0.45 * walk + 0.12 * abs(wrap(a - d.yaw)) + (3.0 if lane.min() < 0 else 0.0) + 2.0 * max(0.0, 0.06 - float(spare.min())) + 0.6 * (RUNS[0] - run)
                if best is None or cost < best["cost"]:
                    best = dict(cost=cost, a=a, s=s, foot=foot, inward=inward, speed=speed, run=run, back=back, by=by, ball=ball.copy(), how=how)
        return best

    def line_up_kick(self, d, g, ground) -> dict | None:
        """The same for a duck that kicks every time (decider ``swing`` 3), reckoned in seconds until the ball is where it is wanted: straight there if the way
        is clear, or first to a place from which the next kick has a better chance. It knows about where the ball will come to rest, and never sends it where that is
        under or against something. None: no kick will do (it taps)."""
        K, ball, me, goal = d.body.kick, self.ball, d.pos, g.size == "goal"
        mark = self.faced(g, np.array([g.pos[0] - g.box[0], g.pos[1]]), True) if goal else np.asarray(g.pos[:2], dtype=float)
        wide = float(g.box[1]) - 0.045 if goal else 0.45 if g.kind == "person" else 0.20
        low, top = K.swings[0]["speed"], K.swings[-1]["speed"]
        foot = K.swings[0]["place"][1] - K.cfg["inside"]

        def chance(p) -> np.ndarray:
            """That one kick from each of these places does it."""
            v = mark - p
            far = np.hypot(*v.T)
            w = wide * np.maximum(np.cos(np.arctan2(v[:, 1], v[:, 0]) - getattr(g, "way_in", 0.0)), 0.0) if goal else np.full(len(p), wide)  # (seen from the side the goal is narrow)
            return np.array([math.erf(q) for q in w / (1.414 * SCATTER * np.maximum(far, 0.15))]) * (far < 3.2)

        clear = lambda p: (ground.room(p.reshape(-1, 2)) + BODY - 0.08).reshape(p.shape[:-1])  # room for the ball, 8 cm from anything
        way = mark - ball
        far, straight = float(np.hypot(*way)), math.atan2(way[1], way[0])
        shots = []  # (which way, how hard, seconds to come after it)
        lane = ball + np.outer(np.linspace(0.1, max(far - (0.2 if goal else 0.0), 0.12), 8), way / max(far, 1e-6))
        if (clear(lane) > 0.0).all():
            v = K.speed_for(1.3 * (far + 0.15) + 0.2 if goal else far)
            shots.append((straight, min(max(v, low), top), MISS_T * (1.0 - float(chance(ball[None])[0]))))
        A, V = np.radians(np.arange(-180, 180, 9)), np.linspace(low, top, 6)
        u = np.stack([np.cos(A), np.sin(A)], axis=1)
        rolls = V**2 / (2 * SLOWS)
        path = ball + u[:, None, None] * (rolls[:, None] * np.linspace(0.15, 1.0 + STRETCH, 8))[None, :, :, None]
        ends = ball + u[:, None] * rolls[None, :, None]
        side = np.stack([-u[:, 1], u[:, 0]], axis=1)[:, None, None] * np.array([-1.0, 1.0])[None, None, :, None] * (1.5 * SCATTER * rolls)[None, :, None, None]
        ok = (clear(path) > 0.0).all(axis=2) & (clear(ends[:, :, None] + side) > 0.0).all(axis=2) & (ground.room(ends.reshape(-1, 2)).reshape(ends.shape[:2]) > 0.05)
        i, j = np.nonzero(ok)
        if len(i):
            after = KICK_T + MISS_T * (1.0 - chance(ends[i, j]))
            shots += [(float(A[p]), float(V[q]), float(x)) for p, q, x in zip(i, j, after)]
        best = None
        for a, v, after in sorted(shots, key=lambda q: q[2]):
            if best is not None and after > best["cost"]:
                break
            u_, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            for s in (1, -1):
                by = ball + s * foot * n
                spare = ground.room([by - 0.32 * u_, by - 0.12 * u_, by])
                run = next((r for r in RUNS if float(ground.room([by - r * u_])[0]) > 0.0), None)
                if spare.min() < -0.03 or run is None:
                    continue
                back = by - run * u_
                walk = float(np.hypot(*(back - me))) + (0.0 if (ball - me) @ u_ > 0.0 else 0.4)  # (it has to go round the ball)
                cost = after + walk / 0.2 + abs(wrap(a - d.yaw)) / 1.2 + 10.0 * max(0.0, 0.06 - float(spare.min()))
                if best is None or cost < best["cost"]:
                    best = dict(cost=cost, a=a, s=s, foot=foot, inward=0.0, speed=v, run=run, back=back, by=by, ball=ball.copy(), how="swing")
        return best

    def look_at(self, d, t: float, g, c) -> bool:
        """Has it just seen where the ball is to go? If not, it stands and looks (False), turning if its neck does not reach. Its own idea of where it is in the room
        drifts, so that a place it saw a while ago is not where it remembers it; ball and goal seen in one look are right to each other. What it cannot find in
        some seconds it takes from memory after all."""
        if d.cfg["by_sight"] < 0.5 or g.kind == "spot" or t - g.seen_t < OLD:
            self.looking = None
            return True
        if self.looking is None:
            self.looking = t
        if t - self.looking > 6.0:
            return True
        v = g.pos[:2] - d.pos
        err = wrap(math.atan2(v[1], v[0]) - d.yaw)
        if t - self.looking > 2.5:  # it is not where it was thought to be: look to both sides of that
            err = wrap(err + 0.7 * math.sin(2.2 * (t - self.looking - 2.5)))
        c.gaze_point = np.array([*(d.pos + max(float(np.hypot(*v)), 0.3) * np.array([math.cos(d.yaw + err), math.sin(d.yaw + err)])), 0.15])
        c.drive = (0.0, self.turn_for(d, err, 1.2, walking=False) if abs(err) > 0.9 else 0.0)
        return False

    def swinger(self, d, g, ball, straight: float, ground):
        """The body's own kick, if it has one and this is a moment for it (None: many small touches, or one, by walking into the ball)."""
        K = getattr(d.body, "kick", None)
        if K is None or d.cfg["swing"] < 0.5 or not d.body.has_ball:
            return None
        if self.once:
            return K
        if d.cfg["swing"] > 2.5:
            return K
        if d.cfg["swing"] < 1.5 or g.size != "goal":
            return None
        line = float(g.pos[0] - g.box[0])
        way = ground.room(ball + np.outer(np.linspace(0.15, 1.0, 8), np.asarray(g.pos[:2]) - ball)[:-2]) + BODY - 0.08
        return K if SHOT[0] < line - ball[0] < SHOT[1] and abs(straight) < 0.6 and way.min() > 0.0 else None

    def seen_there(self, d, t: float, g, c) -> bool:
        """The ball seems to be where it was wanted. Has it seen that with its own eyes: the ball and the place, both, for a moment, just now?"""
        if d.cfg["by_sight"] < 0.5 or g.kind == "spot":
            return True
        if t - self.lost < 0.3 and t - g.seen_t < 0.3:
            self.sure += d.dt
        elif t - self.lost > 1.0 or t - g.seen_t > 1.0:
            self.sure = 0.0
        if self.sure >= SURE:
            return True
        mid = 0.5 * (self.ball + g.pos[:2])
        v = mid - d.pos
        err, far = wrap(math.atan2(v[1], v[0]) - d.yaw), float(np.hypot(*v))
        c.gaze_point = np.array([*mid, 0.10])
        c.drive = (0.0 if abs(err) > 0.5 or far < 0.7 else 0.12, self.turn_for(d, err, 1.0, walking=abs(err) <= 0.5 and far >= 0.7) if abs(err) > 0.15 else 0.0)
        return False

    def hand_over(self, d, t: float, b: dict, g) -> None:
        """The kick itself, from here to the strike and back on its feet, is the body's (quark/kick.py)."""
        # (standing to the left of the ball, s = 1, it has the ball before its right foot, which Kicker calls -1)
        if d.cfg["near_foot"] > 0.5:  # (told from where it stands and faces, not from where it thinks that is in the room: its idea of that drifts)
            body = d.body
            t_ = body._yaw() - d.yaw
            v = self.ball - d.pos
            c, s_ = math.cos(t_), math.sin(t_)
            at = body.env.qpos[0, :2] + np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]]) if hasattr(body, "env") else self.ball  # (the real one has no truth to set it against: robot/mind/kick.py takes it as the mind has it)
            body.kick.ask(body, b["a"] + t_, b["speed"], ball=at, foot=-b["s"])
        else:
            d.body.kick.ask(d.body, b["a"], b["speed"], ball=self.ball, foot=b["s"])
        self.phase, self.since, self.at, self.line = "swing", t, self.ball.copy(), b["a"]
        self.meant = g if g.kind == "spot" else Spot(g.pos[:2], self.name(d, g)) if g.kind == "person" else None  # (its eyes are on the ball now: they may walk out of its mind)

    def kick(self, d, p, c) -> None:
        t, me = p.t, d.pos
        g = self.target(d) or self.meant
        self.watch(d, p)
        if self.phase == "swing":
            K = d.body.kick
            if K.phase:
                K.wanted = d.body.t
                return
            hit = K.log[-1]["how"] == "kicked"
            self.phase, self.since, self.plan, self.lost, self.rolling = "watch" if hit else "around", t - 0.4, None, t, False
            if hit or K.log[-1]["how"] == "lost it":
                self.ball = None
        if g is None:
            return self.over(d, t, "lost", "you have lost sight of where the ball was to go.")
        name = "the little goal" if g.size == "goal" else self.name(d, g)
        if self.ball is not None:
            c.gaze_point = np.array([*self.ball, 0.05])
            there = self.there(d, g, self.margin(d))
            if there and not self.rolling and self.rested > 25 and not self.seen_there(d, t, g, c):
                return
            if there and not self.rolling and self.rested > 25:
                n = self.touches
                at = "in the little goal" if g.size == "goal" else f"at {name}" if g.kind == "spot" else "with them" if g.kind == "person" else f"by {name}"
                return self.over(d, t, "", f"The ball is {at}, after {n} touch{'es' if n != 1 else ''}." if n else f"The ball is {at} already.", touches=n)
            if self.once and self.touches and not self.rolling and self.rested > 25:
                return self.over(d, t, "", f"You have kicked it, once: it rolled {float(np.hypot(*(self.ball - self.at))):.1f} m and lies {float(np.hypot(*(self.ball - g.pos[:2]))):.1f} m from {name}."
                                 + (" (push goal goes on until it is in.)" if g.size == "goal" else ""), touches=1)
        if t - self.t0 > KICK_S:
            where = f"still {float(np.hypot(*(self.ball - g.pos[:2]))):.1f} m from {name}" if self.ball is not None else "somewhere you cannot see it"
            return self.over(d, t, "time", f"after {KICK_S:.0f} seconds and {self.touches} touch{'es' if self.touches != 1 else ''} you gave up: the ball is {where}.", touches=self.touches)
        if self.phase == "watch":  # it has been struck: eyes down the line, and after it, a little way behind, until it lies still
            u = np.array([math.cos(self.line), math.sin(self.line)])
            if self.ball is not None and self.lost > self.since and not self.rolling and self.rested > 8 and t - self.since > 0.4:
                self.touches += float(np.hypot(*(self.ball - self.at))) > 0.04
                self.phase, self.plan = "around", None
            elif self.ball is None or self.lost <= self.since:
                ahead = 0.30 + 0.35 * min(t - self.since, 2.0)
                c.gaze_point = np.array([*(self.at + ahead * u), 0.05])
                if t - self.since > 2.4:
                    self.phase, self.plan, self.ball = "around", None, None
                return
            elif t - self.lost > 1.2:  # last seen at its own feet, and not since: it has gone from under its beak. Look for it
                self.phase, self.plan, self.ball = "around", None, None
                return
            else:
                v = self.ball - me
                gap, err = float(np.hypot(*v)), wrap(math.atan2(v[1], v[0]) - d.yaw)
                c.drive = (float(np.clip(1.4 * (gap - 0.42), 0.0, d.cfg["vmax"])) * max(math.cos(err), 0.0), self.turn_for(d, err, 1.0, walking=gap > 0.45) if abs(err) > 0.12 else 0.0)
                return
        if self.ball is None:  # not in sight: look round for it, turning, and then from the middle of the floor
            self.plan, self.phase = None, "around"
            if t - self.lost > 25.0:
                return self.over(d, t, "lost", "you looked all round and could not find the ball.", touches=self.touches)
            c.mode = "searching"
            c.drive = (0.0, 0.75 * d.cfg["turn_max"])
            far = 0.45 if (t - self.lost) % 11.0 < 5.5 else 2.5  # head down it sees the floor from its toes to two metres off; once round, then further
            c.gaze_point = np.array([me[0] + far * math.cos(d.yaw + 0.2), me[1] + far * math.sin(d.yaw + 0.2), 0.05])
            return
        if self.phase == "away":
            room = float(self.ground(d, t).room([me - 0.12 * np.array([math.cos(d.yaw), math.sin(d.yaw)])])[0]) > 0.0
            if t - self.since > 1.6 or not room or float(np.hypot(*(self.ball - me))) > 0.42:
                self.phase = "around"
            else:
                c.drive = (-0.15, 0.0)
                return
        if self.phase == "around":
            if self.there(d, g, self.margin(d)):
                return  # it is over the line: let it come to rest
            if (self.plan is None or self.plan["ball"] is None) and not self.look_at(d, t, g, c):
                return
            b = self.plan
            off = float(np.hypot(*(self.ball - me)))
            if b is None or float(np.hypot(*(self.ball - b["ball"]))) > (0.015 if self.rested > 20 else 0.03) + 0.05 * off or t - self.plan_t > 14.0:
                self.plan_t = t
                b = self.plan = self.line_up(d, t, g, self.ground(d, t))
                if b is None:
                    self.stuck += 1
                    if self.stuck > 50:
                        under = next((k.size.replace("_", " ") for k in d.tracks.values() if k.kind == "obstacle" and k.solid and k.id != g.id and (k.box or k.radius)
                                      and bool((np.abs(self.ball - k.pos[:2]) < np.asarray(self.shape(k)) + 0.05).all())), None)
                        return self.over(d, t, "blocked", f"the ball is {'under the ' + under if under else 'in a corner'}, where you cannot get behind it.", touches=self.touches)
                    return
                u = np.array([math.cos(b["a"]), math.sin(b["a"])])
                to = self.ground(d, t, ball=True).path(me, b["back"]) if float((me - b["back"]) @ u) < 0.05 or float(np.hypot(*(me - b["back"]))) > 0.10 else None
                if to is None and float(np.hypot(*(me - b["back"]))) > 0.25:
                    self.stuck += 1
                    if self.stuck > 200:
                        return self.over(d, t, "blocked", "you cannot get to the ball from here.", touches=self.touches)
                    self.plan = None
                    return
                self.stuck = 0
                self.route, self.k = _dense(np.array([me, b["back"]])) if to is None else to, 0
            if b["how"] == "swing" and self.rested > 15 and self.rested % 15 == 1 and float(self.ground(d, t).room(np.array(d.body.kick.route(me, self.ball, b["a"], -b["s"] if d.cfg["near_foot"] > 0.5 else b["s"]))).min()) > 0.0:
                return self.hand_over(d, t, b, g)  # (nothing stands in its way: it finds its own way to the ball)
            u, n = np.array([math.cos(b["a"]), math.sin(b["a"])]), np.array([-math.sin(b["a"]), math.cos(b["a"])])
            turn = wrap(b["a"] - d.yaw)
            behind, aside = float((me - b["ball"]) @ -u), float((me - b["by"]) @ n)
            if 0.18 < behind < b["run"] + 0.10 and abs(aside) < 0.03 + ACROSS * max(behind - 0.2, 0.0) and abs(turn) < TURNED:
                if b["how"] == "swing":
                    return self.hand_over(d, t, b, g)
                self.phase, self.since, self.at, self.line = "through", t, self.ball.copy(), b["a"] + b["s"] * b["inward"]
            else:
                left = float(np.hypot(*(b["back"] - me)))
                if left < 0.10 or self.k >= len(self.route) - 1:
                    c.drive = self.step_to(d, b["back"] - me, left, b["a"])
                else:
                    c.drive = self.follow(d, self.route, False, face=b["a"] if left < 0.35 else None)
                return
        if self.phase == "through":
            b = self.plan
            u, n = np.array([math.cos(b["a"]), math.sin(b["a"])]), np.array([-math.sin(b["a"]), math.cos(b["a"])])
            side, along = float((me - self.at) @ n) - b["s"] * b["foot"], float((me - self.at) @ u)
            gone = float(np.hypot(*(self.ball - self.at)))
            if self.rolling or gone > 0.10 or along > 0.09 or t - self.since > 7.0:
                self.phase, self.since = "watch", t
                return
            ahead = b["speed"] + min(max(-along - NEAR, 0.0), d.cfg["vmax"] - b["speed"])  # quicker while there is still some way to go
            if along < -0.15 and abs(side) > 0.025:
                ahead *= 0.35 if along > -NEAR else 0.7  # not on the line yet: across to it first
            c.drive = (ahead, float(np.clip(1.5 * wrap(b["a"] - d.yaw), -0.8, 0.8)), float(np.clip(-2.5 * side, -SIDE, SIDE)))


def _winds(ring: np.ndarray, p) -> bool:
    """Is the point inside the loop?"""
    v = ring - np.asarray(p)[:2]
    a = np.arctan2(v[:, 1], v[:, 0])
    return abs(((np.roll(a, -1) - a + math.pi) % (2 * math.pi) - math.pi).sum()) > math.pi
