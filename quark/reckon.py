"""What the real duck would have to go by to know where it is, played by the simulator (generation 20: nobody tells it).

``Steps``   its own reckoning: robot/feel.py, the very code of the real one (the standing foot does not move, so the trunk moves the way that foot seems to go backwards; the gyro
            turns it), fed with joint angles, foot switches, gyro and accelerometer as bad as real ones
``Eyes``    printed tags and the edges of the free floor, as the head camera would report them

    uv run python -m quark.reckon [--robots 24]      # how far the reckoning drifts: a metre walked, a turn, an errand

The figures behind the errors are said where they stand. None has been measured on a real duck: nothing is built yet.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from .mind.where import FOCUS, TAG, Sighting, wrap

PER_COUNT = 2 * math.pi / 4096  # rad: the servos' encoders (12 bits a turn)


class Steps:
    """The pose as it adds it up by itself, step after step. ``move`` gives what the last control step added, in the frame of the trunk: ahead, left, turned."""

    def __init__(self, body, seed: int = 0, slip: bool = True):
        from robot.feel import Feel
        from robot.shape import Shape

        self.body, r = body, np.random.default_rng(seed + 130_000)
        L = body.env.L
        self.q, self.v = np.asarray(L.actuator_qpos_adr), np.asarray(L.actuator_dof_adr)
        self.back, self.has = np.where(L.backlash_qpos_adr >= 0, L.backlash_qpos_adr, 0), (L.backlash_qpos_adr >= 0).astype(float)
        self.feel = Feel(Shape(), body.dt)
        # what calibration leaves over: each joint's zero (the servos are set by eye against a jig: 0.8 degrees sd), the gyro's scale (LSM6DSOX datasheet: 1% at most; sd 0.5%),
        # its bias after it has lain still (0.02 degrees/s, and creeping), the board not quite level (0.7 degrees)
        self.zero, self.scale = r.normal(0, 0.014, len(self.q)), 1.0 + r.normal(0, 0.005)
        self.bias, a = np.radians(r.normal(0, 0.02, 3)), r.normal(0, math.radians(0.7), 2)
        self.tilt = np.array([[1, 0, 0], [0, math.cos(a[0]), -math.sin(a[0])], [0, math.sin(a[0]), math.cos(a[0])]]) @ np.array([[math.cos(a[1]), 0, math.sin(a[1])], [0, 1, 0], [-math.sin(a[1]), 0, math.cos(a[1])]])
        # Alone it is out by 1 to 4% of the way ahead and a little more to the side (``python -m quark.reckon``). The simulated floor is too good for more: a real sole creeps on boards and sinks into a rug, and papers on
        # legged robots with nothing but joint angles, foot contacts and a gyro give 10 to 18% of the way (arXiv 2209.07654 and later). So each robot counts its own share too much or
        # too little of every step, 10% sd, and 5% to the side, which it does not know
        self.more = np.array([1.0 + r.normal(0, 0.10), r.normal(0, 0.05)]) if slip else np.array([1.0, 0.0])
        self.rng, self.down, self.quat = r, False, None

    def move(self, s) -> tuple[float, float, float]:
        """After one step of the body (``s``: its state, of which only "it lies on the floor" is used)."""
        env, r = self.body.env, self.rng
        down = bool(getattr(s, "down", False))
        if getattr(env, "last_imu", None) is None or (down and not getattr(s, "getting_up", False) and not self.body.getup):
            return 0.0, 0.0, 0.0
        gyro, acc = env.last_imu
        if down != self.down:  # over, or back on its feet: no step made of the difference
            self.down, self.feel._was = down, None
        self.bias = self.bias + r.normal(0, math.radians(0.002), 3) * math.sqrt(self.body.dt)
        turning = self._turning(env.qpos[0, 3:7]) if self.quat is not None else gyro  # (the real one reads all that its gyro has measured since the last step, not one look)
        self.quat = env.qpos[0, 3:7].copy()
        g, w = (self.tilt @ x * self.scale + self.bias + r.normal(0, n, 3) for x, n in ((gyro, 0.03), (turning, 0.01)))
        a = self.tilt @ acc + r.normal(0, 0.3, 3)
        angle = np.round((env.qpos[0][self.q] + env.qpos[0][self.back] * self.has + self.zero) / PER_COUNT) * PER_COUNT
        speed = env.qvel[0][self.v] + r.normal(0, 0.05, len(self.v))
        f = self.feel
        x0, y0, h0 = f.xy[0], f.xy[1], f.heading
        f.step(g, a, angle, speed, np.zeros(2, dtype=bool) if down else np.asarray(env.last_feet[1], dtype=bool), turning=w)  # (on the floor only the gyro counts on)
        dx, dy, dh = f.xy[0] - x0, f.xy[1] - y0, wrap(f.heading - h0)
        c, n = math.cos(h0 + 0.5 * dh), math.sin(h0 + 0.5 * dh)
        ahead, left = c * dx + n * dy, -n * dx + c * dy
        return ahead * self.more[0], left * self.more[0] + ahead * self.more[1], dh

    def _turning(self, q) -> np.ndarray:
        """How the trunk has turned since the last step, rad/s about its own axes."""
        a, b = self.quat, q
        w = a[0] * b[0] + a[1:] @ b[1:]
        v = a[0] * b[1:] - b[0] * a[1:] - np.cross(a[1:], b[1:])
        if w < 0:
            w, v = -w, -v
        n = float(np.linalg.norm(v))
        return (2.0 * math.atan2(n, w) / max(n, 1e-12)) * v / self.body.dt if n > 1e-9 else np.zeros(3)


def reads(square: float, slant: float, blur: float) -> float:
    """How likely a tag is read whose little squares are that many pixels high, seen that far from square on (rad), in a picture blurred over that many pixels."""
    return 0.97 / (1.0 + math.exp(-(square * math.cos(slant) / math.hypot(1.45, 0.60 * blur) - 1.0) / 0.07)) / (1.0 + math.exp(-(square - 2.15) / 0.12))


class Eyes:
    """The camera's part: which tags it reads and where it sees the floor end. From an experiment with OpenCV's reader on drawn pictures of a 12 cm tag36h11 at 777 pixels a radian
    (28,800 pictures: distance 0.4 to 5 m, slant to 75 degrees, blur to 12 pixels, day and evening noise): it is read while its squares are more than about 1.35 pixels wide and 2 high, or 0.57
    of the blur; the distance is then right to 0.5% a metre, the slant to 2 or 3 degrees within 2 m and worthless beyond 2.5. The camera is the one of generation 20 (hardware/slim/camera.json):
    behind the left eye, 84 by 68 degrees, a rolling shutter, and in the evening as long an exposure as its 30 pictures a second allow."""

    ACROSS, UP = math.radians(41.0), math.radians(33.0)  # half of what it sees, less a little for a whole tag
    LENS = (0.094, 0.040, -0.032)  # m from the model's site "head": ahead, left, up (by the drawing)
    SHUTTER = (0.012, 0.033)  # s: by day, in the evening

    EVERY, FLOOR_EVERY = 0.2, 0.34  # s between pictures read for tags (a Compute Module 5 has time for more), and between maps of the free floor
    RAYS = np.radians(np.linspace(-40, 40, 22))

    def __init__(self, world, body, tags: list[dict], seed: int = 0):
        self.world, self.body, self.tags = world, body, tags
        r = self.rng = np.random.default_rng(seed + 140_000)
        # the neck's four zeros are out as well; the duck puts them right against the tag on its dock whenever it stands there, and this is left over
        # (that the lens sits a degree or two askew in its holder goes with them)
        self.yaw_off, self.pitch_off, self.range_off = r.normal(0, math.radians(0.8)), r.normal(0, math.radians(0.6)), 1.0 + r.normal(0, 0.01)
        self.t = self.floor_t = -1e9
        self.dir = self.net = None

    def look(self, t: float, s) -> tuple[list[Sighting], dict | None]:
        """What the pictures of this moment say: tags, and now and then the floor's edges as {"bearing", "distance", "what", "eye"} arrays."""
        d = s.head_dir / np.linalg.norm(s.head_dir)
        turn = 0.0 if self.dir is None else math.acos(float(np.clip(d @ self.dir, -1, 1))) / self.body.dt  # rad/s: how fast the picture runs
        self.dir = d
        out, floor = [], None
        if getattr(s, "down", False):
            return out, floor
        light = float(getattr(self.world, "light", 1.0))
        c, n = math.cos(s.yaw), math.sin(s.yaw)
        left = np.array([-d[1], d[0], 0.0]) / max(math.hypot(d[0], d[1]), 1e-3)
        lens = s.head_pos + self.LENS[0] * d + self.LENS[1] * left + self.LENS[2] * np.cross(d, left)
        s = dataclasses.replace(s, head_pos=lens)  # (from here on: seen from the lens)
        e = lens[:2] - s.pos[:2]
        eye = (c * e[0] + n * e[1], -n * e[0] + c * e[1])  # where its eye is, seen from the middle of its body: known from the neck's joints
        shut = self.SHUTTER[0] if light > 0.6 else self.SHUTTER[1]
        blur = turn * shut * FOCUS  # px
        az, el = math.atan2(d[1], d[0]), math.asin(float(np.clip(d[2], -1, 1)))
        if t - self.t >= self.EVERY:
            self.t = t
            for g in self.tags:
                v = np.asarray(g["pos"][:2]) - s.head_pos[:2]
                r = float(np.hypot(*v))
                b, up = math.atan2(v[1], v[0]), math.atan2(g["pos"][2] - s.head_pos[2], max(r, 0.05))
                slant = wrap(math.atan2(-v[1], -v[0]) - g["yaw"])
                if r < 0.15 or abs(wrap(b - az)) > self.ACROSS or abs(up - el) > self.UP or abs(slant) > 1.35 or self.hidden(s.head_pos, g):
                    continue
                f = FOCUS / max(math.cos(wrap(b - az)), 0.4)
                square = TAG / 8 * f / r  # px: one of its little squares
                if self.rng.random() > reads(square, slant, blur):
                    continue
                sd_r, sd_b = r * (0.004 + 0.006 * r), math.radians(0.35) + (0.015 + 0.5 * shut) * turn  # (the picture and the neck's angles are read some 20 ms apart, and its lines one after the other)
                facing = slant + self.rng.normal(0, math.radians(1.0 + 1.6 * r)) if r < 2.4 else None
                if facing is not None and r > 1.8 and self.rng.random() < 0.08:
                    facing = -slant  # (a small tag seen nearly square can be taken for its mirror image)
                out.append(Sighting(g["id"], wrap(b - s.yaw) + self.yaw_off + self.rng.normal(0, sd_b), up, r * self.range_off + self.rng.normal(0, sd_r), facing, t, math.radians(1.0) + 0.03 * turn,
                                    r * (0.012 + 0.006 * r) + 0.01, math.radians(3.0 + 2.5 * r), eye))
            self.net = self.posts(s, az, el, eye) if turn < 0.9 else None
            self.net_eye = eye
        if t - self.floor_t >= self.FLOOR_EVERY and turn < 1.2:
            self.floor_t = t
            floor = self.floor(s, az, el, eye, light)
        return out, floor

    def posts(self, s, az: float, el: float, eye) -> list | None:
        """The little goal's two front posts, which a network that finds corner points gives to about three pixels: how far off they are follows from the 60 cm between them.
        -> [(bearing, distance) of its left post as one looks into it, of its right one], or None"""
        from .house import GOAL_HALF

        o = next((o for o in self.world.obstacles if o.kind == "goal"), None)
        if o is None:
            return None
        two = [o.pos + np.array([-GOAL_HALF[0], k * GOAL_HALF[1]]) - s.head_pos[:2] for k in (1.0, -1.0)]
        r = [float(np.hypot(*v)) for v in two]
        b = [math.atan2(v[1], v[0]) for v in two]
        if max(r) > 3.8 or any(abs(wrap(x - az)) > self.ACROSS for x in b) or not -self.UP < math.atan2(0.2 - s.head_pos[2], min(r)) - el < self.UP or two[0][0] < 0.05 or self.rng.random() < 0.1:
            return None  # (from behind the net it does not know its front)
        m = np.mean(r)
        off = 1.0 + self.rng.normal(0, 0.008 * m)
        return [(wrap(x - s.yaw) + self.yaw_off + self.rng.normal(0, 0.005), q * off * self.range_off + self.rng.normal(0, 0.01)) for x, q in zip(b, r)]

    def hidden(self, head, g) -> bool:
        """Is there something as tall as the tag between it and the eye?"""
        a, b = head[:2], np.asarray(g["pos"][:2])
        for o in self.world.obstacles:
            if o.solid and o.kind in TALL and o.kind != g.get("on"):
                p = a + np.linspace(0.05, 0.97, 24)[:, None] * (b - a)
                if o.box and (np.abs(p - o.pos) < np.asarray(o.box)).all(axis=1).any():
                    return True
        return any(not q.gone and not getattr(q, "unseen", False) and _near_line(a, b, q.pos) < 0.17 for q in self.world.people)

    def floor(self, s, az: float, el: float, eye, light: float) -> dict:
        """Where the floor ends, for two dozen directions: what stands there meets the floor so far below the horizon. A degree too high or low is 5 cm at a metre and 19 at two."""
        ang = az + self.RAYS
        r, what = cast(s.head_pos[:2], ang, self.world.obstacles, self.world.people)
        h = float(s.head_pos[2])
        down = np.arctan2(h, r)
        low = -el - self.UP < down  # (inside the picture's lower edge)
        low = low & (down < -el + self.UP)
        k = low & (r < 3.0 * min(light + 0.2, 1.0)) & (r > 0.12) & (self.rng.random(len(r)) > 0.15) & np.array([w != "" for w in what])
        seen = h / np.tan(np.clip(down + self.pitch_off + self.rng.normal(0, math.radians(0.35)) + self.rng.normal(0, math.radians(0.3), len(r)), 0.03, 1.5))
        wrong = self.rng.random(len(r)) < 0.03  # a shadow, a sock, a pattern in the wood
        seen = np.where(wrong, seen * self.rng.uniform(0.3, 0.95, len(r)), seen)
        out = dict(bearing=np.array([wrap(a - s.yaw) for a in ang[k]]) + self.yaw_off, distance=seen[k], what=[w for w, q in zip(what, k) if q], eye=eye)
        rug = next((o for o in self.world.obstacles if o.kind == "rug"), None)
        if rug is not None:  # and where the rug begins or ends, which it sees as well as a wall
            from .house import RUG

            mid, half = np.array([(RUG[0] + RUG[1]) / 2, (RUG[2] + RUG[3]) / 2]), np.array([(RUG[1] - RUG[0]) / 2, (RUG[3] - RUG[2]) / 2])
            u = np.stack([np.cos(ang), np.sin(ang)], axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = (mid - half - s.head_pos[:2]) / u, (mid + half - s.head_pos[:2]) / u
            lo, hi = np.nanmax(np.minimum(a, b), axis=1), np.nanmin(np.maximum(a, b), axis=1)
            e = np.where(hi < np.maximum(lo, 0.0), 99.0, np.where(lo > 0, lo, hi))
            k = (e < r) & (e < 2.5) & (np.arctan2(h, e) > -el - self.UP) & (np.arctan2(h, e) < -el + self.UP) & (self.rng.random(len(e)) > 0.2)
            out["rug"] = (np.array([wrap(x - s.yaw) for x in ang[k]]) + self.yaw_off, h / np.tan(np.clip(np.arctan2(h, e[k]) + self.pitch_off + self.rng.normal(0, math.radians(0.45), int(k.sum())), 0.03, 1.5)))
        return out


TALL = ("wall", "stairs_up", "bookshelf", "counter", "sofa", "goal")  # what a tag at knee height cannot be seen over


def _near_line(a, b, p) -> float:
    v, w = b - a, np.asarray(p) - a
    k = float(np.clip((v @ w) / max(v @ v, 1e-6), 0.0, 1.0))
    return float(np.hypot(*(w - k * v)))


def cast(eye, ang, obstacles, people=()) -> tuple[np.ndarray, list[str]]:
    """How far from a point the floor is free in each direction, and what ends it."""
    u = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    best, what = np.full(len(ang), 99.0), [""] * len(ang)
    for o in obstacles:
        if not o.solid and o.kind not in ("stairs_down",):
            continue
        r = _hit_box(eye, u, o.pos, o.box) if o.box else _hit_disc(eye, u, o.pos, o.radius)
        for i in np.flatnonzero(r < best):
            best[i], what[i] = r[i], o.kind
    for q in people:
        if not q.gone and not getattr(q, "unseen", False):
            r = _hit_disc(eye, u, q.pos, 0.13)
            for i in np.flatnonzero(r < best):
                best[i], what[i] = r[i], "person"
    return best, what


def _hit_box(eye, u, mid, half) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (np.asarray(mid) - np.asarray(half) - eye) / u, (np.asarray(mid) + np.asarray(half) - eye) / u
    lo, hi = np.nanmax(np.minimum(a, b), axis=1), np.nanmin(np.maximum(a, b), axis=1)
    return np.where((hi >= np.maximum(lo, 0.0)) & (lo > 0.0), lo, 99.0)


def _hit_disc(eye, u, mid, radius) -> np.ndarray:
    v = np.asarray(mid) - eye
    along, off = u @ v, u[:, 0] * v[1] - u[:, 1] * v[0]
    inside = radius * radius - off * off
    r = along - np.sqrt(np.maximum(inside, 0.0))
    return np.where((inside > 0) & (r > 0), r, 99.0)


# ------------------------------------------------------------------------------------------------ in a scene

# Where an owner would stick the sheets: at its eye level, on the dock, by the doors and on what is large and stays put. x, y, height, which way it looks
TAGS = [dict(id="dock", pos=(-3.49, -0.60, 0.30), yaw=0.0), dict(id="front_door", pos=(-3.49, 1.30, 0.35), yaw=0.0), dict(id="stairs", pos=(-2.29, 2.45, 0.35), yaw=0.0, on="stairs_up"),
        dict(id="bookshelf", pos=(1.30, 2.64, 0.30), yaw=-math.pi / 2, on="bookshelf"), dict(id="counter", pos=(1.79, 1.05, 0.30), yaw=math.pi, on="counter"), dict(id="kitchen", pos=(3.49, -1.20, 0.35), yaw=math.pi),
        dict(id="sofa", pos=(-1.30, -2.14, 0.25), yaw=math.pi / 2, on="sofa"), dict(id="toy_box", pos=(-3.15, -2.49, 0.25), yaw=math.pi / 2, on="toy_box")]


class Own:
    """A duck that is told nothing: its reckoning, its eyes, its map. ``step`` after every step of the body; ``state`` is what its decider is given for the truth."""

    def __init__(self, body, world, seed: int, map=None, tags=None, slip: bool = True):
        self.steps, self.eyes, self.world = Steps(body, seed, slip), Eyes(world, body, TAGS if tags is None else tags, seed), world
        self.map, self.where, self.outlines = map, None, None
        self.rng = np.random.default_rng(seed + 150_000)
        self.odd: dict[tuple, list] = {}  # where the floor ends and nothing on the map says why: (cell) -> times seen
        self.frame = None  # how its map lies in the house (for whoever sets the scene or marks it)
        self.net = None  # where it has last seen the little goal: middle, the way into it, when
        self.was_down, self.log = False, None  # (log: on a tour, all that it felt and saw, to go over it again afterwards)

    def begin(self, s, sd=(0.10, 0.10, math.radians(4.0))) -> None:
        """At the start of a scene: it has been about for a while and knows its place as well as such a duck does in the middle of the day (``python -m quark.reckon --day``)."""
        e = self.rng.normal(0, 1, 3) * np.asarray(sd)
        x, y, a = self.on_map(s)
        self.where = self.map.locate((x + e[0], y + e[1], a + e[2]), sd)
        self.outlines, self.kinds = self.map.outlines(), {x.kind for x in self.map.things.values()}

    def step(self, t: float, s) -> dict | None:
        a, l, turn = self.steps.move(s)
        w = self.where
        w.move(a, l, turn)
        down = bool(getattr(s, "down", False))
        if self.was_down and not down:  # on its feet again, somewhere near: the gyro has gone on counting, the feet have not
            w.shaken(0.25, 0.12)
        self.was_down = down
        self.eyes.net = None
        tags, floor = self.eyes.look(t, s)
        if self.eyes.net is not None:
            self.goal(t)
        if self.log is not None:
            self.log.append(((a, l, turn), tags, floor))
        if tags:
            w.see(tags)
        if floor is not None and len(floor["distance"]):
            if w.learning:
                self.map.note(w, floor)
            else:
                w.feel_round(floor, self.outlines, t, self.kinds)
        return floor

    def goal(self, t: float) -> None:
        """The little goal, where it sees it now, from where it believes it is: ball and goal and duck are then right to one another however far out its reckoning is."""
        from .house import GOAL_HALF

        cam, _ = self.where._camera(self.eyes.net_eye)
        a, b = (cam + r * np.array([math.cos(self.where.m[2] + w), math.sin(self.where.m[2] + w)]) for w, r in self.eyes.net)
        way = math.atan2(*(a - b)[::-1]) - math.pi / 2  # the way into it (0: it opens to the west)
        mid = (a + b) / 2 + GOAL_HALF[0] * np.array([math.cos(way), math.sin(way)])
        g = self.net
        if g is None or float(np.hypot(*(mid - g[0]))) > 0.5 or t - g[2] > 6.0:
            self.net = [mid, way, t]
        else:
            k = 0.35
            self.net = [g[0] + k * (mid - g[0]), g[1] + k * wrap(way - g[1]), t]

    def tell(self, decider) -> None:
        """What it has seen that is not on its map, for the decider."""
        if self.net is None:
            return
        from .house import GOAL_HALF
        from .mind.decider import Track

        k = decider.tracks.get("goal")
        if k is None:
            k = decider.tracks["goal"] = Track("goal", "obstacle", "goal", self.net[0].copy(), 0.1, self.net[2], self.net[2], radius=GOAL_HALF[0], box=tuple(GOAL_HALF), solid=True, stop=0.45)
            decider._shapes = (0, None, None)
        k.pos, k.seen_t, k.yaw = self.net[0].copy(), self.net[2], wrap(self.net[1])

    def state(self, s):
        return self.where.state(s)

    def on_map(self, s) -> tuple[float, float, float]:
        """Where it truly is, in the terms of its own map: that may lie a little askew to the house and shifted, and is no less right for it (by the tags: where they hang and where it has put them)."""
        if self.frame is None:
            at = {g["id"]: g for g in self.eyes.tags}
            two = [(np.asarray(at[k]["pos"][:2]), np.asarray(self.map.tags["m"][i : i + 2])) for k, i in (self.map.tags.get("where") or {}).items() if k in at]
            if len(two) < 3:
                self.frame = (0.0, np.zeros(2))
            else:
                P, Q = np.array([a for a, _ in two]), np.array([b for _, b in two])
                p, q = P - P.mean(axis=0), Q - Q.mean(axis=0)
                a = math.atan2(float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum()), float((p * q).sum()))
                c, n = math.cos(a), math.sin(a)
                self.frame = (a, Q.mean(axis=0) - np.array([[c, -n], [n, c]]) @ P.mean(axis=0))
        a, t = self.frame
        c, n = math.cos(a), math.sin(a)
        return float(c * s.pos[0] - n * s.pos[1] + t[0]), float(n * s.pos[0] + c * s.pos[1] + t[1]), wrap(s.yaw + a)

    def off(self, s) -> tuple[float, float]:
        """How far out it really is (for whoever marks it; the duck never sees this)."""
        x, y, a = self.where.pose
        u, v, b = self.on_map(s)
        return float(math.hypot(x - u, y - v)), abs(wrap(a - b))


# (turning about now this way, now that: a gyro that counts half a per cent too much is 23 degrees out after thirteen rounds the same way)
TOUR = ("turn 360", "go -2.85,0.9", "turn -360", "face -3.45,0.9", "go -1.4,1.5", "turn 360", "go bookshelf", "turn -360", "go 1.4,0.2", "turn 360", "go kitchen", "turn -360", "go 2.6,-2.3", "turn 360", "go 1.6,-1.0", "turn -360", "go 0.5,-0.9", "turn 360",
        "go -0.4,-0.6", "ring coffee_table 1 left", "go -1.2,-1.75", "turn -360", "go toy_box", "turn 360", "go -1.9,0.6", "turn -360", "go dock", "turn 360")
SAID = {"-3.45,0.9": dict(kind="front_door", ahead=0.45, radius=0.3), "kitchen": dict(kind="kitchen", area="the kitchen", radius=0.4), "-1.4,1.5": dict(area="the hall"), "bookshelf": dict(area="the hall"), "1.4,0.2": dict(area="the living room"),
        "0.5,-0.9": dict(kind="dining_table", ahead=1.0, radius=0.6, area="the living room"), "-0.4,-0.6": dict(area="the living room"), "-1.9,0.6": dict(area="the living room"), "toy_box": dict(area="the living room"), "2.6,-2.3": dict(area="the kitchen"), "1.6,-1.0": dict(area="the living room")}


def tour(gen: int, seed: int, slip: bool = True, log=None, whole: bool = False):
    """The owner shows it round, once: it walks after them and turns about at each stop, and draws its map of what it sees. (That it follows somebody is played by letting its legs, not its
    map, know the way.) -> (the map, how far out it was on the way)"""
    from . import trials
    from .house import Floor
    from .mind import plan as P
    from .mind.where import Map, Where

    q, w, _ = trials._asked(gen, seed, Floor())
    b, d = q.body, q.decider
    b.place(-3.0, -0.6, 0.0)
    w.t = b.t
    s = b.state()
    own = Own(b, w, seed, Map(), slip=slip)
    own.where = Where((s.pos[0], s.pos[1], s.yaw))  # it begins on its dock: that is where its map has its middle and which way is east
    own.where.learning, own.log = True, []
    start = own.where.pose
    own.map.told.append((1, dict(kind="dock", ahead=-0.25, radius=0.12)))
    n, off = 0, []
    for text in TOUR:
        d.report = None
        for _ in range(10 if not n else 1):
            s = b.step(np.zeros(7))
        d.do(P.parse(text, lambda i: d.plan.known(d, i), strict=True)["steps"], w.t)
        t0 = b.t
        while d.report is None and b.t - t0 < 90.0:
            w.step(b.dt, s.pos, s.yaw, s.vel)
            D = d.step(q.senses.perceive(w, s, b.head_rate(), walking=False), s)
            a = 0.8 * math.sin(2 * math.pi * b.t / 4.0)  # it looks about as it goes, and down at the floor before it
            D.command[3:6] = b.gaze_command(np.array([math.cos(s.yaw + a), math.sin(s.yaw + a), -0.25]) / 1.031, s.yaw)
            s = b.step(D.command)
            own.step(w.t, s)
            n += 1
            if n % 50 == 0:
                off.append(own.off(s))
        said = SAID.get(text.split()[1])
        if said:
            x, y, a = own.where.pose
            own.map.told.append((len(own.log), said))
    own.map.whole = whole
    own.map.close(own.where, own.log, start)
    return own.map, np.array(off), dict(secs=round(b.t), falls=b.falls, tags=len(own.where.tags))


class View:
    """What the house's own list of places tells older generations, told from the duck's map."""

    def __init__(self, map, house):
        self.map, self.house, self.toys = map, house, house.toys

    def area(self, p) -> str:
        far = {}
        for name, x, y in self.map.areas:  # (it knows the rooms by where their names were said, and there is no line on the floor: about as near to two of them, it is between them)
            far[name] = min(far.get(name, 99.0), math.hypot(x - p[0], y - p[1]))
        two = sorted(far, key=far.get)[:2]
        if len(two) > 1 and far[two[1]] - far[two[0]] < (0.2 if "the kitchen" in two else 0.5):
            return f"between {two[0]} and {two[1]}"
        return self.map.area(p) + (", at the top of the stairs going down" if (s := self.map.things.get("stairs_down")) is not None and s.gap(p) < 0.9 else "")

    def where(self, p) -> str:
        return self.map.near(p)

    def at_top_of_stairs(self, p) -> bool:
        s = self.map.things.get("stairs_down")
        return s is not None and s.gap(p) < 0.32 and abs(p[0] - s.pos[0]) < s.box[0] + 0.15


MAPS = 12  # robots that have been shown round; a scene takes one of them by its seed


def map_of(robot: int, gen: int = 20):
    """The map that this robot drew on its tour. Those of a finished generation are kept with it (assets/maps); while it is being made, in runs/errands/maps, and a missing one is drawn anew
    (the tour takes half a minute)."""
    from pathlib import Path

    from .mind.where import Map

    root = Path(__file__).resolve().parent.parent
    f = root / "assets" / "maps" / f"{gen}_{robot}.json"
    if f.exists():
        return Map.load(f)
    f = root / "runs" / "errands" / "maps" / f"{gen}_{robot}.json"
    if not f.exists():
        m, off, info = tour(20, 70 + robot, whole=True) if gen == 22 else tour(gen, 70 + robot)  # (22's: the tours of 20's robots, the same steps and the same looks, drawn with things as long as they are)
        f.parent.mkdir(parents=True, exist_ok=True)
        m.save(f.with_suffix(".new"))
        f.with_suffix(".new").rename(f)
    return Map.load(f)


def own_of(q, world, seed: int, gen: int = 20) -> Own:
    """For a scene: the duck's own reckoning and map in place of what the simulator knows. Clears the decider's tracks and draws its own."""
    from .mind.decider import Track

    robot = seed % MAPS
    gen = 22 if q.decider.cfg.get("whole_map", 0.0) > 0.5 else 20 if gen > 21 else gen
    own = Own(q.body, world, 70 + robot, map_of(robot, gen))
    own.map.by_sheets = q.decider.cfg.get("sheets_by", 0.0) > 0.5
    own.eyes.rng, own.steps.rng = np.random.default_rng(seed + 160_000), np.random.default_rng(seed + 170_000)
    q.decider.tracks.clear()
    q.decider.tracks.update(own.map.tracks(Track))
    q.decider.cfg["where"] = 1.0
    q.decider._shapes = (0, None, None)
    return own


# ------------------------------------------------------------------------------------------------ laps, errands and goals on its own map

SPOTS = dict(front_door=(-3.45, 0.9), dock=(-3.25, -0.6))
TWO = [("front_door", "sofa"), ("bookshelf", "dock"), ("coffee_table", "front_door"), ("dock", "bookshelf"), ("sofa", "bookshelf"), ("toy_box", "front_door")]  # the critic's (work/critique19, lost.py)


def ask(job) -> dict:
    """The critic's three: once round the coffee table; to one place and then to another; the ball in the goal. ``how``: "told" (map and position given), "own", "carried" or "blind"."""
    what, gen, seed, how = job
    import os

    os.nice(5)
    from . import trials
    from .house import COFFEE_TABLE, GOAL_SPOT, Floor, furniture, in_goal
    from .mind import plan as P

    rng, ball = np.random.default_rng(31000 + seed), None
    rng.uniform(-math.pi, math.pi), rng.random()  # (his dice)
    if what == "goal":
        while True:
            ball = float(rng.uniform(-2.2, 0.85)), float(rng.uniform(-1.75, 1.4))
            q, w, _ = trials._asked(gen, seed, Floor(ball=ball, goal=GOAL_SPOT))
            if q.body._lumps.clear(*ball, 0.1):
                break
    else:
        q, w, _ = trials._asked(gen, seed, Floor())
    b, d = q.body, q.decider
    if os.environ.get("QUARK_TRIAL_SET"):  # decider settings to try, as JSON
        import json

        d.cfg.update(json.loads(os.environ["QUARK_TRIAL_SET"]))
    while True:
        at = rng.uniform(-2.0, 0.8), rng.uniform(-0.1, 1.4)
        if b._lumps.clear(*at) and (ball is None or math.hypot(at[0] - ball[0], at[1] - ball[1]) > 0.4):
            break
    text = "push goal" if what == "goal" else "ring coffee_table 1 left" if what == "ring" else "go {}; wait 2; go {}".format(*TWO[seed % 6])
    b.place(*at, rng.uniform(-math.pi, math.pi))
    w.t = b.t
    s, own = b.state(), None
    if how != "told":
        own = own_of(q, w, seed, gen)
        own.begin(s)
        d.where = own.where
        if how == "carried":  # somebody has put it down elsewhere, and it has not noticed: it believes that it is where it was
            own.where.m[:3] += [*(rng.uniform(1.0, 2.5) * np.array([math.cos(seed), math.sin(seed)])), rng.uniform(1.0, 5.0)]
        if how == "blind":  # no tag is left on the walls, and it does not see where the floor ends (it is dark)
            own.eyes.tags, own.eyes.FLOOR_EVERY = [], 1e9
    n, begun, over, still, path, balls, off, f0 = 0, None, None, 0.0, [], [], [], b.falls
    while begun is None or b.t - begun < (80.0 if what == "goal" else 170.0):
        w.step(b.dt, s.pos, s.yaw, s.vel)
        if b.has_ball:
            z = b.ball_state()
            w.ball.pos[:], w.ball.vel[:], w.ball.height = z[:2], z[7:9], float(z[2])
            still = still + b.dt if float(np.hypot(*z[7:9])) < 0.02 else 0.0
        p = q.senses.perceive(w, s, b.head_rate(), walking=abs(b.command[0]) > 0.03)
        if own is not None:
            p.seen = [x for x in p.seen if x.kind != "obstacle"]
        s = b.step(d.step(p, s if own is None else own.state(s)).command)
        if own is not None:
            own.step(w.t, s)
            own.tell(d)
        n += 1
        if begun is None:
            if what == "goal" and own is not None:  # (it has had a look round before it is asked: the goal has stood there a while)
                if n == 15:
                    d.do(P.parse("find goal; stay", strict=True)["steps"], w.t)
                if d.report is None and n < 3000:
                    continue
                n, d.report = 15, None
            if n == 15:
                got = P.parse(text, lambda i: d.plan.known(d, i), strict=True)
                if got["bad"]:
                    return dict(what=what, how=how, seed=seed, ok=False, said_done=False, why=f"does not know {got['bad']}", falls=0, bumps=0, secs=0, off=[])
                d.do(got["steps"], w.t)
                begun = b.t
            continue
        path.append(s.pos[:2].copy())
        if own is not None and n % 25 == 0:
            off.append((*own.off(s), *own.where.out))
        if b.has_ball:
            balls.append((*w.ball.pos, still))
        if d.report is not None:
            over = over or b.t
            if not b.has_ball or still >= 0.5 or b.t - over > 3.0:
                break
    path = np.array(path)
    F = {o.kind: o for o in furniture()}
    gap = lambda k, x: F[k].gap(x) if F[k].solid else float(np.hypot(*(x - np.asarray(SPOTS[k]))))
    if what == "goal":
        ok = bool(len(balls) and in_goal(GOAL_SPOT, balls[-1]))
    elif what == "ring":
        ok = trials.winding(path, COFFEE_TABLE[0]) >= 343
    else:
        one, two = TWO[seed % 6]
        ok = min(gap(one, x) for x in path[::10]) < 1.0 and gap(two, path[-1]) < 1.0
    far = [round(min(gap(one, x) for x in path[::10]), 2), round(gap(two, path[-1]), 2)] if what == "errand" else [round(trials.winding(path, COFFEE_TABLE[0]))] if what == "ring" else [round(float(balls[-1][k] - GOAL_SPOT[k]), 2) for k in (0, 1)] if what == "goal" and balls else []
    return dict(what=what, how=how, seed=seed, far=far, ok=bool(ok and b.falls == f0), there=bool(ok), said_done=bool(d.report and d.report[0] == "done"), why=d.report[1] if d.report else None, falls=b.falls - f0, bumps=w.bumps, secs=round((over or b.t) - begun, 1),
                off=[(round(a, 3), round(math.degrees(c), 1), round(e, 3), round(math.degrees(f), 1)) for a, c, e, f in off])


def asks(kinds, hows, gen: int, robots: int, first: int, workers: int) -> None:
    import json
    import multiprocessing as mp
    from pathlib import Path

    J = [(k, gen, s, h) for k in kinds for h in hows for s in range(first, first + robots)]
    with mp.get_context("spawn").Pool(workers) as p:
        if "own" in hows:
            p.map(map_of, range(MAPS), chunksize=1)
        R = p.map(ask, J, chunksize=1)
    (Path(__file__).resolve().parent.parent / "runs" / "errands" / "own.json").write_text(json.dumps(R))
    for k in kinds:
        for h in hows:
            v = [r for r in R if r["what"] == k and r["how"] == h]
            o = np.array([x for r in v for x in r["off"]]).reshape(-1, 4)
            print(f"{k:7s} {h:5s} done {sum(r['ok'] for r in v)} of {len(v)} without a fall, got there {sum(r['there'] for r in v)}; says done and is not {sum(r['said_done'] and not r['there'] for r in v)}{', of these sure of it ' + str(sum(r['said_done'] and not r['there'] and 'not sure' not in (r['why'] or '') for r in v)) if h != 'told' else ''}; falls {sum(r['falls'] for r in v)}, bumps {sum(r['bumps'] for r in v)}; median {np.median([r['secs'] for r in v]):.0f} s"
                  + (f"; out by (m): median {np.median(o[:, 0]):.2f}, 90% {np.quantile(o[:, 0], 0.9):.2f}, most {o[:, 0].max():.2f}; heading (deg): median {np.median(o[:, 1]):.1f}, 90% {np.quantile(o[:, 1], 0.9):.1f}, most {o[:, 1].max():.0f}; it reckons with (sd) {np.median(o[:, 2]):.2f} m, {np.median(o[:, 3]):.1f} deg, and is further out than twice that {100 * np.mean(o[:, 0] > 2 * o[:, 2]):.0f}% of the time" if len(o) else ""), flush=True)
            for r in v:
                if not r["ok"]:
                    print("     ", r["seed"], r["why"], "falls", r["falls"], "bumps", r["bumps"], "far", r.get("far"), "out", max((x[0] for x in r["off"]), default=0), flush=True)


# ------------------------------------------------------------------------------------------------ how far it drifts

def drift(job) -> dict:
    """One robot of generation 20 on the house's floor, told where it is, does one thing; beside it, its own reckoning from the same start."""
    what, gen, seed, slip = job
    import os

    os.nice(5)
    from . import trials
    from .house import Floor
    from .mind import plan as P

    q, w, rng = trials._asked(gen, seed, Floor())
    b, d = q.body, q.decider
    start, text = dict(straight=((-1.9, 0.6, 0.0), "path 1.1,0.6"), rug=((-1.2, 0.5, -math.pi / 2), "path -2.0,0.3 -2.0,-1.0 -0.4,-0.6 -0.4,0.4"), left=((-0.4, 0.7, 0.3), "turn 720"), right=((-0.4, 0.7, 0.3), "turn -720"),
                       side=((-0.6, 0.2, 0.0), "side 1.0"), errand=((-0.6, 0.6, 0.0), "go front_door; go sofa; ring coffee_table 1 left; go bookshelf; go dock"))[what]
    b.place(*start)
    w.t = b.t
    s, k, n = b.state(), Steps(b, seed, slip), 0
    pose, _begun, far, turned, was = None, False, 0.0, 0.0, None
    while b.t < 200.0:
        w.step(b.dt, s.pos, s.yaw, s.vel)
        s = b.step(d.step(q.senses.perceive(w, s, b.head_rate(), walking=False), s).command)
        n += 1
        a, l, t = k.move(s)
        if n == 25:
            d.do(P.parse(text, lambda i: d.plan.known(d, i), strict=True)["steps"], w.t)
            pose, was, first = np.array([s.pos[0], s.pos[1], s.yaw]), s.pos[:2].copy(), s.yaw
            total = 0.0
        elif pose is not None:
            m = pose[2] + 0.5 * t
            pose += [math.cos(m) * a - math.sin(m) * l, math.sin(m) * a + math.cos(m) * l, t]
            dy = wrap(s.yaw - first)
            total, first, turned = total + dy, s.yaw, turned + abs(dy)
            if n % 40 == 0:
                far += float(np.hypot(*(s.pos[:2] - was)))
                was = s.pos[:2].copy()
            if d.report is not None:
                break
    e = pose[:2] - s.pos[:2]
    go = np.array([math.cos(start[2]), math.sin(start[2])])
    return dict(what=what, seed=seed, slip=slip, far=round(far, 2), total=round(math.degrees(total), 1), off=round(float(np.hypot(*e)), 3), ahead=round(float(e @ go), 3), side=round(float(go[0] * e[1] - go[1] * e[0]), 3), turn=round(math.degrees(wrap(pose[2] - s.yaw)), 2), falls=b.falls,
                secs=round(b.t, 1), ok=d.report[0] if d.report else None)


def main() -> None:
    import argparse
    import json
    import multiprocessing as mp
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, default=24)
    ap.add_argument("--gen", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--asks", default="", help="ring,errand,goal: the critic's three, told and on its own map")
    ap.add_argument("--how", default="told,own")
    ap.add_argument("--first", type=int, default=41000)
    a = ap.parse_args()
    if a.asks:
        return asks(a.asks.split(","), a.how.split(","), a.gen, a.robots, a.first, a.workers)
    J = [(w, a.gen, 42000 + s, slip) for w in ("straight", "rug", "side", "left", "right", "errand") for slip in (False, True) for s in range(a.robots)]
    with mp.get_context("spawn").Pool(a.workers) as p:
        R = p.map(drift, J, chunksize=1)
    out = Path(__file__).resolve().parent.parent / "runs" / "errands"
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift.json").write_text(json.dumps(R))
    for w in ("straight", "rug", "side", "left", "right", "errand"):
        for slip in (False, True):
            v = [r for r in R if r["what"] == w and r["slip"] == slip and r["falls"] == 0]
            f = lambda k: np.array([r[k] for r in v])
            print(f"{w:9s} {'with the share a real floor takes' if slip else 'simulated feet alone':34s} n {len(v)}  {f('far').mean():5.2f} m, {f('secs').mean():4.0f} s | out by, m: rms {np.sqrt((f('off') ** 2).mean()):.3f} ({100 * np.sqrt((f('off') ** 2).mean()) / max(f('far').mean(), 0.1):.0f}% of the way), "
                  f"ahead {f('ahead').mean():+.3f} sd {f('ahead').std():.3f}, side {f('side').mean():+.3f} sd {f('side').std():.3f} | heading, deg: mean {f('turn').mean():+.2f} sd {f('turn').std():.2f}, for {np.abs(f('total')).mean():.0f} net", flush=True)


if __name__ == "__main__":
    import os

    os.environ.setdefault("QUARK_NEXT", "1")
    main()
