"""The house Quark lives in: one storey of it, open plan, and the floor of it as physics.

    y = +3  +---------+------------------+----------+-----------------------------+
            | stairs  |      hall        | stairs   |          bookshelf          |
            |   up    |                  |  DOWN    |                             |
            | (a wall |                  | (a drop) |           +--- counter ------+  y = 0.9
            |  to it) |      top of the stairs      |           |                 |
     front  |                                                   |     KITCHEN     |
     door ->|                                                   |      (tile)     |
            |          +------- rug --------+                   | <- threshold strip along x = 1.8
     dock ->|          |    coffee table    |                   |
            |          +--------------------+     dining table  |
            | toy box  [        sofa        ]      and chairs   |
    y = -3  +---------------------------------------------------+-----------------+
          x = -3.5                                            x = 1.8          x = 3.5

Two halves:

* the place (``furnish``): walls and furniture as things to walk round (``world.Obstacle``, most of them rectangles),
  places the brain can be told about and sent to ("the dock", "the front door", "the stairs going down"), the zone of
  the stairs going down, and where this scene's toys lie;
* the floor as the body walks on it (``Floor``): hardwood, tile in the kitchen, a rug a few millimetres thick whose
  edge is a real lip, a threshold strip to step over, and toys: rigid things 10 to 40 mm tall, placed per scene and seed.

Simulation assumptions for the floor and obstacles:

* nothing is tiled. Hardwood and tile are the one plane the policy was trained on, with the grip of whichever of the
  two the robot is standing on (``HouseFloor.follow``); the rug is a single thin box, the threshold strip the cap of
  one buried cylinder, each toy a single box, sphere or capsule. A foot never straddles two pieces at the same level.
* nothing is moved after the model is compiled (the toys' places are compiled in), so MuJoCo's mid-phase index stays on.
* the robot is never set down on a toy or a lip: ``HouseFloor.clear_spot`` finds the nearest spot whose whole
  footprint is clear, and on the rug the robot is set down the rug's thickness higher.

A toy is fixed to the floor. That is conservative for blocks and crayons (a real one slides or tips when kicked,
this one trips the robot like a kerb) and kind for balls and cars (a real one rolls away under the foot).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os

import mujoco
import numpy as np

from .world import Ball, Obstacle

ROOM = (-3.5, 3.5, -3.0, 3.0)  # x0, x1, y0, y1, metres
RUG = (-2.4, 0.0, -1.9, -0.2)
RUG_THICK = 0.005
KITCHEN = (1.8, 3.5, -3.0, 0.9)
THRESHOLD = dict(x=1.8, y0=-3.0, y1=0.9, height=0.011, half_width=0.0375)  # a rounded door strip (a saddle), 11 mm proud, 75 mm wide
STAIRS_DOWN = (-0.9, 0.3, 2.1, 3.0)  # open along its south side (y = 2.1); banisters on the other two
STAIRS_UP = (-3.5, -2.3, 1.9, 3.0)
DOCK = (-3.25, -0.6)
FRONT_DOOR = (-3.45, 0.9)
TOP_OF_STAIRS = (-0.3, 1.55)  # the middle of the landing, half a metre back from the edge
KITCHEN_SPOT = (2.65, -0.9)
DINING_TABLE = (0.8, -2.1)

# grip (friction of the sole on it) and softness (contact time constant, s)
SURFACES = dict(hardwood=(0.5, 0.02), tile=(0.35, 0.02), rug=(0.9, 0.04))
CLIFF_REACH = 0.35  # m: how far ahead the cliff sensor notices a drop
TOY_SEE = 1.5  # m: toys are small; the camera makes them out only from this close (in daylight)

# The Playground ball and goal (generation 18): a soft ball 9 cm across and 30 g, and a common mini goal, 60 cm wide, 40 cm high, 30 cm deep
BALL_R, BALL_KG = 0.045, 0.030
ROLLS = 0.31  # m/s^2: what a rolling ball loses of its speed on boards and on the rug alike
GOAL_HALF, GOAL_H = (0.15, 0.30), 0.40  # half its depth and half its width, m
COFFEE_TABLE = (-1.2, -1.15), (0.45, 0.28)  # its middle, and half its size
GOAL_SPOT = (1.15, 0.25)  # in the living room, opening west: two metres of clear boards in front of it, and room to walk round behind it
NET = 0.01  # m: how thick its back and sides are

TOY_KINDS = {  # shape, half sizes (m), colours to draw from. Heights: brick and crayon 10 mm, car 25, block 36, ball 40.
    "block": dict(shape="box", size=(0.018, 0.018, 0.018), colors=[(0.90, 0.25, 0.20), (0.20, 0.45, 0.85), (0.95, 0.80, 0.20), (0.25, 0.65, 0.35)]),
    "brick": dict(shape="box", size=(0.016, 0.008, 0.005), colors=[(0.90, 0.25, 0.20), (0.95, 0.80, 0.20), (0.20, 0.45, 0.85)]),
    "car": dict(shape="box", size=(0.035, 0.0175, 0.0125), colors=[(0.85, 0.20, 0.25), (0.15, 0.55, 0.75)]),
    "ball": dict(shape="sphere", size=(0.020,), colors=[(0.95, 0.55, 0.15), (0.80, 0.30, 0.70)]),
    "crayon": dict(shape="capsule", size=(0.005, 0.040), colors=[(0.55, 0.25, 0.75), (0.20, 0.70, 0.60), (0.90, 0.40, 0.20)]),
}


@dataclasses.dataclass(frozen=True)
class Toy:
    kind: str
    x: float
    y: float
    yaw: float
    size: tuple
    height: float  # top of it above the floor it lies on, m
    radius: float  # of its footprint, m
    color: tuple
    lift: float = 0.0  # what it lies on is this far above the hardwood (the rug's thickness)

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y])

    @property
    def shape(self) -> str:
        return TOY_KINDS[self.kind]["shape"]


def _in(rect, x, y, margin: float = 0.0) -> bool:
    return rect[0] - margin <= x <= rect[1] + margin and rect[2] - margin <= y <= rect[3] + margin


def _rect_edge_distance(rect, x, y) -> float:
    """Distance from a point to the outline of a rectangle (from either side)."""
    dx = max(rect[0] - x, 0.0, x - rect[1])
    dy = max(rect[2] - y, 0.0, y - rect[3])
    if dx > 0 or dy > 0:
        return math.hypot(dx, dy)
    return min(x - rect[0], rect[1] - x, y - rect[2], rect[3] - y)


def _threshold_distance(x, y) -> float:
    t = THRESHOLD
    return math.hypot(x - t["x"], max(t["y0"] - y, 0.0, y - t["y1"]))


def _box(kind, x0, x1, y0, y1, name="", solid=True, stop=None) -> Obstacle:
    return Obstacle(kind, ((x0 + x1) / 2, (y0 + y1) / 2), min(x1 - x0, y1 - y0) / 2, box=((x1 - x0) / 2, (y1 - y0) / 2), name=name, solid=solid, stop=stop)


HEIGHTS = dict(wall=1.0, stairs_up=1.0, sofa=0.40, bookshelf=1.0, counter=0.9, toy_box=0.35, banister=0.9)  # m, of what stands there as a block (the robot: 0.45)


def furniture() -> list[Obstacle]:
    """Everything that stands in the house, and the places in it. Solid things are walked round; a place that is not
    solid is somewhere to go (or, for the stairs going down, somewhere never to go)."""
    x0, x1, y0, y1 = ROOM
    s = STAIRS_DOWN
    out = [
        _box("wall", x0 - 0.3, x0, y0 - 0.3, y1 + 0.3), _box("wall", x1, x1 + 0.3, y0 - 0.3, y1 + 0.3),
        _box("wall", x0, x1, y0 - 0.3, y0), _box("wall", x0, x1, y1, y1 + 0.3),
        _box("banister", s[0] - 0.05, s[0], s[2], s[3]), _box("banister", s[1], s[1] + 0.05, s[2], s[3]),
        _box("stairs_up", *STAIRS_UP, name="the stairs going up"),
        _box("sofa", -2.3, -0.3, -3.0, -2.15, name="the sofa", stop=0.5),
        _box("coffee_table", -1.65, -0.75, -1.43, -0.87, name="the coffee table", stop=0.4),
        _box("bookshelf", 1.0, 2.2, 2.65, 3.0, name="the bookshelf", stop=0.5),
        _box("toy_box", -3.45, -2.85, -2.95, -2.5, name="the toy box", stop=0.4),
        _box("counter", 1.8, 3.5, 0.9, 1.2, name="the kitchen counter", stop=0.5),
    ]
    tx, ty = DINING_TABLE
    out += [Obstacle("table_leg", (tx + sx * 0.5, ty + sy * 0.35), 0.035) for sx in (-1, 1) for sy in (-1, 1)]
    out += [Obstacle("chair", (tx, ty + 0.6), 0.22), Obstacle("chair", (tx, ty - 0.62), 0.22)]
    out += [
        Obstacle("dock", DOCK, 0.12, name="your charging dock", solid=False, stop=0.12),
        Obstacle("front_door", FRONT_DOOR, 0.3, name="the front door", solid=False, stop=0.45),
        Obstacle("stairs_down", ((s[0] + s[1]) / 2, (s[2] + s[3]) / 2), (s[3] - s[2]) / 2, box=((s[1] - s[0]) / 2, (s[3] - s[2]) / 2),
                 name="the stairs going down", solid=False, stop=0.6),
        Obstacle("kitchen", KITCHEN_SPOT, 0.4, name="the kitchen", solid=False, stop=0.0),
        Obstacle("dining_table", DINING_TABLE, 0.6, name="the dining table", solid=False, stop=0.35),
        Obstacle("rug", ((RUG[0] + RUG[1]) / 2, (RUG[2] + RUG[3]) / 2 + 0.45), 0.3, name="the rug", solid=False, stop=0.0),
    ]
    return out


_SOLID = [o for o in furniture() if o.solid]


# ------------------------------------------------------------------------------------------- the floor as physics

@dataclasses.dataclass(frozen=True)
class Floor:
    """What the body walks on in one scene: the house's surfaces and lips, and this scene's toys.

    scatter     ((count, (x0, x1, y0, y1)), ...): toys strewn at random over an area, differently for each seed
    put         ((kind, x, y), ...): toys at exact places
    keep_clear  ((x, y, radius), ...): spots no scattered toy lies on (where the robot starts, where people stand)
    """

    scatter: tuple = ()
    put: tuple = ()
    keep_clear: tuple = ()
    rug: bool = True
    threshold: bool = True
    ball: tuple | None = None  # (x, y): a real ball lies there, part of the physics: feet strike it, furniture and walls stop it (None: no such ball)
    goal: tuple | None = None  # (x, y): the little goal stands there, open to the west
    solid: bool = False  # walls, furniture and the goal stop the robot too, at their real heights (from generation 21; before that they stopped the ball and nothing else, and the robot walked
    # through what it did not find its way round: world.bumps counted it). QUARK_SOLID=1 in the environment: every floor, for a trial

    def toys(self, seed: int = 0) -> tuple:
        return _toys(self, int(seed))

    def model(self, task: str, sim_dt: float, seed: int = 0) -> mujoco.MjModel:
        """The task's scene with this floor in it (the rug, the strip, the toys), compiled."""
        from duck import model as M

        G = mujoco.mjtGeom
        spec = mujoco.MjSpec.from_file(str(M.build_scene_xml(task)))
        floor = spec.body("floor")

        def add(name, type_, size, pos, quat=None, grip=0.6, soft=0.02):
            g = floor.add_geom()
            g.name, g.type = name, type_
            g.size = list(size) + [0.0] * (3 - len(size))
            g.pos = list(pos)
            if quat is not None:
                g.quat = list(quat)
            g.contype, g.conaffinity, g.priority = 1, 0, 1
            g.friction = [grip, 0.005, 0.0001]
            g.solref = [soft, 1.0]
            return g

        if self.rug:
            hx, hy = (RUG[1] - RUG[0]) / 2, (RUG[3] - RUG[2]) / 2
            add("house_rug", G.mjGEOM_BOX, (hx, hy, RUG_THICK / 2), ((RUG[0] + RUG[1]) / 2, (RUG[2] + RUG[3]) / 2, RUG_THICK / 2), None, *SURFACES["rug"])
        if self.threshold:
            t = THRESHOLD
            h, a = t["height"], t["half_width"]
            r = (a * a + h * h) / (2 * h)  # the cylinder whose cap is h tall and 2a wide
            add("house_threshold", G.mjGEOM_CYLINDER, (r, (t["y1"] - t["y0"]) / 2), (t["x"], (t["y0"] + t["y1"]) / 2, h - r),
                (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0), 0.5, 0.02)
        for k, toy in enumerate(self.toys(seed)):
            cz, sz = math.cos(toy.yaw / 2), math.sin(toy.yaw / 2)
            if toy.shape == "box":
                add(f"toy{k}", G.mjGEOM_BOX, toy.size, (toy.x, toy.y, toy.lift + toy.size[2]), (cz, 0.0, 0.0, sz), 0.6, 0.02)
            elif toy.shape == "sphere":
                add(f"toy{k}", G.mjGEOM_SPHERE, toy.size, (toy.x, toy.y, toy.lift + toy.size[0]), None, 0.6, 0.02)
            else:  # a capsule lying down: its axis (local z) tipped over, then turned to its yaw
                c45 = math.sqrt(0.5)
                quat = (cz * c45, -sz * c45, cz * c45, sz * c45)  # yaw about z, after a quarter turn about y
                add(f"toy{k}", G.mjGEOM_CAPSULE, toy.size, (toy.x, toy.y, toy.lift + toy.size[0]), quat, 0.6, 0.02)
        if self.solid or os.environ.get("QUARK_SOLID") == "1":
            self._add_house(spec)
        if self.ball is not None:
            self._add_ball(spec)
        for sen in spec.sensors:  # a foot on the rug or on a toy is a foot on the ground
            if sen.name.startswith("dt_contact_"):
                sen.reftype = mujoco.mjtObj.mjOBJ_BODY
                sen.refname = "floor"
        m = spec.compile()
        m.opt.timestep = sim_dt
        return m

    def _add_house(self, spec) -> None:
        """Everything that stands in the house as solid as it looks, for the robot (contype 1) and the ball (2). The robot is 0.45 m tall: it goes under no table and between no chair's legs.
        These shapes match the original simulation scene."""
        G, both = mujoco.mjtGeom, 3
        house = spec.worldbody.add_body(name="house")

        def add(name, type_, size, pos, soft=(0.02, 1.0)):
            g = house.add_geom(name=f"house_{name}", type=type_, size=[*size, 0.0, 0.0][:3], pos=pos)
            g.contype, g.conaffinity, g.priority, g.friction, g.solref = both, 0, 1, [0.4, 0.005, 0.0001], list(soft)
            return g

        for i, o in enumerate(furniture()):
            if not o.solid:
                continue
            x, y = (float(v) for v in o.pos)
            if o.kind == "coffee_table":
                for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                    add(f"coffee_leg{k}", G.mjGEOM_CYLINDER, (0.018, 0.19), [x + sx * (o.box[0] - 0.05), y + sy * (o.box[1] - 0.05), 0.19])
                add("coffee_top", G.mjGEOM_BOX, (o.box[0], o.box[1], 0.025), [x, y, 0.405])
            elif o.kind == "chair":
                for k in range(4):
                    a = math.pi / 4 + k * math.pi / 2
                    add(f"chair{i}_leg{k}", G.mjGEOM_CYLINDER, (0.018, 0.22), [x + 0.21 * math.cos(a), y + 0.21 * math.sin(a), 0.22])
                add(f"chair{i}_seat", G.mjGEOM_BOX, (0.21, 0.21, 0.02), [x, y, 0.46])
            elif o.kind == "table_leg":
                add(f"table_leg{i}", G.mjGEOM_CYLINDER, (float(o.radius), 0.36), [x, y, 0.36])
            elif o.box:
                h = HEIGHTS[o.kind] / 2
                add(f"{o.kind}{i}", G.mjGEOM_BOX, (float(o.box[0]), float(o.box[1]), h), [x, y, h])
        if self.goal is not None:
            for i, (x0, x1, y0, y1) in enumerate(goal_net(self.goal)):
                net = add(f"goal{i}", G.mjGEOM_BOX, ((x1 - x0) / 2, (y1 - y0) / 2, GOAL_H / 2), [(x0 + x1) / 2, (y0 + y1) / 2, GOAL_H / 2], (0.04, 1.0))
                net.priority = 3  # a net: it stops the ball rather than send it back

    def _add_ball(self, spec) -> None:
        """The ball, last in the model so that everything of the robot's keeps its place, and what it can meet: walls and
        furniture that stand on the floor, legs where it can roll underneath, the goal's net. The furniture touches the ball and
        nothing else (contype 2): as ever the robot finds its way round it."""
        G = mujoco.mjtGeom
        there = self.solid or os.environ.get("QUARK_SOLID") == "1"  # (``_add_house`` has built it, for both)
        house = None if there else spec.worldbody.add_body(name="house")

        def solid(name, x0, x1, y0, y1, h):
            g = house.add_geom(name=f"house_{name}", type=G.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, h / 2], pos=[(x0 + x1) / 2, (y0 + y1) / 2, h / 2])
            g.contype, g.conaffinity = 2, 0
            return g

        def leg(name, x, y, r):
            g = house.add_geom(name=f"house_{name}", type=G.mjGEOM_CYLINDER, size=[r, 0.2, 0], pos=[x, y, 0.2])
            g.contype, g.conaffinity = 2, 0

        for i, o in enumerate([] if there else furniture()):
            if not o.solid:
                continue
            x, y = o.pos
            if o.kind == "coffee_table":
                for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                    leg(f"coffee_leg{k}", x + sx * (o.box[0] - 0.05), y + sy * (o.box[1] - 0.05), 0.018)
            elif o.kind == "chair":
                for k in range(4):
                    a = math.pi / 4 + k * math.pi / 2
                    leg(f"chair{i}_leg{k}", x + 0.21 * math.cos(a), y + 0.21 * math.sin(a), 0.018)
            elif o.kind == "table_leg":
                leg(f"table_leg{i}", x, y, o.radius)
            elif o.box:
                solid(f"{o.kind}{i}", x - o.box[0], x + o.box[0], y - o.box[1], y + o.box[1], 0.5)
        if self.goal is not None and not there:
            for i, (x0, x1, y0, y1) in enumerate(goal_net(self.goal)):
                net = solid(f"goal{i}", x0, x1, y0, y1, GOAL_H)
                net.priority, net.solref = 3, [0.04, 1.0]  # a net: it stops the ball rather than send it back
        bx, by = self.ball
        bz = BALL_R + (RUG_THICK if self.rug and _in(RUG, bx, by) else 0.0)
        b = spec.worldbody.add_body(name="ball", pos=[bx, by, bz])
        b.add_freejoint(name="ball")
        g = b.add_geom(name="ball", type=G.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_KG)
        g.contype, g.conaffinity, g.condim, g.priority = 1, 19, 6, 2
        g.friction, g.solref = [0.5, 0.004, 0.002], [0.02, 0.5]
        for key in spec.keys:  # the robot's named poses, with the ball where it lies
            key.qpos = np.concatenate([np.asarray(key.qpos), [bx, by, bz, 1.0, 0.0, 0.0, 0.0]])

    def attach(self, m: mujoco.MjModel, seed: int = 0) -> "HouseFloor":
        return HouseFloor(m, self, seed)


def goal_net(at) -> list[tuple]:
    """The goal's back and two sides as boxes on the floor: x0, x1, y0, y1. It is open to the west."""
    (x, y), (hx, hy) = at, GOAL_HALF
    return [(x + hx - NET, x + hx, y - hy, y + hy), (x - hx, x + hx, y - hy, y - hy + NET), (x - hx, x + hx, y + hy - NET, y + hy)]


def in_goal(at, p) -> bool:
    """Is the whole of the ball over the line, between the posts?"""
    (x, y), (hx, hy) = at, GOAL_HALF
    return x - hx + BALL_R < p[0] < x + hx and abs(p[1] - y) < hy


@functools.lru_cache(maxsize=256)
def _toys(floor: Floor, seed: int) -> tuple:
    rng = np.random.default_rng(7919 * seed + 13)
    out: list[Toy] = []

    def make(kind, x, y):
        spec = TOY_KINDS[kind]
        size = spec["size"]
        color = spec["colors"][int(rng.integers(len(spec["colors"])))]
        yaw = float(rng.uniform(-math.pi, math.pi))
        if spec["shape"] == "box":
            height, radius = 2 * size[2], math.hypot(size[0], size[1])
        elif spec["shape"] == "sphere":
            height, radius = 2 * size[0], size[0]
        else:
            height, radius = 2 * size[0], size[0] + size[1]
        return Toy(kind, float(x), float(y), yaw, tuple(size), height, radius, color, RUG_THICK if floor.rug and _in(RUG, x, y) else 0.0)

    def free(x, y, r) -> bool:
        if not _in(ROOM, x, y, -0.12) or _in(STAIRS_DOWN, x, y, 0.1):
            return False
        if any(o.gap((x, y)) < r + 0.08 for o in _SOLID):
            return False
        if floor.rug and _rect_edge_distance(RUG, x, y) < r + 0.06:  # wholly on the rug or wholly off it
            return False
        if floor.threshold and _threshold_distance(x, y) < r + 0.08:
            return False
        if any(math.hypot(x - cx, y - cy) < cr + r for cx, cy, cr in floor.keep_clear):
            return False
        if floor.ball is not None and math.hypot(x - floor.ball[0], y - floor.ball[1]) < 0.3 + r:
            return False
        if floor.goal is not None and _in((floor.goal[0] - 0.9, floor.goal[0] + 0.2, floor.goal[1] - 0.35, floor.goal[1] + 0.35), x, y, r):
            return False
        return all(math.hypot(x - t.x, y - t.y) > r + t.radius + 0.06 for t in out)

    for kind, x, y in floor.put:
        out.append(make(kind, x, y))
    kinds = list(TOY_KINDS)
    for count, area in floor.scatter:
        placed = tries = 0
        while placed < count and tries < 4000:
            tries += 1
            kind = kinds[int(rng.integers(len(kinds)))]
            x, y = rng.uniform(area[0], area[1]), rng.uniform(area[2], area[3])
            toy = make(kind, x, y)
            if free(x, y, toy.radius):
                out.append(toy)
                placed += 1
    return tuple(out)


class HouseFloor:
    """The floor in a compiled model, kept as the robot moves over it (what ``hardware.LumpField`` is to a lawn).

    ``follow`` gives the plane the grip of what is under the robot (tile in the kitchen, hardwood elsewhere);
    ``clear_spot`` finds where a robot may be set down; ``lift`` is how much higher the ground is there (the rug)."""

    def __init__(self, m: mujoco.MjModel, floor: Floor, seed: int = 0):
        self.m, self.floor = m, floor
        self.toys = floor.toys(seed)
        name = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.plane = name("floor")
        self.toy_geoms = {name(f"toy{k}"): k for k in range(len(self.toys))}
        # the build sheet's ``apply`` gives everything on the floor one grip and softness: put each piece's own back
        for n, surface in (("house_rug", "rug"), ("house_threshold", "hardwood")):
            g = name(n)
            if g >= 0:
                m.geom_friction[g, 0], m.geom_solref[g, 0] = SURFACES[surface]
        for g in self.toy_geoms:
            m.geom_friction[g, 0], m.geom_solref[g, 0] = 0.6, 0.02
        m.opt.gravity[:] = [0.0, 0.0, -9.81]
        self.surface = ""
        self.follow(0.0, 0.0)

    def set_down(self, x: float, y: float) -> None:
        self.follow(x, y)

    def follow(self, x: float, y: float) -> None:
        surface = "tile" if _in(KITCHEN, x, y) else "hardwood"
        if surface != self.surface:
            self.surface = surface
            self.m.geom_friction[self.plane, 0], self.m.geom_solref[self.plane, 0] = SURFACES[surface]

    def lift(self, x: float, y: float) -> float:
        return RUG_THICK if self.floor.rug and _in(RUG, x, y) else 0.0

    def clear(self, x: float, y: float, foot: float = 0.17) -> bool:
        """May a robot be set down here? Its feet reach about 12 cm from its middle; ``foot`` adds a margin."""
        if not _in(ROOM, x, y, -0.2) or _in(STAIRS_DOWN, x, y, 0.4):
            return False
        if self.floor.rug and _rect_edge_distance(RUG, x, y) < foot:
            return False
        if self.floor.threshold and _threshold_distance(x, y) < foot:
            return False
        if any(math.hypot(x - t.x, y - t.y) < t.radius + foot for t in self.toys):
            return False
        return all(o.gap((x, y)) > 0.2 for o in _SOLID)

    def clear_spot(self, x: float, y: float) -> tuple[float, float]:
        """The nearest spot to (x, y) where the robot can be set down without a toy or a lip under a foot."""
        if self.clear(x, y):
            return x, y
        for r in np.arange(0.06, 2.5, 0.06):
            for a in np.linspace(0.0, 2 * math.pi, max(8, int(2 * math.pi * r / 0.08)), endpoint=False):
                px, py = x + r * math.cos(a), y + r * math.sin(a)
                if self.clear(px, py):
                    return float(px), float(py)
        return x, y


# ------------------------------------------------------------------------------------------- the house as a place

class House:
    """The house for one scene: where its toys lie, how light it is, and the questions the senses ask of it."""

    def __init__(self, floor: Floor | None = None, seed: int = 0):
        self.floor = floor or Floor()
        self.toys = list(self.floor.toys(seed))
        self.room, self.rug, self.kitchen, self.stairs_down = ROOM, RUG, KITCHEN, STAIRS_DOWN
        self.safe_spot = (TOP_OF_STAIRS[0], TOP_OF_STAIRS[1] - 0.5, -math.pi / 2)  # where it is put back after the stairs: x, y, yaw

    def in_stairs(self, p) -> bool:
        return _in(STAIRS_DOWN, float(p[0]), float(p[1]))

    def stairs_distance(self, p) -> float:
        """Distance to the open edge of the stairs going down (0 inside them)."""
        s = STAIRS_DOWN
        return math.hypot(max(s[0] - p[0], 0.0, p[0] - s[1]), max(s[2] - p[1], 0.0, p[1] - s[3]))

    def at_top_of_stairs(self, p) -> bool:
        """Lying where someone starting down the stairs would tread on it."""
        return self.stairs_distance(p) < 0.45 and STAIRS_DOWN[0] - 0.1 <= p[0] <= STAIRS_DOWN[1] + 0.1

    def edge_ahead(self, p, direction: float, reach: float = CLIFF_REACH) -> float | None:
        """What a downward distance sensor pointing along ``direction`` would report: how far ahead the floor drops
        away, if it does within ``reach`` metres."""
        c, s = math.cos(direction), math.sin(direction)
        for r in np.linspace(0.0, reach, 8):
            if _in(STAIRS_DOWN, p[0] + r * c, p[1] + r * s):
                return float(r)
        return None

    def in_the_way(self, p, yaw: float) -> str:
        """What on the floor is right in front of its feet, in words ("" if nothing it knows of)."""
        x, y = float(p[0]) + 0.2 * math.cos(yaw), float(p[1]) + 0.2 * math.sin(yaw)
        if self.floor.threshold and _threshold_distance(x, y) < 0.3:
            return "The wooden strip across the kitchen doorway is right in front of your feet."
        if self.floor.rug and _rect_edge_distance(RUG, x, y) < 0.2:
            return "The edge of the rug is right at your feet."
        if any(math.hypot(x - t.x, y - t.y) < t.radius + 0.2 for t in self.toys):
            return "There is a toy on the floor right at your feet."
        return ""

    def area(self, p) -> str:
        x, y = float(p[0]), float(p[1])
        if _in(KITCHEN, x, y):
            return "in the kitchen, on tile"
        if self.stairs_distance(p) < 0.9:
            return "in the hall, at the top of the stairs going down"
        if y > 1.6:
            return "in the hall"
        if self.floor.rug and _in(RUG, x, y):
            return "in the living room, on the rug"
        return "in the living room"

    def where(self, p) -> str:
        """Where something lying on the floor is, in words."""
        x, y = float(p[0]), float(p[1])
        if self.at_top_of_stairs(p):
            return "right at the top of the stairs going down"
        named = [(o.gap(p), o.name) for o in furniture() if o.name and o.kind not in ("stairs_down", "rug", "kitchen")]
        gap, name = min(named)
        if gap < 0.8:
            return f"by {name}"
        if _in(KITCHEN, x, y):
            return "on the kitchen floor"
        if self.floor.rug and _in(RUG, x, y):
            return "on the rug"
        return "on the floor"


def furnish(world, floor: Floor | None = None, light: float = 1.0) -> House:
    """Make ``world`` the house: its walls, furniture and places, this scene's toys (the same ones the body walks on,
    for the same seed), and how light it is."""
    house = House(floor, seed=getattr(world, "seed", 0))
    world.house = house
    world.light = light
    world.size = 7.0
    for o in furniture():
        world.add(o)
    if house.floor.goal is not None:
        (x, y), (hx, hy) = house.floor.goal, GOAL_HALF
        world.add(_box("goal", x - hx, x + hx, y - hy, y + hy, name="the little goal", stop=0.45))
    if house.floor.ball is not None:
        world.add(Ball(house.floor.ball, radius=BALL_R, height=BALL_R, real=True))
    return house
