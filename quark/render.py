"""Pictures of the park (or the house): the duck from the physics, people and scenery from the world, as video.

The physics runs on the training model (duck and floor only). For pictures, the same duck is put
into a second MuJoCo scene with a park around it; people are simple jointed figures moved from
``world.py`` every frame. Two cameras: one that follows the action, one in the duck's head.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from duck import model as duck_model
from PIL import Image, ImageDraw, ImageFont

from .world import World

W, H, FPS = 1280, 720, 25
POV_W, POV_H = 352, 198

_FONTS = {
    "serif": ["/System/Library/Fonts/Supplemental/Georgia.ttf", "/System/Library/Fonts/Supplemental/Times New Roman.ttf"],
    "serif_i": ["/System/Library/Fonts/Supplemental/Georgia Italic.ttf"],
    "sans": ["/System/Library/Fonts/Avenir Next.ttc", "/System/Library/Fonts/Helvetica.ttc"],
}


def font(kind: str, size: int):
    for path in _FONTS[kind]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _quat_z(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class Scene:
    """The picture scene for one world (its people and scenery are fixed when it is built)."""

    def __init__(self, world: World, seed: int = 0):
        G = mujoco.mjtGeom
        spec = mujoco.MjSpec.from_file(str(duck_model.build_scene_xml("flat_terrain_backlash")))
        spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
        spec.visual.quality.shadowsize = 4096
        spec.visual.map.znear = 0.002
        spec.visual.headlight.ambient = [0.42, 0.42, 0.40]
        spec.visual.headlight.diffuse = [0.35, 0.35, 0.33]
        spec.visual.rgba.haze = [0.80, 0.88, 0.94, 1.0]
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.62, 0.78, 0.93], rgb2=[0.93, 0.95, 0.92], width=512, height=3072)
        spec.add_texture(name="grass", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.44, 0.62, 0.33], rgb2=[0.47, 0.65, 0.35], width=512, height=512)
        grass = spec.add_material(name="grass", texrepeat=[6, 6], reflectance=0.0)
        grass.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grass"
        floor = next(g for g in spec.geoms if g.name == "floor")
        floor.material = "grass"
        floor.size = [40, 40, 0.01]
        wb = spec.worldbody
        wb.add_light(pos=[4, -6, 9], dir=[-0.35, 0.5, -0.8], diffuse=[0.85, 0.82, 0.74], specular=[0.1, 0.1, 0.1], castshadow=True,
                     type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

        def geom(body, **kw):
            kw.setdefault("contype", 0)
            kw.setdefault("conaffinity", 0)
            return body.add_geom(**kw)

        rng = np.random.default_rng(seed)
        house = getattr(world, "house", None)
        if house is not None:  # indoors: the house instead of the park (see _home)
            self._home(spec, wb, geom, world, floor)
        # a path through the park and scenery
        if house is None:
            geom(wb, type=G.mjGEOM_BOX, size=[20, 0.8, 0.004], pos=[0, -2.6, 0.004], rgba=[0.84, 0.78, 0.64, 1])
        for k, o in enumerate(world.obstacles if house is None else ()):
            x, y = o.pos
            if o.kind == "tree":
                h = 2.2 + rng.uniform(0, 1.0)
                geom(wb, type=G.mjGEOM_CYLINDER, size=[0.13, h / 2, 0], pos=[x, y, h / 2], rgba=[0.45, 0.33, 0.24, 1])
                for j in range(3):
                    r = 0.95 - 0.18 * j + rng.uniform(-0.05, 0.1)
                    geom(wb, type=G.mjGEOM_ELLIPSOID, size=[r, r, r * 0.8], pos=[x + rng.uniform(-0.2, 0.2), y + rng.uniform(-0.2, 0.2), h + 0.3 + 0.55 * j],
                         rgba=[0.26 + 0.05 * j, 0.50 + 0.05 * j, 0.27, 1])
            elif o.kind == "bench":
                yaw = o.size[0] if o.size else 0.0
                b = wb.add_body(name=f"bench{k}", pos=[x, y, 0], quat=_quat_z(yaw))
                wood = [0.55, 0.38, 0.24, 1]
                geom(b, type=G.mjGEOM_BOX, size=[0.75, 0.2, 0.025], pos=[0, 0, 0.42], rgba=wood)
                geom(b, type=G.mjGEOM_BOX, size=[0.75, 0.025, 0.2], pos=[0, 0.2, 0.68], rgba=wood)
                for sx in (-0.65, 0.65):
                    geom(b, type=G.mjGEOM_BOX, size=[0.03, 0.2, 0.21], pos=[sx, 0, 0.21], rgba=[0.25, 0.25, 0.27, 1])
            elif o.kind == "pond":
                geom(wb, type=G.mjGEOM_CYLINDER, size=[o.radius, 0.004, 0], pos=[x, y, 0.006], rgba=[0.36, 0.60, 0.78, 1])
                geom(wb, type=G.mjGEOM_CYLINDER, size=[o.radius + 0.12, 0.003, 0], pos=[x, y, 0.004], rgba=[0.60, 0.58, 0.50, 1])
            elif o.kind == "lamp":
                geom(wb, type=G.mjGEOM_CYLINDER, size=[0.04, 1.4, 0], pos=[x, y, 1.4], rgba=[0.2, 0.22, 0.24, 1])
                geom(wb, type=G.mjGEOM_SPHERE, size=[0.14, 0, 0], pos=[x, y, 2.9], rgba=[0.98, 0.95, 0.80, 1])
        # a few flowers and bushes for depth (no collisions, not in the world model)
        for _ in range(40 if house is None else 0):
            x, y = rng.uniform(-12, 12, 2)
            if abs(y + 2.6) < 1.1 or math.hypot(x, y) < 1.0:
                continue
            col = [[0.95, 0.85, 0.3, 1], [0.93, 0.5, 0.55, 1], [0.95, 0.95, 0.95, 1]][int(rng.integers(3))]
            geom(wb, type=G.mjGEOM_SPHERE, size=[0.035, 0, 0], pos=[x, y, 0.05], rgba=col)
        # people: a torso body (with head and arms) and two legs, all mocap
        self.people = []
        for p in world.people:
            s = p.height / 1.65
            shirt = list(p.color) + [1]
            skin = [0.93, 0.78, 0.66, 1] if hash(p.id) % 2 else [0.62, 0.44, 0.33, 1]
            trousers = [0.25, 0.3, 0.42, 1]
            hip, leg = 0.82 * s, 0.82 * s
            torso = wb.add_body(name=f"{p.id}_torso", mocap=True, pos=[p.pos[0], p.pos[1], 0])
            geom(torso, type=G.mjGEOM_CAPSULE, size=[0.15 * s, 0, 0], fromto=[0, 0, hip + 0.06 * s, 0, 0, hip + 0.44 * s], rgba=shirt)
            geom(torso, type=G.mjGEOM_SPHERE, size=[0.115 * s, 0, 0], pos=[0, 0, hip + 0.74 * s], rgba=skin)
            geom(torso, type=G.mjGEOM_ELLIPSOID, size=[0.118 * s, 0.118 * s, 0.07 * s], pos=[-0.01 * s, 0, hip + 0.80 * s], rgba=[0.2, 0.15, 0.12, 1])
            for side in (-1, 1):  # arms, and eyes so that facing is readable
                geom(torso, type=G.mjGEOM_CAPSULE, size=[0.05 * s, 0, 0], fromto=[0, side * 0.2 * s, hip + 0.44 * s, 0.04 * s, side * 0.22 * s, hip + 0.10 * s], rgba=shirt)
                geom(torso, type=G.mjGEOM_SPHERE, size=[0.05 * s, 0, 0], pos=[0.05 * s, side * 0.22 * s, hip + 0.04 * s], rgba=skin)
                geom(torso, type=G.mjGEOM_SPHERE, size=[0.018 * s, 0, 0], pos=[0.105 * s, side * 0.04 * s, hip + 0.76 * s], rgba=[0.1, 0.1, 0.1, 1])
            legs = []
            for side in (-1, 1):
                b = wb.add_body(name=f"{p.id}_leg{side}", mocap=True, pos=[p.pos[0], p.pos[1], hip])
                geom(b, type=G.mjGEOM_CAPSULE, size=[0.075 * s, 0, 0], fromto=[0, 0, 0, 0, 0, -leg + 0.08 * s], rgba=trousers)
                geom(b, type=G.mjGEOM_BOX, size=[0.09 * s, 0.045 * s, 0.03 * s], pos=[0.04 * s, 0, -leg + 0.03 * s], rgba=[0.15, 0.15, 0.17, 1])
                legs.append((f"{p.id}_leg{side}", side))
            self.people.append(dict(p=p, torso=f"{p.id}_torso", legs=legs, hip=hip, s=s))
        self.ball = None
        if world.ball is not None:
            b = wb.add_body(name="ball", mocap=True, pos=[world.ball.pos[0], world.ball.pos[1], world.ball.radius])
            geom(b, type=G.mjGEOM_SPHERE, size=[world.ball.radius, 0, 0], rgba=[0.92, 0.32, 0.22, 1])
            geom(b, type=G.mjGEOM_CYLINDER, size=[world.ball.radius * 1.01, 0.012, 0], rgba=[0.98, 0.96, 0.9, 1])  # a stripe, so rolling shows
            self.ball = "ball"
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.world = world
        m = self.model
        self._mocap = {name: m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)]
                       for name in [x["torso"] for x in self.people] + [l[0] for x in self.people for l in x["legs"]] + ([self.ball] if self.ball else [])}
        self.renderer = mujoco.Renderer(m, H, W)
        self.pov = mujoco.Renderer(m, POV_H, POV_W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam_pov = mujoco.MjvCamera()
        self.cam_pov.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._look = None
        self._dist = 3.0
        self._az = 120.0
        self.nq = len(self.data.qpos)

    @staticmethod
    def _home(spec, wb, geom, world, floor) -> None:
        """The house (quark/house.py) in the park's plain style: hardwood with a tiled kitchen behind a door strip, a rug,
        furniture as boxes, the stairs going up as steps and the stairs going down as a dark well with a banister, the
        charging dock, the front door, and this scene's toys where they lie."""
        from . import house as H

        G = mujoco.mjtGeom
        light = float(getattr(world, "light", 1.0))
        dim = 0.3 + 0.7 * light
        spec.visual.headlight.ambient = [0.46 * dim, 0.45 * dim, 0.43 * dim]
        spec.visual.headlight.diffuse = [0.36 * dim, 0.35 * dim, 0.33 * dim]
        spec.visual.rgba.haze = [0.90 * dim, 0.88 * dim, 0.84 * dim, 1.0]
        sky = next(t for t in spec.textures if t.name == "sky")
        sky.rgb1, sky.rgb2 = [0.80 * dim, 0.79 * dim, 0.77 * dim], [0.93 * dim, 0.91 * dim, 0.87 * dim]
        spec.add_texture(name="wood", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.66, 0.52, 0.37], rgb2=[0.63, 0.49, 0.35], width=512, height=512)
        wood = spec.add_material(name="wood", texrepeat=[80, 80], reflectance=0.0)
        wood.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "wood"
        floor.material = "wood"
        spec.add_texture(name="tile", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.90, 0.91, 0.90], rgb2=[0.80, 0.83, 0.84], width=256, height=256)
        tile = spec.add_material(name="tile", texrepeat=[3, 7], reflectance=0.08)
        tile.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tile"

        def box(x0, x1, y0, y1, z0, z1, rgba, **kw):
            return geom(wb, type=G.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2], pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
                        rgba=list(rgba) + [1], **kw)

        k = H.KITCHEN
        box(k[0], k[1], k[2], k[3], 0.0, 0.002, (0.84, 0.88, 0.90))
        for i in range(1, 6):  # tile joints
            box(k[0] + i * 0.3 - 0.004, k[0] + i * 0.3 + 0.004, k[2], k[3], 0.0, 0.0025, (0.70, 0.74, 0.76))
        for j in range(1, 13):
            box(k[0], k[1], k[2] + j * 0.3 - 0.004, k[2] + j * 0.3 + 0.004, 0.0, 0.0025, (0.70, 0.74, 0.76))
        t = H.THRESHOLD
        box(t["x"] - t["half_width"], t["x"] + t["half_width"], t["y0"], t["y1"], 0.0, t["height"], (0.42, 0.28, 0.17))
        if world.house.floor.rug:
            r = H.RUG
            box(r[0], r[1], r[2], r[3], 0.0, H.RUG_THICK, (0.62, 0.22, 0.24))
            box(r[0] + 0.12, r[1] - 0.12, r[2] + 0.12, r[3] - 0.12, 0.0, H.RUG_THICK + 0.001, (0.80, 0.68, 0.52))
            box(r[0] + 0.3, r[1] - 0.3, r[2] + 0.3, r[3] - 0.3, 0.0, H.RUG_THICK + 0.002, (0.62, 0.22, 0.24))
        s = H.STAIRS_DOWN  # a dark well, each step down darker, with rails either side
        for i in range(5):
            y0 = s[2] + i * (s[3] - s[2]) / 5
            box(s[0], s[1], y0, y0 + (s[3] - s[2]) / 5 - 0.02, 0.0, 0.003, [0.30 - 0.055 * i] * 3)
        box(s[0], s[1], s[2] - 0.05, s[2], 0.0, 0.004, (0.95, 0.75, 0.15))  # the edge, marked
        u = H.STAIRS_UP  # steps going up to the north wall
        for i in range(5):
            y0 = u[2] + i * (u[3] - u[2]) / 5
            box(u[0], u[1], y0, u[3], 0.17 * i, 0.17 * (i + 1), (0.66, 0.50, 0.34) if i % 2 else (0.70, 0.54, 0.37))
        for o in world.obstacles:
            x, y = o.pos
            hx, hy = o.box if o.box else (o.radius, o.radius)
            if o.kind == "wall":
                box(x - hx, x + hx, y - hy, y + hy, 0.0, 0.32, (0.93, 0.91, 0.87))
            elif o.kind == "banister":
                box(x - hx, x + hx, y - hy, y + hy, 0.78, 0.84, (0.40, 0.27, 0.17))
                for yy in np.linspace(y - hy + 0.03, y + hy - 0.03, 6):
                    geom(wb, type=G.mjGEOM_CYLINDER, size=[0.015, 0.39, 0], pos=[x, yy, 0.39], rgba=[0.40, 0.27, 0.17, 1])
            elif o.kind == "sofa":
                box(x - hx, x + hx, y - hy, y + hy, 0.0, 0.38, (0.33, 0.44, 0.60))
                box(x - hx, x + hx, y - hy, y - hy + 0.22, 0.38, 0.80, (0.30, 0.40, 0.56))
                for sx in (-1, 1):
                    box(x + sx * hx - (0.16 if sx > 0 else 0.0), x + sx * hx + (0.16 if sx < 0 else 0.0), y - hy, y + hy, 0.38, 0.58, (0.30, 0.40, 0.56))
            elif o.kind == "coffee_table":
                box(x - hx, x + hx, y - hy, y + hy, 0.36, 0.40, (0.50, 0.35, 0.22))
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        geom(wb, type=G.mjGEOM_CYLINDER, size=[0.02, 0.18, 0], pos=[x + sx * (hx - 0.05), y + sy * (hy - 0.05), 0.18], rgba=[0.3, 0.22, 0.15, 1])
            elif o.kind == "bookshelf":
                box(x - hx, x + hx, y - hy, y + hy, 0.0, 1.25, (0.52, 0.37, 0.24))
                cols = [(0.75, 0.25, 0.22), (0.25, 0.45, 0.65), (0.85, 0.75, 0.35), (0.30, 0.55, 0.40)]
                for row in range(3):
                    for j, xx in enumerate(np.arange(x - hx + 0.06, x + hx - 0.06, 0.07)):
                        box(xx, xx + 0.055, y - hy - 0.005, y - hy + 0.02, 0.12 + 0.4 * row, 0.36 + 0.4 * row, cols[(j + row) % 4])
            elif o.kind == "toy_box":
                box(x - hx, x + hx, y - hy, y + hy, 0.0, 0.34, (0.92, 0.70, 0.18))
            elif o.kind == "counter":
                box(x - hx, x + hx, y - hy, y + hy, 0.0, 0.86, (0.86, 0.86, 0.83))
                box(x - hx, x + hx, y - hy - 0.02, y + hy, 0.86, 0.90, (0.25, 0.26, 0.28))
            elif o.kind == "table_leg":
                geom(wb, type=G.mjGEOM_CYLINDER, size=[0.03, 0.36, 0], pos=[x, y, 0.36], rgba=[0.45, 0.32, 0.20, 1])
            elif o.kind == "dining_table":
                box(x - 0.6, x + 0.6, y - 0.45, y + 0.45, 0.72, 0.76, (0.56, 0.40, 0.25))
            elif o.kind == "chair":
                box(x - 0.2, x + 0.2, y - 0.2, y + 0.2, 0.42, 0.45, (0.56, 0.40, 0.25))
                away = 1.0 if y > H.DINING_TABLE[1] else -1.0
                box(x - 0.2, x + 0.2, y + away * 0.2 - 0.02, y + away * 0.2 + 0.02, 0.45, 0.88, (0.56, 0.40, 0.25))
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        geom(wb, type=G.mjGEOM_CYLINDER, size=[0.018, 0.21, 0], pos=[x + sx * 0.17, y + sy * 0.17, 0.21], rgba=[0.45, 0.32, 0.20, 1])
            elif o.kind == "dock":
                box(x - 0.16, x + 0.16, y - 0.14, y + 0.14, 0.0, 0.012, (0.22, 0.24, 0.27))
                box(x - 0.24, x - 0.19, y - 0.12, y + 0.12, 0.0, 0.16, (0.22, 0.24, 0.27))
                geom(wb, type=G.mjGEOM_SPHERE, size=[0.016, 0, 0], pos=[x - 0.185, y, 0.13], rgba=[0.3, 0.95, 0.45, 1])
            elif o.kind == "front_door":
                box(H.ROOM[0] - 0.02, H.ROOM[0] + 0.03, y - 0.45, y + 0.45, 0.0, 1.05, (0.45, 0.25, 0.18))
                geom(wb, type=G.mjGEOM_SPHERE, size=[0.03, 0, 0], pos=[H.ROOM[0] + 0.05, y - 0.33, 0.95], rgba=[0.85, 0.75, 0.35, 1])
        for toy in world.house.toys:
            rgba = list(toy.color) + [1]
            cz, sz = math.cos(toy.yaw / 2), math.sin(toy.yaw / 2)
            if toy.shape == "box":
                geom(wb, type=G.mjGEOM_BOX, size=list(toy.size), pos=[toy.x, toy.y, toy.lift + toy.size[2]], quat=[cz, 0, 0, sz], rgba=rgba)
            elif toy.shape == "sphere":
                geom(wb, type=G.mjGEOM_SPHERE, size=[toy.size[0], 0, 0], pos=[toy.x, toy.y, toy.lift + toy.size[0]], rgba=rgba)
            else:
                c45 = math.sqrt(0.5)
                geom(wb, type=G.mjGEOM_CAPSULE, size=[toy.size[0], toy.size[1], 0], pos=[toy.x, toy.y, toy.lift + toy.size[0]],
                     quat=[cz * c45, -sz * c45, cz * c45, sz * c45], rgba=rgba)
        for th in getattr(world, "things", ()):
            geom(wb, type=G.mjGEOM_BOX, size=[0.075, 0.03, 0.025], pos=[th.pos[0], th.pos[1], 0.025], quat=[0.92, 0, 0, 0.38], rgba=list(th.color) + [1])
        wb.add_light(pos=[0, 0, 2.6], dir=[0.0, 0.0, -1.0], diffuse=[0.35 * dim, 0.33 * dim, 0.28 * dim], specular=[0.05, 0.05, 0.05], castshadow=False)

    def update(self, body_state) -> None:
        d, w = self.data, self.world
        d.qpos[: len(body_state.qpos)] = body_state.qpos
        for x in self.people:
            p = x["p"]
            pos = p.pos if not (p.gone or getattr(p, "unseen", False)) else np.array([1000.0, 1000.0])
            q = _quat_z(p.heading)
            d.mocap_pos[self._mocap[x["torso"]]] = [pos[0], pos[1], 0.0]
            d.mocap_quat[self._mocap[x["torso"]]] = q
            swing = 0.45 * math.sin(p.phase) if p.moving else 0.0
            for name, side in x["legs"]:
                off = np.array([-math.sin(p.heading), math.cos(p.heading)]) * side * 0.085 * x["s"]
                d.mocap_pos[self._mocap[name]] = [pos[0] + off[0], pos[1] + off[1], x["hip"]]
                a = swing * side
                d.mocap_quat[self._mocap[name]] = _quat_mul(q, np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]))
        if self.ball:
            b = w.ball
            d.mocap_pos[self._mocap[self.ball]] = [b.pos[0], b.pos[1], b.height]
        mujoco.mj_forward(self.model, d)

    def frame(self, body_state, focus_xy=None) -> tuple[np.ndarray, np.ndarray]:
        """(main view, duck's-eye view) as RGB arrays."""
        self.update(body_state)
        duck = body_state.pos.copy()
        target = np.array([duck[0], duck[1], 0.35])
        sep = 0.0
        if focus_xy is not None:
            f = np.array([focus_xy[0], focus_xy[1], 0.9])
            sep = float(np.hypot(*(f[:2] - duck[:2])))
            if sep < 6.0:
                target = 0.6 * target + 0.4 * f
        dist = float(np.clip(1.9 + 1.0 * sep, 2.0, 7.0))
        # shoot across the line between the duck and whoever it is with, so neither hides the other;
        # of the two sides, stay on the one the camera is already nearer to
        az = self._az
        if focus_xy is not None and 0.3 < sep < 6.0:
            line = math.degrees(math.atan2(focus_xy[1] - duck[1], focus_xy[0] - duck[0]))
            cands = [line + 90.0 + 20.0, line - 90.0 - 20.0]

            def cost(c):
                # prefer the side the camera is already on, unless a bench or tree would stand in the way there
                turn = abs((c - self._az + 180.0) % 360.0 - 180.0) / 180.0
                cam = target[:2] - dist * np.array([math.cos(math.radians(c)), math.sin(math.radians(c))])
                blocked = 0.0
                for o in self.world.obstacles:
                    if o.kind in ("bench", "tree", "sofa", "bookshelf", "counter", "dining_table", "stairs_up"):
                        seg = target[:2] - cam
                        u = float(np.clip((o.pos - cam) @ seg / (seg @ seg + 1e-9), 0.0, 1.0))
                        if float(np.hypot(*(cam + u * seg - o.pos))) < o.radius + 0.5:
                            blocked = 1.5
                return turn + blocked

            az = min(cands, key=cost)
        if self._look is None:
            self._look, self._dist, self._az = target, dist, az
        a = 0.04
        self._look = (1 - a) * self._look + a * target
        self._dist = (1 - a) * self._dist + a * dist
        self._az += 0.03 * ((az - self._az + 180.0) % 360.0 - 180.0)
        self.cam.lookat[:] = self._look
        self.cam.distance = self._dist
        self.cam.azimuth = self._az
        self.cam.elevation = -11.0
        self.renderer.update_scene(self.data, self.cam)
        main = self.renderer.render().copy()
        hd, hp = body_state.head_dir, body_state.head_pos
        self.cam_pov.lookat[:] = hp + hd * 0.6 + np.array([0, 0, 0.03])
        self.cam_pov.distance = 0.52
        self.cam_pov.azimuth = math.degrees(math.atan2(hd[1], hd[0]))
        self.cam_pov.elevation = math.degrees(math.asin(float(np.clip(hd[2], -1, 1))))
        self.pov.update_scene(self.data, self.cam_pov)
        return main, self.pov.render().copy()


def _wrap(draw, text, fnt, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=fnt) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


class Film:
    """Collects frames with captions and writes an MP4 with the speech as its soundtrack."""

    def __init__(self, path: str | Path, title: str = "", subtitle: str = ""):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.title, self.subtitle = title, subtitle
        self.audio: list[tuple[str, float, float]] = []  # (file, start seconds, gain)
        self.n = 0
        self._raw = self.path.with_suffix(".raw.mp4")
        self._ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", str(self._raw)], stdin=subprocess.PIPE)
        self._f = {k: font(*v) for k, v in dict(cap=("sans", 30), who=("sans", 22), hud=("sans", 20), title=("serif", 54), sub=("serif_i", 28),
                                                small=("sans", 17)).items()}
        self.poster = None

    def add_audio(self, file: str, t: float, gain: float = 1.0) -> None:
        self.audio.append((str(file), t, gain))

    def add(self, main: np.ndarray, pov: np.ndarray | None, captions: list[tuple[str, str, tuple]], hud: str = "", t: float = 0.0,
            thought: str = "") -> None:
        """captions: (speaker label, text, colour) currently being said; hud: one line about what Quark is doing."""
        img = Image.fromarray(main)
        d = ImageDraw.Draw(img, "RGBA")
        if pov is not None:
            x0, y0 = W - POV_W - 28, 28
            d.rectangle([x0 - 4, y0 - 4, x0 + POV_W + 4, y0 + POV_H + 4], fill=(250, 246, 235, 255))
            img.paste(Image.fromarray(pov), (x0, y0))
            d.text((x0, y0 + POV_H + 8), "what Quark sees", font=self._f["small"], fill=(250, 246, 235, 230))
        if hud:
            tw = d.textlength(hud, font=self._f["hud"])
            d.rounded_rectangle([24, 24, 24 + tw + 28, 24 + 38], radius=19, fill=(28, 30, 28, 150))
            d.text((38, 31), hud, font=self._f["hud"], fill=(250, 246, 235, 255))
        if thought:
            d.text((38, 70), thought, font=self._f["small"], fill=(250, 246, 235, 220))
        y = H - 36
        for who, text, col in reversed(captions[-2:]):
            lines = _wrap(d, text, self._f["cap"], W - 260)
            bh = 40 * len(lines) + 34
            y -= bh
            d.rounded_rectangle([110, y, W - 110, y + bh - 8], radius=14, fill=(24, 26, 24, 170))
            d.text((132, y + 8), who.upper(), font=self._f["who"], fill=tuple(int(255 * c) for c in col) + (255,))
            for i, ln in enumerate(lines):
                d.text((132, y + 32 + 40 * i - 4), ln, font=self._f["cap"], fill=(252, 250, 244, 255))
            y -= 6
        if t < 2.6 and self.title:  # title card fading out over the first seconds
            alpha = int(255 * min(1.0, max(0.0, (2.6 - t) / 0.6)))
            d.rectangle([0, 0, W, H], fill=(246, 240, 226, int(alpha * 0.86)))
            tw = d.textlength(self.title, font=self._f["title"])
            d.text(((W - tw) / 2, H / 2 - 62), self.title, font=self._f["title"], fill=(40, 36, 30, alpha))
            if self.subtitle:
                sw = d.textlength(self.subtitle, font=self._f["sub"])
                d.text(((W - sw) / 2, H / 2 + 14), self.subtitle, font=self._f["sub"], fill=(90, 80, 66, alpha))
        frame = np.asarray(img.convert("RGB"))
        self._ff.stdin.write(frame.tobytes())
        self.n += 1
        return frame

    def close(self, poster_frame: np.ndarray | None = None) -> float:
        self._ff.stdin.close()
        self._ff.wait()
        dur = self.n / FPS
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(self._raw)]
        if self.audio:
            for f, _, _ in self.audio:
                cmd += ["-i", f]
            parts = [f"[{i + 1}:a]aresample=44100,volume={g:.2f},adelay={int(t * 1000)}:all=1[a{i}]" for i, (_, t, g) in enumerate(self.audio)]
            mix = "".join(f"[a{i}]" for i in range(len(self.audio))) + f"amix=inputs={len(self.audio)}:normalize=0:dropout_transition=0,apad=whole_dur={dur:.3f}[a]"
            cmd += ["-filter_complex", ";".join(parts) + ";" + mix, "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                    "-t", f"{dur:.3f}"]
        else:
            cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest"]
        cmd += ["-movflags", "+faststart", str(self.path)]
        # (the pad is finite and the mix has a time limit: an endless "apad" has been seen to hang ffmpeg here)
        subprocess.run(cmd, check=True, timeout=240)
        self._raw.unlink(missing_ok=True)
        if poster_frame is not None:
            Image.fromarray(poster_frame).save(self.path.with_suffix(".jpg"), quality=86)
        return dur
