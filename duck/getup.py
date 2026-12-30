"""Getting up from the floor: a robot model whose parts touch, a pool of ways of lying, the task, and its training.

    mkdir -p work/getup
    uv run --extra train python -m duck.getup pool --seed 0 --out work/getup/pool.npz
    uv run --extra train python -m duck.getup pool --seed 100 --out work/getup/held.npz
    uv run --extra train python -m duck.getup train --pool work/getup/pool.npz --held work/getup/held.npz --out runs/getup_a

The model
---------
In the walking task's model only the soles touch anything: the rest of the robot passes through the floor and through
itself. A way of getting up found there is worth nothing. ``register`` writes a second scene (task name TOUCH) with

* one convex piece (32 corners at most) round each part that can touch something: the trunk, the head, the yoke under the
  head, and each leg's hip bracket, thigh, shin and foot. They touch the floor, whatever lies on it, and each other;
* the joints' real end stops (duck/stops.py for the legs). Upstream's ranges let some joints go on turning after the printed
  parts have met (measured on the full CAD, servos included, with 0.6 mm voxels): the thigh's spacer meets the hip servo at 15
  degrees, not 30; the foot meets the shin at -68 and +56 degrees, not 90; the knee goes back 30 degrees, not 90. And they stop
  the folding knee at 90 where nothing does before 106: a robot must not be able to rest on a stop that is not there.

The antennas are left out: they are springs and bend. The pieces' corners are taken from the model's own meshes when the
scene is written, so there is nothing to keep in step by hand.
"""

from __future__ import annotations

import dataclasses
import itertools
import os
import re

import mujoco
import numpy as np

from . import model as M
from .stops import STOPS as LEG_STOPS

TOUCH = "touch_backlash"  # the task name of the scene whose parts touch
R = np.radians
# left leg's signs; the right hip's joints are mirrored in the model
STOPS = {**LEG_STOPS, "neck_pitch": (-20, 52), "head_pitch": (-45, 45), "head_yaw": (-100, 100), "head_roll": (-30, 30)}
ASK = {"knee": 90}  # what a servo may be asked for ends here, as in the walking model, though the joint goes on
_LEG = ["bracket", "thigh", "shin", "foot"]
PIECES = {  # piece: (body, the meshes it wraps)
    "trunk": ("trunk_assembly", ["body_front", "body_back", "body_middle_bottom", "body_middle_top"]),
    "yoke": ("neck_yaw_assembly", ["head_yaw_to_roll"]),
    "head": ("head_assembly", ["head", "head_bot_sheet", "left_antenna_holder", "right_antenna_holder"]),
}
for _s, _b in (("l", ("left_roll_to_pitch_assembly", "knee_and_ankle_assembly", "knee_and_ankle_assembly_2", "foot_assembly")),
               ("r", ("right_roll_to_pitch_assembly", "knee_and_ankle_assembly_3", "knee_and_ankle_assembly_4", "foot_assembly_2"))):
    _side = "left" if _s == "l" else "right"
    _sheets = ["left_knee_to_ankle_right_sheet", "left_knee_to_ankle_left_sheet", "leg_spacer"]
    for _n, _body, _m in zip(_LEG, _b, ([f"{_side}_roll_to_pitch"], [f"{_side}_cache", *_sheets], _sheets, ["foot_side", "foot_top", "foot_bottom_pla"])):
        PIECES[f"{_n}_{_s}"] = (_body, _m)
# the servos, which the walking model's meshes leave out: (x, y, z) from and to, mm, in the body's frame (from the CAD)
_KNEE = ((-12.4, -88.8, -0.7), (12.4, -43.5, 37.8))
SERVOS = {"bracket_l": ((36.5, -12.4, 0.0), (74.1, 12.4, 45.2)), "bracket_r": ((-74.1, -12.4, 0.0), (-36.5, 12.4, 45.2)),
          "thigh_l": _KNEE, "shin_l": _KNEE, "shin_r": _KNEE, "thigh_r": ((-12.4, 43.5, -0.7), (12.4, 88.8, 37.0))}
# Which pieces can meet. (Neighbours along a limb are left to STOPS, and so is the hip bracket, which turns inside the
# trunk's opening. "sole" is the walking model's own rubber sole.)
_SIDES = [("l", "r"), ("r", "l")]
MEET = [("trunk", "head"), ("trunk", "yoke"), ("thigh_l", "thigh_r"), ("shin_l", "shin_r"), ("foot_l", "foot_r")]
for _a, _b in _SIDES:
    MEET += [(x, f"{y}_{_a}") for x in ("trunk", "head") for y in ("thigh", "shin", "foot", "sole")] + [("head", f"bracket_{_a}")]
    MEET += [(f"thigh_{_a}", f"{y}_{_a}") for y in ("foot", "sole")]
    MEET += [(f"{x}_{_a}", f"{y}_{_b}") for x, y in (("thigh", "shin"), ("thigh", "foot"), ("thigh", "sole"), ("shin", "foot"), ("shin", "sole"), ("foot", "sole"))]
SELF_SOFT = 0.006  # s: contact time constant between the robot's own parts (hard plastic; at the floor's 0.02 feet sank 5 mm into each other)
SELF_GRIP = 0.3
MARGIN = 2.5  # degrees: how far inside STOPS the policy's targets are kept (the CAD is good to about 1.5 mm)
SHELL_GRIP = 0.35  # printed plastic on a floor: less than the rubber sole's
PREFIX = "touch_"
# for the reward and the measurements only; the robot has none of these
SENSORS = """  <sensor>
    <framezaxis name="touch_left_sole" objtype="site" objname="left_foot"/>
    <framezaxis name="touch_right_sole" objtype="site" objname="right_foot"/>
    <subtreecom name="touch_com" body="base"/>
    <contact name="touch_head_floor" geom1="touch_head" body2="floor" num="1" data="force" reduce="netforce"/>
    <contact name="touch_trunk_floor" geom1="touch_trunk" body2="floor" num="1" data="force" reduce="netforce"/>
    <contact name="touch_head_trunk" geom1="touch_head" geom2="touch_trunk" num="1" data="force" reduce="netforce"/>
    <contact name="touch_feet" geom1="touch_foot_l" geom2="touch_foot_r" num="1" data="force" reduce="netforce"/>
  </sensor>
"""


def joint_stops(joint: str) -> tuple[float, float]:
    """The real range of a joint, rad (a joint of the model: left_hip_pitch, neck_pitch, ...)."""
    side, _, rest = joint.partition("_")
    key = rest if side in ("left", "right") else joint
    lo, hi = STOPS[key]
    if side == "right" and key in ("hip_pitch", "hip_roll", "hip_yaw"):
        lo, hi = -hi, -lo
    return float(R(lo)), float(R(hi))


def reach(joints) -> tuple[np.ndarray, np.ndarray]:
    """How far the getting-up policy may ask each of these joints to go: STOPS less MARGIN."""
    lo, hi = np.array([joint_stops(j) for j in joints]).T
    hi = np.minimum(hi, [R(ASK.get(j.split("_", 1)[1], 360)) for j in joints])
    return lo + R(MARGIN), hi - R(MARGIN)


def _corners() -> dict[str, np.ndarray]:
    """The corners of every piece, in its body's frame (m)."""
    from scipy.spatial import ConvexHull

    m = M.load_model("flat_terrain_backlash")
    out = {}
    for piece, (body, meshes) in PIECES.items():
        b = m.body(body).id
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.mesh(m.geom_dataid[g]).name not in meshes:
                continue
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            q = np.zeros(9)
            mujoco.mju_quat2Mat(q, m.geom_quat[g])
            pts.append(v @ q.reshape(3, 3).T + m.geom_pos[g])
        if piece in SERVOS:
            pts.append(np.array(list(itertools.product(*zip(*SERVOS[piece])))) / 1000.0)
        p = np.concatenate(pts)
        out[piece] = _fewer(p[ConvexHull(p).vertices], 32)
    return out


def _fewer(p: np.ndarray, n: int) -> np.ndarray:
    """At most ``n`` of a hull's corners: those whose loss would change its volume least are dropped one by one."""
    from scipy.spatial import ConvexHull

    p = p[ConvexHull(p).vertices]
    while len(p) > n:
        full = [ConvexHull(np.delete(p, i, axis=0)).volume for i in range(len(p))]
        p = np.delete(p, int(np.argmax(full)), axis=0)
    return p


def register() -> str:
    """Write the scene whose parts touch and make it known to ``duck.model`` under the task name TOUCH (so that every
    builder of floors, Quark's house included, can build on it). Returns the name."""
    if TOUCH in M.TASK_TO_SCENE:
        return TOUCH
    xmls = M.UPSTREAM / "xmls"
    robot = (xmls / "open_duck_mini_v2_backlash.xml").read_text()
    corners = _corners()
    mesh = "".join(f'    <mesh name="{PREFIX}{k}" vertex="{" ".join(f"{x:.4f}" for x in v.ravel())}"/>\n' for k, v in corners.items())
    robot = robot.replace("<asset>", "<asset>\n" + mesh, 1)
    for k, (body, _) in PIECES.items():
        geom = (f'\n<geom name="{PREFIX}{k}" type="mesh" mesh="{PREFIX}{k}" group="3" mass="0" contype="0" conaffinity="1" condim="3" '
                f'priority="2" friction="{SHELL_GRIP} 0.005 0.0001" rgba="0.4 0.6 0.9 0.5"/>')
        robot, n = re.subn(rf'(<body name="{body}"[^>]*>)', lambda x: x.group(1) + geom, robot)
        assert n == 1, body
    for name in _joints():
        lo, hi = joint_stops(name)
        robot, n = re.subn(rf'(<joint name="{name}" type="hinge" range=")[^"]*"', rf'\g<1>{lo:.5f} {hi:.5f}"', robot)
        assert n == 1, name
        if name.endswith("knee"):
            robot, n = re.subn(rf'(<position class="sts3215" name="{name}" joint="{name}" )inheritrange="1"', rf'\g<1>ctrlrange="{lo:.5f} {R(ASK["knee"]):.5f}"', robot)
            assert n == 1, name
    geom = lambda k: f'{"left" if k[-1] == "l" else "right"}_foot_bottom_tpu' if k.startswith("sole") else PREFIX + k
    f = SELF_GRIP
    out = "\n".join(f'    <pair geom1="{geom(a)}" geom2="{geom(b)}" condim="3" friction="{f} {f} 0.005 0.0001 0.0001" solref="{SELF_SOFT} 1"/>' for a, b in MEET)
    robot = robot.replace("</mujoco>", f"  <contact>\n{out}\n  </contact>\n</mujoco>")
    scene = (xmls / M.TASK_TO_SCENE["flat_terrain_backlash"]).read_text().replace("open_duck_mini_v2_backlash.xml", "_duck_touch_robot.xml")
    scene = scene.replace("</mujoco>", SENSORS + "</mujoco>")
    for f, text in (("_duck_touch_robot.xml", robot), ("_duck_touch_scene.xml", scene)):
        p = xmls / f
        if not p.exists() or p.read_text() != text:  # several processes at once: only when needed, and in one move
            tmp = p.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(text)
            os.replace(tmp, p)
    M.TASK_TO_SCENE[TOUCH] = "_duck_touch_scene.xml"
    return TOUCH


def _joints() -> list[str]:
    return [f"{s}_{j}" for s in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")] + \
        ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]


def check_everything(m: mujoco.MjModel) -> None:
    """Have MuJoCo test every pair of shapes. Its mid-phase index keeps each body's boxes in the frame of the body's inertia as
    compiled; a parts list written in afterwards (body_ipos, body_iquat) turns that frame, and contacts go missing: parts sank
    3 cm into the floor before they were found, and the robot was kicked into the air."""
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE


def piece_geoms(m: mujoco.MjModel) -> dict[str, int]:
    out = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, PREFIX + k) for k in PIECES}
    return {k: g for k, g in out.items() if g >= 0}


# ------------------------------------------------------------------------------------------- the controller

# What the policy is told, and how its answer moves the servos. Quark's Body runs the same two functions.
RATE = 3.2  # rad/s: how fast a servo's target may move (the 12 V servo's top speed is 4.92); an action of 1 is this fast
PULL = 0.0  # per rad: left alone (action 0) the targets drift to the standing pose this strongly (half of the way in a third of a second)
LEAD = 0.13  # rad: a target never gets further than this ahead of its joint, which is what limits the pull: the servo makes 19.65
# N m per rad, so 2.55 N m, 79% of its 3.24
STEP = 0.02  # s
OBS = 95
TAU = 0.7  # s: how slowly the accelerometer corrects the gyro's idea of up


def move_targets(target, action, angle, home, lo, hi, dt: float = STEP):
    """New servo targets (rad). The action is a speed, -1 to 1 of RATE, on top of a pull towards the standing pose: a robot
    that does nothing straightens up. Held within LEAD of the measured joint angles."""
    v = np.clip(np.clip(action, -1.0, 1.0) + PULL * (home - target), -1.0, 1.0)
    return np.clip(np.clip(target + v * (RATE * dt), angle - LEAD, angle + LEAD), lo, hi)


def feel_up(up, gyro, acc, dt: float = STEP, tau: float = TAU):
    """Which way is up, in the trunk's frame, from what the robot measures: the gyro turns it, the accelerometer pulls it
    back while it reads about one g (duck/env.py _sense_balance, the first half)."""
    up = up + dt * np.cross(up, gyro)
    g = np.linalg.norm(acc, axis=-1, keepdims=True)
    up = up + (dt / tau) * np.clip(1.0 - np.abs(g - 9.81) / 3.0, 0.0, 1.0) * (acc / np.maximum(g, 1e-3) - up)
    return up / np.linalg.norm(up, axis=-1, keepdims=True)


def observation(up, gyro, acc, angle, speed, target, contact, acts, home):
    """(n, OBS): up 3, gyro 3, accelerometer 3 (in g), joint angles 14 and targets 14 from the standing pose, joint speeds
    14 (a twentieth), feet down 2, the last three actions 42."""
    return np.concatenate([up, gyro, acc / 9.81, angle - home, target - home, 0.05 * speed, contact, *acts], axis=-1).astype(np.float32)


# ------------------------------------------------------------------------------------------- the worlds

def _ranges(robot: str = "order") -> str:
    """The robot that will be ordered, on a house's floors: duck/rugged.py's "order" without what lies on the floor; and, as
    "getup_home", that robot new and well, on a hard floor, which is a corner of those ranges (low friction, hard contact)."""
    from . import rugged as RG

    if "getup" not in RG.RANGES:
        r = {k: v for k, v in RG.RANGES["order"].items() if k not in ("ridges", "rug", "ridge_half", "cfg")}
        RG.RANGES["getup"] = dict(r, flat=1.0, level=0.7, slope=2.0, grip=(0.3, 1.0), soft=(0.02, 0.045))
        RG.RANGES["getup_home"] = dict(RG.RANGES["getup"], level=1.0, grip=(0.33, 0.55), soft=(0.018, 0.022), torque=(0.9, 1.02), gain=(0.95, 1.05),
                                       joint_friction=(0.8, 1.2), backlash=(1.0, 1.0), mass=(1.0, 1.0), head_kg=(0.0, 0.0), trunk_kg=(0.0, 0.0))
    if robot == "order":
        return "getup"
    name = f"getup_{robot}"  # another robot of duck/rugged.py ("slim": the servo as measured), in the same rooms. Here the gears' friction does not follow the
    # load step by step as it does there: it is drawn from what that comes to while a leg works (0.137 N m, and 0.09 to 0.2 on top)
    if name not in RG.RANGES:
        k = {x: v for x, v in RG.RANGES[robot].items() if x not in ("ridges", "rug", "ridge_half", "cfg", "servo", "load_friction")}
        rooms = ("flat", "level", "slope", "grip", "soft")
        RG.RANGES[name] = dict(k, joint_friction=(1.2, 2.4), **{x: RG.RANGES["getup"][x] for x in rooms})
        RG.RANGES[name + "_home"] = dict(RG.RANGES[name], **{x: v for x, v in RG.RANGES["getup_home"].items() if x in (*rooms, "torque", "gain", "backlash", "mass", "head_kg", "trunk_kg")}, zero=(0.3, 0.8), uneven=0.05)
    return name


SHELL_RANGE = (0.2, 0.6)  # grip of the printed shell on the floor, drawn apart from the sole's
HOME_SHARE = 0.4  # of the robots: new and well, on a hard floor (see _ranges)
STOPS_VARY = 2.0  # degrees: every robot's stops are this much off the drawing's, either way
NOISE = dict(gyro=0.1, acc=0.05, angle=0.03, speed=2.5)
SOLVER = (6, 10)  # iterations and line-search steps. The walking model's (1, 5) is not enough once a dozen things touch


# things a robot may be lying on or beside: what Quark's house has (quark/house.py TOY_KINDS), fixed to the floor, and a rug's edge
TOYS = [("block", "BOX", (0.018, 0.018, 0.018)), ("brick", "BOX", (0.016, 0.008, 0.005)), ("car", "BOX", (0.035, 0.0175, 0.0125)),
        ("ball", "SPHERE", (0.020, 0, 0)), ("crayon", "CAPSULE", (0.005, 0.040, 0)), ("block2", "BOX", (0.018, 0.018, 0.018))]
RUG_HALF = 0.6


def cluttered_model() -> mujoco.MjModel:
    """The scene with one of each toy and a rug on its floor (each world then puts them somewhere, or out of the way)."""
    G = mujoco.mjtGeom
    spec = mujoco.MjSpec.from_file(str(M.build_scene_xml(TOUCH)))
    floor = spec.body("floor")
    for name, shape, size in [("rug", "BOX", (RUG_HALF, RUG_HALF, 0.005)), *TOYS]:
        g = floor.add_geom()
        g.name, g.type, g.size, g.pos = f"toy_{name}", getattr(G, f"mjGEOM_{shape}"), list(size), [0, 0, -1]
        if shape == "CAPSULE":
            g.quat = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
        g.contype, g.conaffinity, g.priority, g.friction = 1, 0, 1, [0.6, 0.005, 0.0001]
    for sen in spec.sensors:  # a sole on a toy is a sole on the ground
        if sen.name.startswith("dt_contact_"):
            sen.reftype, sen.refname = mujoco.mjtObj.mjOBJ_BODY, "floor"
    return spec.compile()


def _clutter(m: mujoco.MjModel, rng) -> dict:
    """This world's things on the floor near the robot: one to five toys, or a rug's edge, or both."""
    gid = lambda k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"toy_{k}")
    u = rng.random()
    thick = 0.0
    if u < 0.45:
        thick, a, off, g = rng.uniform(0.003, 0.010), rng.uniform(-np.pi, np.pi), rng.uniform(-0.25, 0.25), gid("rug")
        m.geom_pos[g] = [(off + RUG_HALF) * np.cos(a), (off + RUG_HALF) * np.sin(a), thick - 0.005]
        m.geom_quat[g] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        m.geom_friction[g, 0], m.geom_solref[g, 0] = rng.uniform(0.6, 1.0), rng.uniform(0.03, 0.045)
    n = 0
    if u > 0.25:
        for k in rng.permutation(len(TOYS))[: rng.integers(1, 6)]:
            name, shape, size = TOYS[k]
            g, r, a, yaw = gid(name), 0.32 * np.sqrt(rng.random()), rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi)
            m.geom_pos[g] = [r * np.cos(a), r * np.sin(a), size[2] if shape == "BOX" else size[0]]
            cy, sy, c = np.cos(yaw / 2), np.sin(yaw / 2), np.sqrt(0.5)
            m.geom_quat[g] = [cy * c, -sy * c, cy * c, sy * c] if shape == "CAPSULE" else [cy, 0, 0, sy]
            m.geom_solref[g, 0], n = 0.02, n + 1
    return dict(rug=thick, toys=n)


def make_worlds(n: int, seed: int, clutter: float = 0.0, base: mujoco.MjModel | None = None, robot: str = "order"):
    """``n`` robots of the build that will be ordered, each with its own wear, on its own floor; ``clutter``: the share of
    them with things on it; ``base``: another scene with the same robot in it (duck/kick.py's, with a ball). (models, base model, worlds)"""
    from . import rugged as RG

    register()
    base = base if base is not None else cluttered_model() if clutter else M.load_model(TOUCH)
    base.opt.iterations, base.opt.ls_iterations = SOLVER
    rng = np.random.default_rng(seed)
    models = M.randomized_models(base, n, rng)
    k = int(n * HOME_SHARE)
    r = _ranges(robot)
    worlds = RG.apply_worlds(models[k:], base, r, seed)
    if k:
        worlds = RG.apply_worlds(models[:k], base, r + "_home", seed + 1) + worlds
    crng = np.random.default_rng(seed + 31)
    for m, w in zip(models, worlds):
        w.update(_clutter(m, crng) if crng.random() < clutter else dict(rug=0.0, toys=0))
    g = list(piece_geoms(base).values())
    stops = base.actuator_trnid[:, 0]
    for m, w in zip(models, worlds):
        w["shell"] = rng.uniform(*SHELL_RANGE)
        w["lag"] = int(rng.integers(0, 4))
        m.geom_friction[g, 0] = w["shell"]
        m.geom_solref[g, 0] = w["soft"]
        check_everything(m)
        # the walking model's friction (a pyramid, no stiffer than the contact) lets a pressed sole creep, and a policy comes to
        # count on it to slide its feet into place; half the robots stand on floors that hold still
        w["holds"] = float(10 ** crng.uniform(0.0, 1.7)) if crng.random() < 0.5 else 0.0
        if w["holds"]:
            m.opt.cone, m.opt.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, w["holds"]
        m.jnt_range[stops] += R(rng.uniform(-STOPS_VARY, STOPS_VARY, (len(stops), 2)))
    return models, base, worlds


class Sim:
    """A batch of robots in native MuJoCo on CPU threads."""

    def __init__(self, n: int, seed: int, nthread: int, nsub: int = 10, clutter: float = 0.0):
        from mujoco import rollout

        self.models, self.base, self.worlds = make_worlds(n, seed, clutter)
        for m in [self.base, *self.models]:
            m.opt.timestep = STEP / nsub
        self.n, self.nsub, self.L = n, nsub, M.make_layout(self.base)
        self.pool = rollout.Rollout(nthread=nthread)
        self.datas = [mujoco.MjData(self.base) for _ in range(nthread)]
        L = self.L
        self.sl = L.sensor_slices
        self.lo, self.hi = reach(L.actuator_names)
        self.home = L.home_qpos[L.actuator_qpos_adr].copy()
        self.back = L.backlash_qpos_adr
        self.damping = 0.66
        self.qpos, self.qvel, self.warm = np.tile(L.home_qpos, (n, 1)), np.zeros((n, L.nv)), np.zeros((n, L.nv))
        self.sens = np.zeros((n, self.base.nsensordata))
        self.head_hit, self.knock = np.zeros(n), np.zeros(n)

    def run(self, ctrl: np.ndarray, nstep: int | None = None) -> None:
        """Hold ``ctrl`` for ``nstep`` physics steps."""
        L, k = self.L, nstep or self.nsub
        st = np.concatenate([np.zeros((self.n, 1)), self.qpos, self.qvel], axis=1)
        out, sens = self.pool.rollout(self.models, self.datas, st, np.repeat(ctrl[:, None, :], k, axis=1), initial_warmstart=self.warm)
        prev = out[:, -2, 1 + L.nq :] if k > 1 else self.qvel
        self.qpos, self.qvel = out[:, -1, 1 : 1 + L.nq].copy(), out[:, -1, 1 + L.nq :].copy()
        self.warm = np.ascontiguousarray((self.qvel - prev) / self.base.opt.timestep)
        self.sens = sens[:, -1].copy()
        most = lambda k: np.linalg.norm(sens[:, :, self.sl[k]], axis=2).max(axis=1)  # over the physics steps of this control step
        self.head_hit, self.trunk_hit, self.knock = most("touch_head_floor"), most("touch_trunk_floor"), np.maximum(most("touch_head_trunk"), most("touch_feet"))

    def angles(self) -> np.ndarray:  # what an encoder on the output side reads: the joint and its gear play
        return self.qpos[:, self.L.actuator_qpos_adr] + np.where(self.back >= 0, self.qpos[:, np.maximum(self.back, 0)], 0.0)


# ------------------------------------------------------------------------------------------- ways of lying

LYING = ["belly", "back", "left", "right", "head", "kneeling"]


def lying(up: np.ndarray) -> np.ndarray:
    """Which way each robot lies, from the up axis in its trunk's frame (n, 3): on its belly (chest and beak down), its
    back, its left or right side, upside down, or upright on its knees or bottom. Index into LYING."""
    x, y, z = up[:, 0], up[:, 1], up[:, 2]
    k = np.argmax(np.stack([-x, x, -y, y, -z, z], axis=1), axis=1)
    return k


def up_in_trunk(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat.T
    return np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1)


def random_quat(rng, n):
    q = rng.standard_normal((n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def clear_joints(m: mujoco.MjModel, L, rng) -> np.ndarray:
    """Random joint angles, as far as the policy's targets go, with no part in another."""
    d = mujoco.MjData(m)
    lo, hi = reach(L.actuator_names)
    for _ in range(200):
        a = rng.uniform(lo, hi)
        d.qpos[:] = L.home_qpos
        d.qpos[7:] = 0.0
        d.qpos[2] = 5.0
        d.qpos[L.actuator_qpos_adr] = a
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        if all(d.contact.dist[: d.ncon] > -0.001):
            break
    return a


def drops(n: int, seed: int, nthread: int) -> dict:
    """Robots dropped from 20 cm any way up with any joint angles, and left until they lie still."""
    sim = Sim(n, seed, nthread)
    rng = np.random.default_rng(seed + 11)
    L = sim.L
    target = np.array([clear_joints(sim.base, L, rng) for _ in range(n)])
    sim.qpos[:, 7:] = 0.0
    sim.qpos[:, L.actuator_qpos_adr] = target
    sim.qpos[:, 3:7] = random_quat(rng, n)
    sim.qpos[:, 2] = 0.30
    sim.qvel[:, 3:6] = rng.uniform(-3, 3, (n, 3))
    for _ in range(150):
        sim.run(target)
    return _keep(sim, target, "drop")


def own_drops(sim: Sim, rng, targets: np.ndarray, rounds: int) -> dict:
    """Every robot of ``sim`` dropped ``rounds`` times into its own world, whatever lies about in it. As a pool, with whose it is."""
    out = []
    for _ in range(rounds):
        target = targets[rng.integers(0, len(targets), sim.n)]
        sim.qpos[:, 7:], sim.qvel[:], sim.warm[:] = 0.0, 0.0, 0.0
        sim.qpos[:, sim.L.actuator_qpos_adr] = target
        sim.qpos[:, 3:7], sim.qpos[:, :2], sim.qpos[:, 2] = random_quat(rng, sim.n), 0.0, 0.33
        sim.qvel[:, 3:6] = rng.uniform(-3, 3, (sim.n, 3))
        for _ in range(100):
            sim.run(target)
        k = np.flatnonzero((np.abs(sim.qvel).max(axis=1) < 1.0) & (sim.qpos[:, 2] > 0.0) & (sim.qpos[:, 2] < 0.25) & (np.abs(sim.qpos[:, :2]).max(axis=1) < 0.5))
        out.append(dict(qpos=sim.qpos[k].copy(), qvel=sim.qvel[k].copy(), target=target[k], sens=sim.sens[k], kind=np.array(["drop"] * len(k)), whose=k))
    return join(*out)


def _keep(sim: Sim, target, kind: str) -> dict:
    """Those that lie still, as a pool."""
    up = up_in_trunk(sim.qpos[:, 3:7])
    still = (np.abs(sim.qvel).max(axis=1) < 0.5) & (sim.qpos[:, 2] > 0.0) & (sim.qpos[:, 2] < 0.2)
    q = sim.qpos.copy()
    q[:, :2] = 0.0
    k = np.flatnonzero(still)
    print(f"{kind}: {len(k)} of {sim.n} lie still:", {LYING[i]: int((lying(up[k]) == i).sum()) for i in range(6)}, flush=True)
    return dict(qpos=q[k], qvel=sim.qvel[k], target=target[k], sens=sim.sens[k], kind=np.array([kind] * len(k)))


def tumbles(n: int, seed: int, nthread: int, policy: str, seconds: float = 12.0) -> dict:
    """Robots walking (the walking policy ``policy``, an ONNX file) are shoved over; where they are when they have come to
    rest. From the moment the trunk leans 60 degrees the servos hold where they are, as Quark's Body does."""
    import json
    from pathlib import Path

    import onnxruntime as ort

    from .env import DuckEnv, EnvConfig

    sim = Sim(n, seed, nthread)
    side, run = Path(policy).with_suffix(".json"), Path(policy).parent / "config.json"
    e = {}
    if side.exists():
        e = json.loads(side.read_text())
        e = dict(e.get("env", {}), gait=e.get("gait", ""))
    elif run.exists():
        e = json.loads(run.read_text())["env"]
    e = {k: e[k] for k in ("gait", "action_scale", "balance_obs", "balance_tau", "balance_gain") if k in e}
    env = DuckEnv("flat_terrain_backlash", n, EnvConfig(**e, head_follows_command=True, push_enable=False, max_motor_velocity=4.92, command_resample_steps=150,
                                                        episode_length=10**9), seed=seed, nthread=nthread, backend="cpu", model=sim.base)
    env.models[:] = sim.models
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    import onnx

    proto = onnx.load(policy)  # (exported for one robot at a time; here all at once)
    for v in [*proto.graph.input, *proto.graph.output]:
        v.type.tensor_type.shape.dim[0].dim_param = "n"
    net = ort.InferenceSession(proto.SerializeToString(), so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed + 12)
    obs = env.first_obs["state"]
    down = np.zeros(n, dtype=bool)
    hold = np.tile(sim.home, (n, 1))
    since = np.zeros(n)
    for i in range(int(seconds / STEP)):
        act = net.run(None, {"obs": obs.astype(np.float32)})[0]
        hit = (~down) & (rng.random(n) < 0.004) & (i > 50)
        a, v = rng.uniform(-np.pi, np.pi, n), rng.uniform(0.8, 2.5, n)
        env.qvel[hit, 0] += (v * np.cos(a))[hit]
        env.qvel[hit, 1] += (v * np.sin(a))[hit]
        targets = env._pre_physics(act)
        s = env._physics(np.where(down[:, None], hold, targets))
        obs = env._post_physics(act, targets, s)[0]["state"]
        up = up_in_trunk(env.qpos[:, 3:7])[:, 2]
        new = (~down) & (up < 0.5)
        hold[new] = np.clip(env.qpos[new][:, env.L.actuator_qpos_adr], sim.lo, sim.hi)
        down |= new
        since[down] += STEP
    env.close()
    k = since > 1.5
    sim.qpos, sim.qvel = env.qpos.copy(), env.qvel.copy()
    sim.warm = env.warmstart.copy()
    sim.run(hold, 1)
    out = _keep(sim, hold, "tumble")
    ids = np.flatnonzero((np.abs(sim.qvel).max(axis=1) < 0.5) & (sim.qpos[:, 2] > 0.0) & (sim.qpos[:, 2] < 0.2))
    return {key: v[k[ids]] for key, v in out.items()}


def crouches(n: int, seed: int, nthread: int) -> dict:
    """Balanced crouches with the soles flat (work/getup/crouch2.py found where they are), and everything between them and
    standing: the last part of getting up, where training starts."""
    sim = Sim(n, seed, nthread)
    rng = np.random.default_rng(seed + 13)
    L = sim.L
    f = rng.uniform(0.0, 1.0, (n, 1)) ** 1.5  # 0: the deep crouch, 1: standing
    deep = np.zeros((n, L.nu))
    tilt = rng.uniform(35, 62, n)
    hip, knee = rng.uniform(5, 15, n), rng.uniform(75, 90, n)
    ankle = np.clip(tilt - hip - knee - 2, -67, 55)
    roll = rng.uniform(-3, 8, n)
    for s, side in ((1, 0), (-1, 9)):
        deep[:, side : side + 5] = R(np.stack([s * rng.uniform(-4, 4, n), s * roll, s * hip, knee, ankle], axis=1))
    deep[:, 5], deep[:, 6] = R(rng.uniform(-20, 40, n)), R(rng.uniform(-45, 20, n))
    target = np.clip(deep * (1 - f) + sim.home * f + rng.normal(0, 0.04, deep.shape), sim.lo, sim.hi)
    a = R(tilt) * (1 - f[:, 0]) + rng.normal(0, 0.04, n)
    sim.qpos[:, 7:] = 0.0
    sim.qpos[:, L.actuator_qpos_adr] = target
    sim.qpos[:, 3:7] = np.stack([np.cos(a / 2), 0 * a, np.sin(a / 2), 0 * a], axis=1)
    m, d = sim.base, mujoco.MjData(sim.base)
    sole = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in M.FEET_GEOMS] + list(piece_geoms(m).values())
    for i in range(n):  # set down with the lowest point on the floor
        d.qpos[:] = sim.qpos[i]
        mujoco.mj_kinematics(m, d)
        low = 1.0
        for g in sole:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            low = min(low, float((v @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min() + d.geom_xpos[g][2]))
        sim.qpos[i, 2] -= low - 0.001
    sim.run(target, 25)
    q = sim.qpos.copy()
    q[:, :2] = 0.0
    k = np.isfinite(q).all(axis=1)
    return dict(qpos=q[k], qvel=sim.qvel[k], target=target[k], sens=sim.sens[k], kind=np.array(["crouch"] * int(k.sum())))


def join(*pools: dict) -> dict:
    return {k: np.concatenate([p[k] for p in pools]) for k in pools[0]}


# ------------------------------------------------------------------------------------------- the task


@dataclasses.dataclass
class Reward:
    """Weights. Everything is per step and of the order of 0.1 when it goes well; a robot that stands earns about 0.23."""

    up: float = 0.03  # trunk upright (0 upside down, 1 upright)
    height: float = 0.04  # trunk as high as when standing
    feet: float = 0.04  # soles flat on the floor and under the mass centre
    pose: float = 0.06  # every joint where it is when standing (once up)
    ready: float = 0.04  # ready to be handed to the walking policy (``standing``)
    home: float = 0.2  # per rad: every bit by which the targets come nearer to the standing pose (and as much off for every bit they
    # go away from it): paid at once, so that a target resting on its end stop learns to let go. What it adds up to is nil
    still: float = 0.03  # and still
    wind: float = 0.0002  # winding torque squared, all servos (N m)^2: heat
    rate: float = 0.0004  # action squared: how fast the targets move
    jerk: float = 0.0004  # change of the action, squared
    hit: float = 0.02  # knocks: how far the floor's force on the head is over HIT (on the trunk: twice that), in robot weights, squared
    deep: float = 0.5  # a knee folded past 95 degrees, squared (rad): at 106 the shin's edges meet the thigh, which is no place to rest
    strain: float = 0.002  # a servo pulling with more than 65% of what it has, squared (in tenths of its limit)
    knock: float = 0.02  # the same for head against trunk and foot against foot
    spin: float = 0.001  # trunk turning faster than 3 rad/s, squared


HIT = 35.0  # N on the head (the robot weighs 24, and pushes itself up on its beak)
STAND_Z = 0.158  # m: the trunk's height when standing in the home pose
EPISODE = 400  # steps (8 s)


class GetUp:
    """``n`` robots getting up, stepped together. ``pool``: the states they start from (see ``drops``, ``tumbles``, ``crouches``)."""

    def __init__(self, n: int, pool: dict, seed: int, nthread: int, reward: Reward | None = None, mix: dict | None = None,
                 noise: float | tuple = 1.0, episode: int = EPISODE, nsub: int = 10,
                 clutter: float = 0.0, rounds: int = 6):
        self.sim = Sim(n, seed, nthread, nsub, clutter)
        self.n, self.rng, self.w, self.noise, self.episode = n, np.random.default_rng(seed + 77), reward or Reward(), noise, episode
        pool = {k: v for k, v in pool.items() if k != "whose"}
        self.own = [None] * n  # a robot whose floor has things on it starts from where it came to rest among them
        if clutter:
            own = own_drops(self.sim, self.rng, pool["target"][pool["kind"] == "drop"], rounds)
            whose, first = own.pop("whose"), len(pool["qpos"])
            pool = join(pool, own)
            busy = np.array([w["toys"] > 0 or w["rug"] > 0 for w in self.sim.worlds])
            for i in np.flatnonzero(busy):
                mine = first + np.flatnonzero(whose == i)
                self.own[i] = mine if len(mine) else None
            shared = np.arange(len(pool["qpos"])) < first
        else:
            shared = np.ones(len(pool["qpos"]), dtype=bool)
        self.pool = pool
        if isinstance(noise, tuple):  # every robot has sensors of its own, some worse than others
            self.noise = self.rng.uniform(*noise, (n, 1))
        up = up_in_trunk(pool["qpos"][:, 3:7])
        k = lying(up)
        self.kind_of = k
        self.groups = {name: np.flatnonzero((k == i) & (pool["kind"] != "crouch") & shared) for i, name in enumerate(LYING)}
        self.groups["crouch"] = np.flatnonzero(pool["kind"] == "crouch")
        self.groups = {g: v for g, v in self.groups.items() if len(v)}
        self.names = list(self.groups)
        mix = mix or {g: 1.0 for g in self.names}
        p = np.array([mix.get(g, 1.0) for g in self.names])
        self.mix = p / p.sum()
        self.from_crouch, self.end_falls = self.names.index("crouch") if "crouch" in self.names else -1, True
        self.lag = np.array([w["lag"] for w in self.sim.worlds])
        self.facts = np.array([[w["grip"], w["shell"], 10 * w["soft"], w["torque"], w["gain"], w["joint_friction"] / 3, w["mass"], w["lag"] / 3] for w in self.sim.worlds])
        z = np.zeros
        self.target, self.queue = z((n, 14)), z((n, 4, 14))
        self.acts = [z((n, 14)) for _ in range(3)]
        self.away = z(n)
        self.knees = [self.sim.L.actuator_qpos_adr[self.sim.L.actuator_names.index(f"{s}_knee")] for s in ("left", "right")]
        self.limit = np.array([m.actuator_forcerange[:, 1] for m in self.sim.models])
        self.up = np.tile([0.0, 0.0, 1.0], (n, 1))
        self.steps, self.stood, self.group, self.first = z(n, int), z(n, int), z(n, int), np.full(n, -1)
        self._reset(np.ones(n, dtype=bool))
        self.steps[:] = self.rng.integers(0, episode, n)  # so that they do not all start again on the same step
        self.obs = self._observe()
        self.obs_size = {k: v.shape[1] for k, v in self.obs.items()}

    def _reset(self, mask: np.ndarray, pick: np.ndarray | None = None) -> None:
        s, p = self.sim, self.pool
        ids = np.flatnonzero(mask)
        if not len(ids):
            return
        if pick is None:
            g = self.rng.choice(len(self.names), len(ids), p=self.mix)
            pick = np.array([self.rng.choice(self.groups[self.names[i]] if self.own[e] is None else self.own[e]) for i, e in zip(g, ids)])
        g = np.array([self.names.index("crouch" if p["kind"][j] == "crouch" else LYING[self.kind_of[j]]) for j in pick])
        s.qpos[ids], s.qvel[ids], s.sens[ids], s.warm[ids] = p["qpos"][pick], p["qvel"][pick], p["sens"][pick], 0.0
        s.head_hit[ids] = 0.0
        self.target[ids] = p["target"][pick]
        self.queue[ids] = p["target"][pick][:, None, :]
        for a in self.acts:
            a[ids] = 0.0
        self.steps[ids], self.stood[ids], self.group[ids], self.first[ids] = 0, 0, g, -1
        self.fresh = mask.copy()

    def _s(self, name: str) -> np.ndarray:
        return self.sim.sens[:, self.sim.sl[name]]

    def _observe(self) -> dict:
        s, rng, nz, n = self.sim, self.rng, self.noise, self.n
        u = lambda *shape: rng.uniform(-1, 1, (n, *shape))
        gyro, acc = self._s("gyro"), self._s("accelerometer")
        ngyro, nacc = gyro + u(3) * NOISE["gyro"] * nz, acc + u(3) * NOISE["acc"] * nz
        true = s.angles()
        speed = s.qvel[:, s.L.actuator_dof_adr]
        self.measured = true + u(14) * NOISE["angle"] * nz
        up = feel_up(self.up, ngyro, nacc)
        # at the start it has been lying still: the accelerometer alone says which way is up
        self.up = np.where(self.fresh[:, None], nacc / np.maximum(np.linalg.norm(nacc, axis=1, keepdims=True), 1e-3), up)
        self.fresh = np.zeros(n, dtype=bool)
        contact = (s.sens[:, s.L.contact_adr] > 0).astype(np.float64)
        obs = observation(self.up, ngyro, nacc, self.measured, speed + u(14) * NOISE["speed"] * nz, self.target, contact, self.acts, s.home)
        self.sole = np.stack([self._s("touch_left_sole")[:, 2], self._s("touch_right_sole")[:, 2]], axis=1)
        feet = np.stack([self._s("left_foot_pos"), self._s("right_foot_pos")], axis=1)
        self.com_off = self._s("touch_com")[:, None, :] - feet
        self.contact = contact
        head = self._s("touch_head_floor")
        q = s.qpos[:, 3:7]
        real_up = up_in_trunk(q)
        # the feet seen from the mass centre, in the trunk's frame
        w, v = q[:, :1], -q[:, 1:]
        turn = lambda p: p + 2 * np.cross(v, np.cross(v, p) + w * p)
        priv = np.concatenate([obs, real_up, gyro, self._s("local_linvel"), true - s.home, 0.05 * speed, 10 * s.qpos[:, 2:3], s.sens[:, s.L.frc_slice],
                               self.sole, 10 * turn(self.com_off[:, 0]), 10 * turn(self.com_off[:, 1]), np.linalg.norm(head, axis=1, keepdims=True) / 24.0,
                               np.linalg.norm(self._s("touch_trunk_floor"), axis=1, keepdims=True) / 24.0, self.facts], axis=1).astype(np.float32)
        return {"state": np.nan_to_num(obs), "privileged_state": np.nan_to_num(priv)}

    def standing(self) -> np.ndarray:
        """Standing still in the standing pose, both soles down: ready to be handed to the walking policy."""
        s = self.sim
        up = up_in_trunk(s.qpos[:, 3:7])[:, 2]
        off = np.abs(s.angles() - s.home).max(axis=1)
        return (up > 0.97) & (s.qpos[:, 2] > 0.9 * STAND_Z) & (self.contact.sum(axis=1) == 2) & (off < 0.30) & \
            (np.linalg.norm(s.qvel[:, :3], axis=1) < 0.15) & (np.linalg.norm(s.qvel[:, 3:6], axis=1) < 0.8)

    def step(self, action: np.ndarray):
        """One control step. Returns (obs, reward, done, truncation, terms); robots that are done start again."""
        s, w = self.sim, self.w
        self.target = move_targets(self.target, action, self.measured, s.home, s.lo, s.hi)
        self.queue[:, 1:] = self.queue[:, :-1].copy()
        self.queue[:, 0] = self.target
        s.run(self.queue[np.arange(self.n), self.lag])
        bad = ~np.isfinite(s.qpos).all(axis=1) | ~np.isfinite(s.qvel).all(axis=1) | (np.abs(s.qvel).max(axis=1) > 200)
        if bad.any():
            s.qpos[bad], s.qvel[bad], s.warm[bad] = self.pool["qpos"][0], 0.0, 0.0
            s.sens[bad] = self.pool["sens"][0]
        self.acts = [action.copy(), self.acts[0], self.acts[1]]
        obs = self._observe()
        up = up_in_trunk(s.qpos[:, 3:7])[:, 2]
        z = s.qpos[:, 2]
        high = np.clip((z - 0.05) / (STAND_Z - 0.05), 0.0, 1.0)
        flat = np.clip(self.sole, 0.0, 1.0) ** 6 * self.contact
        mid = self.com_off[:, :, :2].mean(axis=1)  # from the middle of the two feet to the mass centre, on the floor
        under = np.exp(-np.sum(mid**2, axis=1) / 0.07**2)
        # (a deep crouch with the soles flat is easy to reach, stable, and must not be a place to stay: what the feet, the pose
        # and the stillness earn grows with how far up the robot is)
        tall = high**2 * np.clip(up, 0.0, 1.0) ** 2  # high AND upright: a trunk can also be high with the beak on the floor
        gate = np.clip((up - 0.85) / 0.1, 0.0, 1.0) * np.clip((z - 0.13) / 0.02, 0.0, 1.0)
        off = s.angles() - s.home
        wind = s.sens[:, s.L.frc_slice] - s.damping * s.qvel[:, s.L.actuator_dof_adr]
        self.wind = wind
        spin = np.linalg.norm(s.qvel[:, 3:6], axis=1)
        now = self.standing()
        terms = dict(
            up=w.up * (0.3 * 0.5 * (up + 1) + 0.7 * np.exp(-(((1 - up) / 0.2) ** 2))),
            height=w.height * tall,
            feet=w.feet * flat.mean(axis=1) * (0.4 + 0.6 * under) * (0.4 + 0.6 * tall),
            # joint by joint, and the joint that is furthest off
            pose=w.pose * tall * (0.3 * np.mean(np.exp(-((off / 0.6) ** 2)) + np.exp(-((off / 0.15) ** 2)), axis=1) + 0.4 * np.exp(-((np.abs(off).max(axis=1) / 0.35) ** 2))),
            ready=w.ready * now,
            still=w.still * gate * np.exp(-np.sum(s.qvel[:, :3] ** 2, axis=1) / 0.04 - spin**2 / 1.0),
            wind=-w.wind * np.sum(wind**2, axis=1),
            # (ten times as much when standing: a target pushed against its end stop shows no other sign that it should let go)
            rate=-w.rate * np.sum(action**2, axis=1) * (1.0 + 9.0 * tall),
            jerk=-w.jerk * np.sum((action - self.acts[1]) ** 2, axis=1),
            hit=-w.hit * np.minimum((np.maximum(s.head_hit - HIT, 0.0) / 24.0) ** 2 + (np.maximum(s.trunk_hit - 2 * HIT, 0.0) / 24.0) ** 2, 12.0),
            knock=-w.knock * np.minimum((np.maximum(s.knock - HIT, 0.0) / 24.0) ** 2, 12.0),
            deep=-w.deep * np.sum(np.maximum(s.qpos[:, self.knees] - R(95), 0.0) ** 2, axis=1),
            strain=-w.strain * np.sum(np.maximum(np.abs(s.sens[:, s.L.frc_slice]) / self.limit - 0.65, 0.0) ** 2, axis=1) * 100.0,
            spin=-w.spin * np.maximum(spin - 3.0, 0.0) ** 2,
        )
        away = tall * np.abs(self.target - s.home).sum(axis=1)
        terms["home"] = w.home * np.where(self.steps > 0, self.away - away, 0.0)
        self.away = away
        reward = np.nan_to_num(sum(terms.values()))
        reward[bad] = -1.0
        self.stood = np.where(now, self.stood + 1, 0)
        self.steps += 1
        new = (self.stood >= 25) & (self.first < 0)
        self.first[new] = self.steps[new]
        self.success = self.first >= 0
        timeout = (self.steps >= self.episode) | (self.stood >= 75)
        # one that was set down in the crouch and falls over is not left to lie there: it starts again
        fell = (self.group == self.from_crouch) & (up < 0.2) & self.end_falls
        done = timeout | bad | fell
        self.ended = dict(group=self.group[done], ok=self.success[done] & ~bad[done], steps=self.first[done])
        if done.any():
            keep = {k: v.copy() for k, v in obs.items()}
            self._reset(done)
            obs = self._observe_only(done, keep)
        self.obs = obs
        return obs, reward, done, timeout & ~bad & ~fell, terms

    def _observe_only(self, mask: np.ndarray, keep: dict) -> dict:
        """Fresh observations for the robots that start again; the others keep theirs."""
        up, measured = self.up.copy(), self.measured.copy()
        new = self._observe()
        self.up = np.where(mask[:, None], self.up, up)
        self.measured = np.where(mask[:, None], self.measured, measured)
        return {k: np.where(mask[:, None], new[k], keep[k]) for k in keep}


def evaluate(act, env: GetUp, picks: np.ndarray, seconds: float = 10.0) -> dict:
    """One try for each of ``picks`` (pool states; as many as the environment has robots): did it stand up, when, and how
    hard did it work? ``act``: observations -> actions, no exploration."""
    env._reset(np.ones(env.n, dtype=bool), picks)
    obs = env._observe()
    t = np.full(env.n, np.nan)
    stood = np.zeros(env.n, int)
    hit, knock, i2 = np.zeros(env.n), np.zeros(env.n), np.zeros((env.n, 14))
    peak, deep = np.zeros((env.n, 14)), 0.0
    group = env.group.copy()
    keep = env.episode
    env.episode, env.end_falls = 10**9, False
    for i in range(int(seconds / STEP)):
        env.stood[:] = 0  # (so that nobody is started again)
        obs = env.step(act(obs["state"]))[0]
        now = env.standing()
        stood = np.where(now, stood + 1, 0)
        t = np.where(np.isnan(t) & (stood >= 25), (i + 1) * STEP, t)
        up = np.isnan(t)
        deep += float((env.sim.qpos[:, env.knees] > R(100)).any(axis=1).mean())
        hit, knock = np.maximum(hit, env.sim.head_hit), np.maximum(knock, env.sim.knock)
        i2 += env.wind**2 * up[:, None]
        peak = np.maximum(peak, np.abs(env.sim.sens[:, env.sim.L.frc_slice]))
    env.episode, env.end_falls = keep, True
    still = stood > 0
    return dict(t=t, ok=~np.isnan(t), at_end=still, group=np.array(env.names)[group], hit=hit, knock=knock, i2=i2 * STEP, peak=peak, knee=np.float64(deep / int(seconds / STEP)))


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% interval of a share."""
    if n == 0:
        return 0.0, 1.0
    z, p = 1.96, k / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - h) / (1 + z * z / n)), float((c + h) / (1 + z * z / n))


def table(r: dict, limit: float = 8.0) -> dict:
    out = {}
    for g in [*LYING, "crouch", "all"]:
        k = (r["group"] != "crouch") if g == "all" else (r["group"] == g)
        if k.sum():
            ok = r["ok"][k] & (np.nan_to_num(r["t"][k], nan=99) <= limit)
            t = r["t"][k][ok]
            out[g] = dict(n=int(k.sum()), stood=int(ok.sum()), share=round(float(ok.mean()), 4), low=round(wilson(int(ok.sum()), int(k.sum()))[0], 4),
                          high=round(wilson(int(ok.sum()), int(k.sum()))[1], 4), median_s=round(float(np.median(t)), 2) if len(t) else None)
    return out


# ------------------------------------------------------------------------------------------- training

def mirrors() -> tuple:
    """Left and right swapped: (order, sign) for the actions, the observation and the privileged observation. The robot is
    the same both ways, so what is learnt lying on one side is given to the other too: every step is learnt from twice."""
    joint = (np.r_[9:14, 5:9, 0:5], np.array([-1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 1, 1.0]))
    vec, spin, pair, one = (np.arange(3), np.array([1.0, -1, 1])), (np.arange(3), np.array([-1.0, 1, -1])), (np.array([1, 0]), np.ones(2)), (np.arange(1), np.ones(1))
    com = (np.r_[3:6, 0:3], np.array([1.0, -1, 1, 1, -1, 1]))

    def stack(parts):
        at, order, sign = 0, [], []
        for o, g in parts:
            order.append(o + at)
            sign.append(g)
            at += len(o)
        return np.concatenate(order), np.concatenate(sign)

    state = [vec, spin, vec, joint, joint, joint, pair, joint, joint, joint]
    priv = [*state, vec, spin, vec, joint, joint, one, joint, pair, com, one, one, (np.arange(8), np.ones(8))]
    return joint, stack(state), stack(priv)


def doubled(ro, cls):
    """The rollout and its mirror image, side by side."""
    import torch

    (ja, js), (sa, ss), (pa, ps) = [(torch.as_tensor(a, device=ro.reward.device), torch.as_tensor(g, dtype=torch.float32, device=ro.reward.device)) for a, g in mirrors()]
    T, n = ro.reward.shape
    out = cls(1, 1, 1, 1, 1, ro.reward.device)
    for k in ("log_prob", "reward", "done", "truncation"):
        setattr(out, k, torch.cat([getattr(ro, k)] * 2, dim=1))
    out.obs_state = torch.cat([ro.obs_state, ro.obs_state[..., sa] * ss], dim=1)
    out.obs_priv = torch.cat([ro.obs_priv, ro.obs_priv[..., pa] * ps], dim=1)
    out.raw_action = torch.cat([ro.raw_action, ro.raw_action[..., ja] * js], dim=1)
    out.last_next_priv = torch.cat([ro.last_next_priv, ro.last_next_priv[..., pa] * ps], dim=0)
    return out


def make_pool(path, n: int, seed: int, nthread: int, policies: list[str]) -> None:
    parts = [drops(n, seed, nthread), crouches(n // 2, seed + 1, nthread)]
    for i, p in enumerate(policies):
        parts.append(tumbles(n // 2, seed + 2 + i, nthread, p))
    np.savez_compressed(path, **join(*parts))


def load_pool(path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def train(args) -> None:
    import json
    import time
    from pathlib import Path

    import torch

    from .ppo import PPO, PPOConfig, Rollout

    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pool, held = load_pool(args.pool), load_pool(args.held)
    reward = Reward(**{k: float(v) for k, v in (kv.split("=") for kv in args.reward)})
    mix = {k: float(v) for k, v in (kv.split("=") for kv in args.mix)}
    cfg = PPOConfig(num_envs=args.envs, unroll_length=args.unroll, num_minibatches=args.minibatches, batch_size=args.envs // args.minibatches,
                    num_updates_per_batch=args.epochs, discounting=args.gamma, gae_lambda=0.95, learning_rate=args.lr, entropy_cost=args.entropy,
                    kl_target=args.kl, lr_min=args.lr_min, lr_max=args.lr_max, min_std=args.min_std, reward_scaling=args.reward_scale)
    (out / "config.json").write_text(json.dumps(dict(args=vars(args), reward=dataclasses.asdict(reward), ppo=dataclasses.asdict(cfg)), indent=1))
    t0 = time.time()
    env = GetUp(args.envs, pool, args.seed, args.threads, reward, mix, nsub=args.substeps, clutter=args.clutter, noise=(0.5, args.noise) if args.noise > 1 else 1.0)
    ev = GetUp(args.eval_envs, held, args.seed + 50_000, args.threads, reward)
    lying_ids = np.flatnonzero(held["kind"] != "crouch")
    prng = np.random.default_rng(1)
    picks = prng.choice(lying_ids, args.eval_envs, replace=len(lying_ids) < args.eval_envs)
    picks[: args.eval_envs // 8] = prng.choice(np.flatnonzero(held["kind"] == "crouch"), args.eval_envs // 8)
    ev2 = GetUp(args.eval_envs // 2, held, args.seed + 60_000, args.threads, reward, clutter=1.0, rounds=2) if args.clutter else None
    if ev2:
        picks2 = np.array([o[0] if o is not None else lying_ids[i] for i, o in enumerate(ev2.own)])
    agent = PPO(env.obs_size["state"], env.obs_size["privileged_state"], 14, cfg, device=args.device, seed=args.seed)
    if not args.init:  # start out nearly still, with small tries: the default's are so large that a standing robot never stays up
        with torch.no_grad():
            last = agent.policy.layers[-1]
            last.weight *= 0.1
            last.bias[14:] = float(np.log(np.expm1(args.first_std)))
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)["agent"]
        agent.policy.load_state_dict(ck["policy"])
        agent.value.load_state_dict(ck["value"])
        agent.stats_state.load_state_dict(ck["stats_state"])
        agent.stats_priv.load_state_dict(ck["stats_priv"])
        if args.keep_opt:
            agent.opt.load_state_dict(ck["opt"])
    T, n = cfg.unroll_length, cfg.num_envs
    ro = Rollout(T, n, env.obs_size["state"], env.obs_size["privileged_state"], 14, agent.device)
    dev = agent.device
    print(f"obs {env.obs_size} envs {n} steps an iteration {T * n:,} setup {time.time() - t0:.0f}s mix {dict(zip(env.names, env.mix.round(2)))}", flush=True)
    obs, best, log = env.obs, 0.0, open(out / "metrics.jsonl", "a")
    act = lambda o: agent.act_deterministic(torch.from_numpy(o).to(dev)).cpu().numpy()
    steps, t0 = 0, time.time()
    rate = {g: 0.0 for g in env.names}
    # backwards: first from the crouch alone; lying down comes in once most of those stand
    first = np.array([1.0 if g == "crouch" else 0.0 for g in env.names])
    opened = bool(args.init) or not first.any()
    if not opened:
        env.mix = first
        env._reset(np.ones(n, dtype=bool))
        env.steps[:] = env.rng.integers(0, env.episode, n)
        env.obs = env._observe()
    it = 0
    while steps < args.steps and time.time() - t0 < 60 * args.minutes:
        if it % args.eval_every == 0:
            full = evaluate(act, ev, picks)
            r = table(full)
            r["head_hit_N"] = np.percentile(full["hit"], [50, 95]).round(0).tolist()
            r["knock_N"] = np.percentile(full["knock"], [50, 95]).round(0).tolist()
            share = full["peak"] / ev.limit
            r["peak_share"] = np.percentile(share.max(axis=1), [50, 95]).round(2).tolist()
            r["knee_past_100"] = float(full["knee"].round(4))
            r["heat_Nm2s"] = float(np.median(full["i2"].sum(axis=1)).round(1))
            if ev2:
                r["cluttered"] = table(evaluate(act, ev2, picks2))["all"]
            tag = out / "latest"
            torch.save(dict(agent=agent.state_dict(), steps=steps, args=vars(args)), tag.with_suffix(".pt"))
            export(agent, tag.with_suffix(".onnx"), dict(run=out.name, steps=steps, held_back=r))
            mark = min(r["all"]["share"], r.get("cluttered", r["all"])["share"])
            if mark >= best:
                best = mark
                torch.save(dict(agent=agent.state_dict(), steps=steps, args=vars(args)), out / "best.pt")
                export(agent, out / "best.onnx", dict(run=out.name, steps=steps, held_back=r))
            log.write(json.dumps(dict(eval=r, steps=steps, wall=time.time() - t0)) + "\n")
            print(f"== EVAL {steps / 1e6:.1f}M {time.time() - t0:.0f}s stood within 8 s:", " ".join(f"{g} {v['share']:.1%}({v['n']})" + (f" {v['median_s']}s" if v["median_s"] else "") if isinstance(v, dict) else f"{g} {v}" for g, v in r.items()), flush=True)
        s0 = time.time()
        terms: dict = {}
        for t in range(T):
            o = torch.from_numpy(obs["state"]).to(dev)
            ro.obs_state[t], ro.obs_priv[t] = o, torch.from_numpy(obs["privileged_state"]).to(dev)
            a, ro.raw_action[t], ro.log_prob[t] = agent.act(o)
            obs, rew, done, trunc, tm = env.step(a.cpu().numpy().astype(np.float64))
            ro.reward[t] = torch.from_numpy(rew.astype(np.float32)).to(dev)
            ro.done[t], ro.truncation[t] = torch.from_numpy(done.astype(np.float32)).to(dev), torch.from_numpy(trunc.astype(np.float32)).to(dev)
            for k, v in tm.items():
                terms[k] = terms.get(k, 0.0) + float(v.mean()) / T
            for i, g in enumerate(env.names):
                m = env.ended["group"] == i
                if m.any():
                    rate[g] += min(m.sum() / 200.0, 1.0) * (float(env.ended["ok"][m].mean()) - rate[g])
        ro.last_next_priv[:] = torch.from_numpy(obs["privileged_state"]).to(dev)
        s1 = time.time()
        losses = agent.update(doubled(ro, Rollout))
        s2 = time.time()
        steps += T * n
        it += 1
        if not opened and rate["crouch"] > args.open_at:
            opened = True
            print(f"from the crouch {rate['crouch']:.0%} stand after {steps / 1e6:.1f}M steps: lying down comes in", flush=True)
        if opened and it % 5 == 0:  # start more often from where it still fails, and less from the crouch as that is learnt
            p = np.array([(0.15 + 1.0 - rate[g]) * mix.get(g, 1.0) for g in env.names])
            env.mix = p / p.sum()
        rec = dict(it=it, steps=steps, wall=time.time() - t0, sps=T * n / (s2 - s0), sim_s=s1 - s0, upd_s=s2 - s1, reward=float(ro.reward.mean()), rate=rate, terms=terms, **losses)
        log.write(json.dumps(rec) + "\n")
        if it % 10 == 0:
            log.flush()
            print(f"it {it} {steps / 1e6:.1f}M sps {rec['sps']:,.0f} (sim {rec['sim_s']:.1f} upd {rec['upd_s']:.1f}) rew {rec['reward']:.4f} v {losses['v_loss']:.4f} ent {losses['entropy']:.1f} lr {losses['lr']:.1e} "
                  + " ".join(f"{g}:{v:.0%}" for g, v in rate.items()) + " | " + " ".join(f"{k} {v:.4f}" for k, v in terms.items()), flush=True)
    print("done", steps, flush=True)


def export(agent, path, about: dict) -> None:
    """The policy as ONNX, with a sidecar that says what it is and how to run it."""
    import json
    from pathlib import Path

    from .export import export_onnx

    path = Path(path)
    export_onnx(agent, path)
    path.with_suffix(".json").write_text(json.dumps(dict(task="getup", controller=dict(rate=RATE, pull=PULL, lead=LEAD, tau=TAU, obs=OBS), **about), indent=1))


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pool")
    a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=6000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--threads", type=int, default=12)
    a.add_argument("--policies", nargs="*", default=[], help="walking policies (ONNX) whose falls to add")
    a = sub.add_parser("train")
    a.add_argument("--pool", required=True)
    a.add_argument("--held", required=True, help="a pool made with another seed: what it is measured on")
    a.add_argument("--out", required=True)
    a.add_argument("--envs", type=int, default=4096)
    a.add_argument("--substeps", type=int, default=5, help="physics steps in 20 ms of training (5: 4 ms each, 1.7 times as fast as the 2 ms it is measured at)")
    a.add_argument("--noise", type=float, default=2.0, help="the worst robot's sensor noise, as a multiple of NOISE (the best: half)")
    a.add_argument("--clutter", type=float, default=0.0, help="share of the robots with toys or a rug's edge under and around them")
    a.add_argument("--eval-envs", type=int, default=512)
    a.add_argument("--eval-every", type=int, default=40)
    a.add_argument("--steps", type=float, default=2e8)
    a.add_argument("--minutes", type=float, default=600)
    a.add_argument("--threads", type=int, default=12)
    a.add_argument("--device", default="cpu")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--unroll", type=int, default=24)
    a.add_argument("--minibatches", type=int, default=8)
    a.add_argument("--epochs", type=int, default=3)
    a.add_argument("--gamma", type=float, default=0.99)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--lr-min", type=float, default=3e-5)
    a.add_argument("--lr-max", type=float, default=5e-4)
    a.add_argument("--kl", type=float, default=0.012)
    a.add_argument("--entropy", type=float, default=0.002)
    a.add_argument("--min-std", type=float, default=0.05)
    a.add_argument("--first-std", type=float, default=0.25)
    a.add_argument("--reward-scale", type=float, default=0.3)
    a.add_argument("--init", default="")
    a.add_argument("--keep-opt", action="store_true")
    a.add_argument("--open-at", type=float, default=0.8, help="share standing up from the crouch at which training from lying starts")
    a.add_argument("--mix", nargs="*", default=[], metavar="GROUP=WEIGHT")
    a.add_argument("--reward", nargs="*", default=[], metavar="NAME=WEIGHT")
    args = p.parse_args()
    if args.cmd == "pool":
        make_pool(args.out, args.n, args.seed, args.threads, args.policies)
    else:
        train(args)


if __name__ == "__main__":
    main()
