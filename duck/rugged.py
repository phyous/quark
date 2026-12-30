"""Training on physics the real world may hand the robot: the ``rugged`` preset.

The stock recipe trains on a perfectly flat, level floor with one friction value, full-strength
motors and the mass the CAD model reports, each varied by about 10%. A policy trained that way
keeps its feet when the robot is 40% heavier or its gears have three
times the slack, but falls every few seconds on 5 mm lumps or a 6 degree slope.

This preset gives every training environment its own world, drawn once when the environment is
created and kept for the run:

    ground      lumps up to 12 mm tall on 4% to 25% of the floor (40% of worlds: flat)
    slope       up to 5 degrees in a random direction (40% of worlds: level)
    grip        floor friction 0.3 to 1.2 (stock: 0.6)
    softness    contact time constant 0.02 to 0.06 s (stock: 0.02; carpet and turf are slower)
    motors      torque limit 0.59 to 1.0 of the model's 3.23 N m (0.59 is the servo's datasheet
                stall torque, 1.91 N m), stiffness 0.8 to 1.2
    joints      friction 0.8 to 1.8, gear slack 1 to 2.5 times the model's half degree
    mass        whole robot 0.8 to 1.3, plus up to 150 g in the head and 300 g in the trunk
                (a bigger computer, microphones, a bigger battery)

on top of upstream's per-part randomization, with control lag 0 to 60 ms (stock: 0 to 40) and
shoves up to 1.2 m/s (stock: 1.0).

Everything in a world but what lies on its floor is a per-environment parameter of the Metal kernel
(metal_mjx/model.py param_values); the lumps, ridges and rugs are its terrain (metal_mjx/terrain.py: one
field of shapes for all environments, each with its own heights). ``make_rugged_env(backend="gpu")`` runs
the same worlds on the GPU, at more than ten times the speed. With ``backend="cpu"`` every environment owns
a full native MuJoCo model, lumps included.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from . import model as M
from .env import DuckEnv, EnvConfig, companion_config

LUMP_HEIGHT = 0.012


START_CLEAR = 0.15  # no lump within this distance of the origin, where every episode starts


START_LIFT = 0.013  # the model's start pose has the soles this far inside the floor

RUG_MAX = 0.012  # a rug's box is this thick; each world sinks it to its own rug's thickness


def rug_pattern(seed: int = 0):
    """Where the rugs of a field lie: strips 0.6 m wide every 1.2 m, at an angle and an offset drawn from the
    seed (metal_mjx.terrain.Rug). A robot that walks a metre in any direction but along them meets a lip."""
    from metal_mjx.terrain import Rug

    rng = np.random.default_rng(seed + 3000)
    a = rng.uniform(0, np.pi)
    return Rug(nx=float(np.cos(a)), ny=float(np.sin(a)), offset=float(rng.uniform(0, 1.2)), width=0.6, period=1.2, lip=0.25)


def lumpy_model(task: str, sim_dt: float, height: float = LUMP_HEIGHT, seed: int = 0, half: float = 2.0,
                cover: float = 0.25, clear: float = START_CLEAR, ridges: int = 0, rugs: bool = False,
                ridge_half: tuple = (0.025, 0.045)) -> mujoco.MjModel:
    """The task's scene with rounded lumps up to ``height`` metres tall scattered over a fraction
    ``cover`` of the floor within ``half`` metres of the origin. Each lump is the cap of a buried
    sphere, 4 to 9 cm across; the foot-contact sensors become "foot against anything on the floor
    body". The ground within ``clear`` of the origin is left free of lumps: the robot is set down
    there with its feet already on the floor, and a lump under a foot at that moment would throw it
    into the air. (Training uses ``clear=0`` and lowers the robot onto the ground from just above
    the tallest lump instead, so that it has lumps underfoot from its first step.)

    Lumps on the plane rather than a height field or tilted paving: MuJoCo collides the mesh foot
    with those through its general convex routine, which invents sideways contacts at the seams
    between level pieces, so the robot trips on ground that is in fact flat. A lump is a real
    protrusion, and the plane under it is the contact the stock recipe trains on.
    """
    spec = mujoco.MjSpec.from_file(str(M.build_scene_xml(task)))
    rng = np.random.default_rng(seed)
    floor = spec.body("floor")
    area = 0.0
    k = 0
    while height > 0 and area < cover * (2 * half) ** 2:
        a = rng.uniform(0.02, 0.045)  # radius of the lump's footprint
        h = height * rng.uniform(0.4, 1.0)
        r = (a * a + h * h) / (2 * h)
        xy = rng.uniform(-half, half, 2)
        if clear > 0 and np.linalg.norm(xy) < clear + a:
            continue
        g = floor.add_geom()
        g.name = f"lump{k}"
        g.type = mujoco.mjtGeom.mjGEOM_SPHERE
        g.size = [r, 0, 0]
        g.pos = [*xy, h - r]
        g.contype, g.conaffinity, g.priority = 1, 0, 1
        g.friction = [0.6, 0.005, 0.0001]
        area += np.pi * a * a
        k += 1
    for j in range(ridges if height > 0 else 0):
        # a door strip or a rug's edge: the cap of a buried cylinder lying on its side, about 75 mm wide, a metre long,
        # at any angle (each world then sinks it by its own amount, like the lumps)
        a = rng.uniform(*ridge_half)
        h = height * rng.uniform(0.4, 1.0)
        r = (a * a + h * h) / (2 * h)
        xy, yaw = rng.uniform(-half, half, 2), rng.uniform(0, np.pi)
        if clear > 0 and np.linalg.norm(xy) < clear + 0.6:
            continue
        g = floor.add_geom()
        g.name = f"ridge{j}"
        g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        g.size = [r, 0.6, 0]
        g.pos = [*xy, h - r]
        # the cylinder's axis (its z) laid along the floor at angle yaw: rotate 90 degrees about the horizontal axis at yaw + 90
        ax = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        g.quat = [np.cos(np.pi / 4), *(np.sin(np.pi / 4) * ax)]
        g.contype, g.conaffinity, g.priority = 1, 0, 1
        g.friction = [0.6, 0.005, 0.0001]
    if rugs:
        # rugs: thin boxes in strips (rug_pattern), RUG_MAX thick with their tops RUG_MAX proud; each world then
        # sinks them to its own rug's thickness, or out of the way (randomize_rugs)
        rug = rug_pattern(seed)
        yaw = np.arctan2(rug.ny, rug.nx)
        reach = half * np.sqrt(2) + rug.width
        for k in range(int(np.floor((-reach - rug.offset) / rug.period)), int(np.ceil((reach - rug.offset) / rug.period)) + 1):
            u = rug.offset + k * rug.period + rug.width / 2
            if abs(u) > reach:
                continue
            g = floor.add_geom()
            g.name = f"rug{k}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = [rug.width / 2, 2 * half, RUG_MAX / 2]
            g.pos = [u * rug.nx, u * rug.ny, RUG_MAX / 2]
            g.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            g.contype, g.conaffinity, g.priority = 1, 0, 1
            g.friction = [0.6, 0.005, 0.0001]
    for sen in spec.sensors:
        if sen.name.startswith("dt_contact_"):
            sen.reftype = mujoco.mjtObj.mjOBJ_BODY
            sen.refname = "floor"
    m = spec.compile()
    m.opt.timestep = sim_dt
    return m


def floor_geoms(m: mujoco.MjModel) -> np.ndarray:
    return np.flatnonzero(m.geom_bodyid == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "floor"))


_FLOOR_SETS: dict = {}  # (lumps and ridges, rugs) of a model layout; the environments' models all share one layout


def _floor_sets(m: mujoco.MjModel):
    key = (m.ngeom, hash(bytes(m.names)))
    if key not in _FLOOR_SETS:
        plane = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        fl = floor_geoms(m)
        rug = np.array([g for g in fl if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("rug")], dtype=np.int64)
        lump = np.array([g for g in fl if g != plane and g not in set(rug.tolist())], dtype=np.int64)
        _FLOOR_SETS[key] = (lump, rug)
    return _FLOOR_SETS[key]


def rug_geoms(m: mujoco.MjModel) -> np.ndarray:
    return _floor_sets(m)[1]


def lump_geoms(m: mujoco.MjModel) -> np.ndarray:
    """The lumps and ridges (everything on the floor but the plane and the rugs)."""
    return _floor_sets(m)[0]


def randomize_rugs(models: list, share: float, thick: tuple, seed: int) -> np.ndarray:
    """Give each world its rug: with probability ``share`` rugs of one thickness drawn from ``thick`` (their
    boxes sunk until that much is left), otherwise none. Returns the thicknesses (0: no rug). Drawn from a
    stream of its own, so that the rest of a world is the same with rugs and without."""
    rng = np.random.default_rng(seed + 3001)
    draws = rng.random((len(models), 2))  # (world by world, so that the first worlds of a larger batch are the same)
    out = np.where(draws[:, 0] < share, thick[0] + (thick[1] - thick[0]) * draws[:, 1], 0.0)
    for m, t in zip(models, out):
        rugs = rug_geoms(m)
        if len(rugs):
            m.geom_pos[rugs, 2] = t - RUG_MAX / 2 if t > 0 else -1.0
    return out


# Ranges for one world. "wide" is the full list in the module docstring. A policy that has only
# seen the stock physics falls ten times as often in those worlds, and fine-tuning in them made it
# worse everywhere (two runs of 50M steps). "near" stays close to the robot we intend to build on
# the ground it will be examined on, and is what the released body was trained with.
RANGES = {
    "wide": dict(flat=0.4, level=0.4, slope=5.0, grip=(0.3, 1.2), soft=(0.02, 0.06), torque=(0.59, 1.0), gain=(0.8, 1.2),
                 joint_friction=(0.8, 1.8), backlash=(1.0, 2.5), mass=(0.8, 1.3), head_kg=0.15, trunk_kg=0.30),
    "near": dict(flat=0.4, level=0.5, slope=3.0, grip=(0.5, 1.0), soft=(0.02, 0.05), torque=(0.59, 1.0), gain=(0.9, 1.1),
                 joint_friction=(0.9, 1.4), backlash=(1.0, 2.0), mass=(0.9, 1.15), head_kg=0.12, trunk_kg=0.28),
    # One robot rather than a family: the build sheet's (quark/hardware.py "companion": 100 g more in the
    # head, 250 g in the trunk, servos at their datasheet stall torque), on level ground between a hard floor and lawn.
    "build": dict(flat=0.3, level=0.7, slope=2.0, grip=(0.6, 1.0), soft=(0.02, 0.06), torque=(0.56, 0.66), gain=(0.95, 1.05),
                  joint_friction=(0.9, 1.2), backlash=(1.0, 1.5), mass=(0.95, 1.05), head_kg=(0.08, 0.12), trunk_kg=(0.20, 0.30)),
    # The build's robot again, with what v4 was still weak at added to its worlds: slopes, polished floors, control lag.
    "build2": dict(flat=0.3, level=0.5, slope=4.0, grip=(0.3, 1.0), soft=(0.02, 0.06), torque=(0.56, 0.66), gain=(0.95, 1.05),
                   joint_friction=(0.9, 1.2), backlash=(1.0, 1.5), mass=(0.95, 1.05), head_kg=(0.08, 0.12), trunk_kg=(0.20, 0.30)),
    # The robot of the parts list (hardware/inertials.json): every body's mass, centre of mass and inertia
    # are set from the parts bolted to it before a world is drawn, so only what is uncertain is varied: print density
    # and loose wiring (mass 0.95 to 1.06, up to 30 g more in the head, 60 g in the trunk) and the servos.
    "parts": dict(flat=0.3, level=0.7, slope=2.0, grip=(0.6, 1.0), soft=(0.02, 0.06), torque=(0.56, 0.66), gain=(0.95, 1.05),
                  joint_friction=(0.9, 1.2), backlash=(1.0, 1.5), mass=(0.95, 1.06), head_kg=(0.0, 0.03), trunk_kg=(0.0, 0.06),
                  inertials=True),
}
# The parts-list robot again, for what generation 12 was still short of: lawn (most worlds have lumps and soft ground),
# a battery that sags (servo torque from 1.6 to 2.2 N m: 6.4 to 8.4 V on a servo rated at 7.4 V), and motors that run hot
# (the effort penalty is five times upstream's, to bring the knees' torque down).
RANGES["parts2"] = dict(flat=0.15, level=0.7, slope=2.0, grip=(0.6, 1.0), soft=(0.03, 0.06), torque=(0.50, 0.68), gain=(0.9, 1.1),
                        joint_friction=(0.9, 1.2), backlash=(1.0, 1.5), mass=(0.95, 1.06), head_kg=(0.0, 0.03), trunk_kg=(0.0, 0.06),
                        inertials=True, cfg=dict(scale_torques=-5.0e-3))
# A house, for the parts-list robot: hard floors from polished tile to rug (friction 0.3 to 1.0, mostly hard, sometimes
# as soft as a rug), no slopes, and toys underfoot (sparse rigid lumps up to 25 mm on 2 to 10% of the floor; 30% of
# worlds have a clear floor). Battery sag as in "parts2". The effort penalty is twenty times that of "parts2", which
# was too small to change anything (knees at 1.50 N m RMS before and after 92M steps): at -0.1 the walking gait's
# torque costs about half of what tracking the commanded speed earns.
RANGES["home"] = dict(flat=0.3, level=1.0, slope=0.0, grip=(0.3, 1.0), soft=(0.02, 0.045), torque=(0.50, 0.68), gain=(0.9, 1.1),
                      joint_friction=(0.9, 1.2), backlash=(1.0, 1.5), mass=(0.95, 1.06), head_kg=(0.0, 0.03), trunk_kg=(0.0, 0.06),
                      inertials=True, lump_height=0.025, lump_share=(0.08, 0.4), cfg=dict(scale_torques=-0.1))
# The house again, for the expected robot (servos as measured on real units: the model's torque, less battery sag) and
# the high-step gait: door strips and rug edges as ridges among the toys, a reward for lifting the swing foot, a taller
# stand, and the hottest servo's heating in the reward (duck/env.py _home_rewards).
# In half of its worlds the floor also has rugs 3 to 10 mm thick, in strips (rug_pattern): the house's is 5 mm.
RANGES["home2"] = dict(RANGES["home"], torque=(0.80, 1.05), gain=(0.85, 1.15), joint_friction=(0.9, 4.0), ridges=8,
                       rug=dict(share=0.5, thick=(0.003, 0.010)),
                       cfg=dict(scale_torques=-0.01, scale_clearance=4.0, clearance_target=0.02, stand_crouch=0.5, scale_heat=-1.0,
                                heat_sustainable=1.0, scale_tracking_lin_vel=4.0))
# The same house with door strips to meet: 60 ridges in the field instead of 8. In "home2" a robot crosses a ridge
# that is still proud of its world's floor about once in ten episodes; here in most episodes.
RANGES["home3"] = dict(RANGES["home2"], ridges=60)
# The door strip is not a lift problem but a slope problem: a foot set down on its rounded side stands toe-up, the body
# is tipped back and falls (legs trained in "home3" cross the house's strip 0 times in 8 and manage a gentle 11 mm hump
# 300 mm wide only 5 times in 8). So: half the worlds on a slope of up to 7 degrees, and ridges from door-strip width
# up to wide humps, so that a foot meets every tilt between flat and the strip's side.
RANGES["home4"] = dict(RANGES["home3"], level=0.5, slope=7.0, ridge_half=(0.03, 0.16))


# The robot that will be ordered, in the same house (hardware/inertials.json build "home-12v", hardware.py
# "home_12v"): 12 V STS3215 servos on three cells. Strength follows the pack from full to nearly empty (12.6 to 9 V);
# friction covers the constant part and, from above, the part that grows with load. The second objective (duck/env.py:
# speed judged fairly, soft landings, a still trunk), faster and harder commands than before, harder shoves.
RANGES["order"] = dict(RANGES["home4"], torque=(0.76, 1.06), gain=(0.78, 1.15), joint_friction=(0.8, 3.0), inertials_build="home-12v", stops=True,
                       joint=dict(kp=19.65, damping=0.66, frictionloss=0.137, armature=0.0251),
                       cfg=dict(max_motor_velocity=4.92, stand_crouch=0.5, stand_prob=0.2, cmd_mix=True,
                                lin_vel_x=(-0.15, 0.30), lin_vel_y=(-0.15, 0.15), ang_vel_yaw=(-1.8, 1.8),
                                push_magnitude_range=(0.1, 1.4), push_interval_range=(3.0, 8.0),
                                track_filter=0.3, random_phase=True, steady_lag=True, reward_floor=-50.0, scale_alive=10.0, scale_tracking_lin_vel=10.0, scale_tracking_ang_vel=6.0,
                                scale_imitation=0.6, scale_torques=0.0, scale_power=-0.05, scale_heat=-0.5, heat_sustainable=1.0,
                                scale_impact=-100.0, scale_shake=-1.5, scale_slip=-3.0, scale_clearance=3.0, clearance_target=0.016))


# The robot as people will build it (2026-12-22; build tolerances): the same house, the 12 V servo as it was measured, at its
# own firmware gain of 32. 39.3 N m/rad; the motor's own braking (kt^2/R = 1.33 N m s/rad) counts inside its torque limit instead of beside
# it; friction grows with the load through the gears (Rhoban's identification of this servo, BAM M4: hardware/behaviour.json). "order" has half
# the gain and half the damping, but damping does not halve with the gain. Around those numbers, what a careful amateur gets wrong: joint
# zeros and the balance sensor's tilt (Disney and ToddlerBot measured 1.1 to 1.3 degrees with a jig), motors that differ by 8%, up to twice
# the gears' play, 0 to 60 ms of delay (mostly 20 or 40), foot switches late, wrong now and then, or dead, pushes at the head and off the middle.
RANGES["built"] = dict(RANGES["order"], torque=(0.76, 1.06), gain=(0.80, 1.12), joint_friction=(0.8, 1.6), backlash=(1.0, 2.0),
                       joint=dict(kp=39.31, damping=0.0474, frictionloss=0.137, armature=0.0251, back_emf=2.249**2 / 3.79),
                       # (the supply does not sag and the windings do not warm: strength is drawn above, as for "order")
                       servo=dict(load_friction=0.0910, friction_stribeck=0.0758, load_friction_stribeck=0.0, dtheta_stribeck=1.0, alpha=1.887,
                                  kt=2.249, r_ohm=3.79, r_int=0.0, rated_v=8.4, wh=1e9, c_th=1e9, ambient=25.0),
                       load_friction=(0.75, 1.25), zero=(0.4, 2.0), uneven=0.08,
                       cfg=dict(RANGES["order"]["cfg"], servo_model=True, heat_by_torque=True, action_max_delay=4, lag_share=(0.2, 0.35, 0.3, 0.15),
                                imu_tilt=1.5, imu_hold=0.005, switch_late=0.5, switch_wrong=0.005, switch_dead=(0.06, 0.04),
                                push_head=0.3, push_side=0.05, push_lean=0.2, robot_obs=True))


# The body of Quark's generation 20 ("slim", 2.34 kg), which has no switches in its soles: on four robots in five the legs get the robot's own
# guess of touch from its servos' load; the rest have switches, late, wrong or dead as above, so that they do not learn one guess's habits by heart.
RANGES["slim"] = dict(RANGES["built"], inertials_build="slim", com_m=0.005,
                      # (delay as Quark's robot/ measures it in its own loop, through the emulated wires: 15 ms and the servo's filter, on a slow
                      # board 35; and the servo's aim moves to its order at 3,400 counts a second at most, instead of jumping there)
                      cfg=dict(RANGES["built"]["cfg"], touch_guess=0.8, lag_share=(), lag_ms=((0.10, 0, 12), (0.65, 12, 28), (0.20, 28, 50), (0.05, 50, 60)), servo_ramp=5.2))
# The same with a second pack in the trunk (generation 21; hardware/inertials.json build "slim-2pack")
RANGES["slim2p"] = dict(RANGES["slim"], inertials_build="slim-2pack")
# To measure in, not to train in (duck/walk_test.py): quark/built.py's robots and its bumps, on the GPU. Its floors are these worlds' (toys,
# strips and rugs lie thicker than in Quark's living room, so its metres a fall are fewer; what counts is one policy against another).
RANGES["built_test"] = dict(RANGES["built"], level=0.0, slope=1.0, grip=(0.3, 0.9), torque=(0.86, 1.02), gain=(0.86, 1.02), joint_friction=(0.95, 1.05), backlash=(1.0, 2.0), ridges=8,
                            zero=(1.5, 1.5), uneven=0.10, load_friction=(1.0, 1.0),
                            cfg=dict(RANGES["built"]["cfg"], lag_share=(0.0, 0.5, 0.5), imu_tilt=2.0, imu_hold=0.0, switch_late=1.0, switch_wrong=0.0, switch_dead=(0.0, 0.0),
                                     push_head=0.0, push_side=0.0, push_lean=0.0, robot_obs=False, push_magnitude_range=(0.3, 0.6), push_interval_range=(15.0, 25.0)))
# the same worlds with nothing built wrong: level sensor, zeros within a degree, prompt
RANGES["built_ideal"] = dict(RANGES["built_test"], level=1.0, slope=0.0, zero=(1.0, 1.0), uneven=0.0, backlash=(1.0, 1.0), grip=(0.33, 0.6),
                             cfg=dict(RANGES["built_test"]["cfg"], lag_share=(1.0, 1.0, 1.0), imu_tilt=0.0, switch_late=0.0))


for _k in ("test", "ideal"):
    RANGES[f"slim_{_k}"] = dict(RANGES[f"built_{_k}"], inertials_build="slim", cfg=dict(RANGES[f"built_{_k}"]["cfg"], touch_guess=1.0, touch_bias=0.0, servo_ramp=5.2))


def change_worlds(ranges: str, changes: list[str]) -> None:
    """``KEY=VALUE`` settings of RANGES[ranges] for one run (the trainer's and the tests' --world), e.g. slippery=[0.35,0.25,0.42]."""
    tup = lambda v: tuple(tup(x) for x in v) if isinstance(v, list) else v
    RANGES[ranges] = dict(RANGES[ranges], **{k: tup(json.loads(v)) for k, v in (kv.split("=", 1) for kv in changes)})


def _inertials_path() -> Path:
    """Use this checkout's hardware model unless a study pins its own."""
    return Path(os.environ.get("DUCK_INERTIALS") or
                Path(__file__).resolve().parents[1] / "hardware/inertials.json")


INERTIALS = _inertials_path()

# The servo in the loop (EnvConfig.servo_model, GPU backend): the house again, with the servos' strength no longer
# drawn but computed. Supply voltage comes from a battery at 15% to 100% charge sagging under the robot's own
# current, the windings start an episode anywhere between room temperature and their 70 C cut-out (15% weaker
# there), and gearbox friction grows with the load (Rhoban's BAM fit M4, varied by a quarter, which is the spread
# between BAM's fits). "servo": servos as identified on real units (3.35 N m at 7.4 V, 1.18 N m/A, 2.48 ohm);
# "servo-datasheet": as the datasheet has them (1.91 N m, 0.765 N m/A, 2.96 ohm). Winding heat is penalised.
_SERVO_CFG = dict(scale_torques=-0.1, servo_model=True, servo_soc=(0.15, 1.0), servo_temp=(25.0, 70.0), scale_servo_heat=-0.05)
RANGES["servo"] = dict(RANGES["home"], torque=(3.35 / 3.23, 3.35 / 3.23), servo=dict(kt=1.1776, r_ohm=2.4787), load_friction=(0.75, 1.25),
                       cfg=_SERVO_CFG)
RANGES["servo-datasheet"] = dict(RANGES["home"], torque=(1.91 / 3.23, 1.91 / 3.23), servo=dict(), load_friction=(0.75, 1.25), cfg=_SERVO_CFG)


def apply_inertials(m: mujoco.MjModel, data: dict, base: mujoco.MjModel) -> None:
    """Set every body's mass, centre of mass and inertia from a parts list (per-body totals as written by
    the parts list), keeping this environment's own variation (``m`` against ``base``) on top."""
    for name, b in data["bodies"].items():
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if i < 0:
            continue
        vary = float(m.body_mass[i] / base.body_mass[i]) if base.body_mass[i] > 0 else 1.0
        shift = m.body_ipos[i] - base.body_ipos[i]
        m.body_mass[i] = b["mass_kg"] * vary
        m.body_ipos[i] = np.asarray(b["com_m"]) + shift
        w, v = np.linalg.eigh(np.asarray(b["inertia_kgm2"], dtype=np.float64))
        if np.linalg.det(v) < 0:
            v[:, 2] *= -1
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(v).ravel())
        m.body_inertia[i] = np.maximum(w, 1e-9) * vary
        m.body_iquat[i] = q


def apply_joint(m: mujoco.MjModel, joint: dict, base: mujoco.MjModel) -> None:
    """Another servo in every joint: its position gain, damping, constant friction and rotor inertia, with this
    environment's own variation (``m`` against ``base``) kept on top as a ratio (as Quark's hardware.apply does)."""
    a = np.arange(m.nu)
    dofs = m.jnt_dofadr[m.actuator_trnid[a, 0]]
    gain = m.actuator_gainprm[a, 0] / base.actuator_gainprm[a, 0] * joint["kp"]
    m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1] = gain, -gain
    m.dof_damping[dofs] = joint["damping"]
    if joint.get("back_emf"):  # inside the limit on the motor's torque
        m.actuator_biasprm[a, 2] = -joint["back_emf"]
    m.dof_frictionloss[dofs] = m.dof_frictionloss[dofs] / np.maximum(base.dof_frictionloss[dofs], 1e-9) * joint["frictionloss"]
    m.dof_armature[dofs] = m.dof_armature[dofs] / np.maximum(base.dof_armature[dofs], 1e-9) * joint["armature"]


def randomize_world(m: mujoco.MjModel, rng: np.random.Generator, height: float = LUMP_HEIGHT, ranges: str = "wide",
                    field_lumps: int = 0) -> dict:
    """Draws one world (see the module docstring) and writes it into ``m``. Returns what was drawn.
    ``field_lumps``: ``m`` has a bare floor, and the world's lumps are those of a field of this many shapes kept
    elsewhere (the Metal kernel's terrain): which of them are gone is drawn as for a model that has them, and
    returned as ``gone``."""
    r = RANGES[ranges]
    w = {}
    # ground: sink the lumps (a lump sunk by its own height is gone), and remove some altogether
    lumps = lump_geoms(m)
    flat = rng.random() < r["flat"]
    w["lumps"] = 0.0 if flat else rng.uniform(0.002, height)
    w["lump_share"] = 0.0 if flat else rng.uniform(*r.get("lump_share", (0.15, 1.0)))  # of the quarter of the floor the model covers
    if len(lumps):
        m.geom_pos[lumps, 2] -= height - w["lumps"]
        gone = rng.random(len(lumps)) > w["lump_share"]
        m.geom_pos[lumps[gone], 2] -= 1.0
    elif field_lumps:
        w["gone"] = rng.random(field_lumps) > w["lump_share"]
    w["slope"] = 0.0 if rng.random() < r["level"] else rng.uniform(0.0, r["slope"])
    a, d = np.radians(w["slope"]), rng.uniform(0, 2 * np.pi)
    m.opt.gravity[:] = [9.81 * np.sin(a) * np.cos(d), 9.81 * np.sin(a) * np.sin(d), -9.81 * np.cos(a)]
    fl = floor_geoms(m)
    w["grip"] = rng.uniform(*r["grip"])
    if r.get("slippery"):  # (share, from, to): that share of the floors is slippery
        u = np.random.default_rng(int(1e9 * w["grip"])).random(2)
        w["grip"] = float(r["slippery"][1] + (r["slippery"][2] - r["slippery"][1]) * u[1]) if u[0] < r["slippery"][0] else w["grip"]
    m.geom_friction[fl, 0] = w["grip"]
    w["soft"] = rng.uniform(*r["soft"])
    m.geom_solref[fl, 0] = w["soft"]
    # motors and joints
    w["torque"] = rng.uniform(*r["torque"])
    m.actuator_forcerange[:] *= w["torque"]
    w["gain"] = rng.uniform(*r["gain"])
    m.actuator_gainprm[:, 0] *= w["gain"]
    m.actuator_biasprm[:, 1] *= w["gain"]
    w["joint_friction"] = rng.uniform(*r["joint_friction"])
    for i in range(m.nu):
        m.dof_frictionloss[m.jnt_dofadr[m.actuator_trnid[i, 0]]] *= w["joint_friction"]
    w["backlash"] = rng.uniform(*r["backlash"])
    for j in range(m.njnt):
        if "backlash" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""):
            m.jnt_range[j] *= w["backlash"]
    # mass
    w["mass"] = rng.uniform(*r["mass"])
    m.body_mass[:] *= w["mass"]
    m.body_inertia[:] *= w["mass"]
    for body, key in (("head_assembly", "head_kg"), ("trunk_assembly", "trunk_kg")):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        lo, hi = r[key] if isinstance(r[key], tuple) else (0.0, r[key])
        w[key] = rng.uniform(lo, hi)
        s = (m.body_mass[b] + w[key]) / m.body_mass[b]
        m.body_mass[b] *= s
        m.body_inertia[b] *= s
    return w


def rugged_config(ranges: str = "wide", **overrides) -> EnvConfig:
    """The companion command mix; with the wide ranges also longer control lag and harder shoves."""
    base = dict(action_max_delay=4, push_magnitude_range=(0.1, 1.2)) if ranges == "wide" else {}
    if ranges == "build2":
        base = dict(action_max_delay=4)  # control lag of 0 to 60 ms
    base.update(RANGES[ranges].get("cfg", {}))
    base["clean_reset"] = True  # a fallen robot restarts cleanly, so one fall is one fall (see EnvConfig.clean_reset)
    base["head_clearance"] = True  # only head poses the real head can reach (duck/clearance.py)
    base.update(overrides)
    return companion_config(**base)


def apply_worlds(models: list, base: mujoco.MjModel, ranges: str, seed: int, height: float | None = None,
                 field: mujoco.MjModel | None = None) -> list[dict]:
    """Draw one world per model (the environments' models, already randomized as upstream does) and write it in:
    the parts-list inertials where the ranges ask for them, then ``randomize_world``. Returns what was drawn.
    ``field``: the models have bare floors, and what lies on the worlds' floors is this ``lumpy_model``'s shapes
    (``floor_terrain``): the worlds drawn are those of models that have them."""
    height = RANGES[ranges].get("lump_height", LUMP_HEIGHT) if height is None else height
    rng = np.random.default_rng(seed + 1000)
    if RANGES[ranges].get("inertials"):
        data = json.loads(INERTIALS.read_text())
        if RANGES[ranges].get("inertials_build"):
            data = dict(bodies=data["builds"][RANGES[ranges]["inertials_build"]])
        for m in models:
            apply_inertials(m, data, base)
    if RANGES[ranges].get("joint"):
        for m in models:
            apply_joint(m, RANGES[ranges]["joint"], base)
    n_field = len(lump_geoms(field)) if field is not None else 0
    worlds = [randomize_world(m, rng, height=height, ranges=ranges, field_lumps=n_field) for m in models]
    if RANGES[ranges].get("zero") or RANGES[ranges].get("uneven"):
        built_by_hand(models, base, RANGES[ranges], seed)
    rug = RANGES[ranges].get("rug")
    if rug and len(rug_geoms(base if field is None else field)):
        for w, t in zip(worlds, randomize_rugs(models, rug["share"], rug["thick"], seed)):
            w["rug"] = float(t)
    return worlds


def built_by_hand(models: list, base: mujoco.MjModel, r: dict, seed: int) -> None:
    """Joint zeros and motors as a builder leaves them, from a stream of their own: each robot has its own care (degrees rms between
    ``zero``'s two numbers, instead of upstream's even 1.7 either way), and each motor its own gain and strength (rms share ``uneven``)."""
    rng = np.random.default_rng(seed + 3007)
    a = np.arange(base.nu)
    q = base.jnt_qposadr[base.actuator_trnid[a, 0]]
    for m in models:
        n, care = rng.normal(size=(3, base.nu)), rng.uniform(*r["zero"])
        m.qpos0[q] = base.qpos0[q] + np.radians(care) * np.clip(n[0], -2.5, 2.5)
        k, f = np.clip(1.0 + r["uneven"] * n[1:], 0.7, 1.3)
        m.actuator_gainprm[a, 0] *= k
        m.actuator_biasprm[a, 1] *= k
        m.actuator_forcerange[a] *= f[:, None]
        if r.get("com_m"):  # cables, screws and prints: the middle of the trunk is not quite where the parts list has it
            m.body_ipos[m.body("trunk_assembly").id] += r["com_m"] * np.random.default_rng([seed, int(1e6 * care)]).normal(size=3)


def floor_terrain(field: mujoco.MjModel, worlds: list[dict], seed: int, height: float, ntc: int = 4):
    """What lies on the floors of a batch of worlds, for the Metal kernel (metal_mjx.terrain.Terrain): the lumps
    and ridges of ``field`` (a ``lumpy_model``) at each world's heights, and its rugs. ``worlds``: as drawn by
    ``apply_worlds(..., field=field)`` with the same seed. A native MuJoCo environment keeps a copy of the field's
    thousand geoms per world (3 MB each); the kernel keeps the field once and a row of heights per world."""
    from metal_mjx import terrain as TR

    top = TR.from_models(field, [field])  # the shapes, and their heights before any world sinks them
    assert np.array_equal(np.array(top.geoms), lump_geoms(field))
    sink = np.array([height - w["lumps"] for w in worlds])
    gone = np.stack([w["gone"] for w in worlds]) if len(top.shapes) else np.zeros((len(worlds), 0), dtype=bool)
    heights = top.heights[0][None, :] - sink[:, None] - 1.0 * gone
    has_rugs = len(rug_geoms(field)) > 0
    thick = np.array([w.get("rug", 0.0) for w in worlds]) if has_rugs else None
    return TR.Terrain(shapes=top.shapes, heights=heights, ntc=ntc, rug=rug_pattern(seed) if has_rugs else None, rug_height=thick)


def floor_reference(env: DuckEnv) -> None:
    """Where a standing sole is, for the clearance reward (DuckEnv._foot_z0): the height of the foot's site above
    the underside of its sole, from the model. (The task takes it from the feet in contact at its first step.
    That is right to a millimetre or two on a bare floor; in a run whose robots start from above the tallest
    lump it came out 20 mm too high, the median of feet in the air or on lumps, and a swing foot then earned
    nothing below 20 mm and the full reward only at 40.)"""
    from metal_mjx.model import _hull_vertices

    if not env.cfg.scale_clearance or env._foot_z0 is not None:
        return
    m, out = env.model, []
    d = mujoco.MjData(m)
    d.qpos[:] = env.L.home_qpos
    mujoco.mj_forward(m, d)
    for side in ("left", "right"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_bottom_tpu")
        site = m.sensor_objid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, f"{side}_foot_pos")]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R = R.reshape(3, 3)
        v = _hull_vertices(m, m.geom_dataid[g])
        n = R[:, int(np.argmin(v.max(axis=0) - v.min(axis=0)))]  # the sole's normal: the hull's thin axis
        n = n if (d.xmat[m.geom_bodyid[g]].reshape(3, 3) @ n)[2] > 0 else -n  # pointing up when the robot stands
        out.append(float(n @ m.site_pos[site] - ((m.geom_pos[g] + v @ R.T) @ n).min()))
    env._foot_z0 = float(np.mean(out))


def _real_stops(models: list, seed: int) -> None:
    from .stops import apply_stops

    rng = np.random.default_rng(seed + 3000)
    for m in models:
        apply_stops(m, rng)


def make_rugged_env(task: str, num_envs: int, cfg: EnvConfig | None = None, seed: int = 0,
                    nthread: int | None = None, ranges: str = "wide", backend: str = "cpu", lumps: bool = True,
                    device: str = "metal") -> DuckEnv:
    """``backend="cpu"``: native MuJoCo, every world with its lumps, ridges and rugs (``lumps=False``: the same
    worlds on a flat floor). ``backend="gpu"``: the same in the Metal kernel, task logic included
    (duck/gpu_env.py), with what lies on the floor as the kernel's terrain; the draws are the same as the CPU
    backend's for the same seed. ``backend="metal"``: the kernel's physics under the numpy task logic, on a
    flat floor. ``device="cpu"``: the GPU backend's kernel compiled for the CPU (tests)."""
    cfg = cfg or rugged_config(ranges)
    height = RANGES[ranges].get("lump_height", LUMP_HEIGHT)
    r = RANGES[ranges]
    lumps = lumps and backend in ("cpu", "gpu")
    model = lumpy_model(task, cfg.sim_dt, height=height, seed=seed, clear=0.0, ridges=r.get("ridges", 0), rugs="rug" in r,
                        ridge_half=r.get("ridge_half", (0.025, 0.045))) if lumps else None
    if backend == "gpu":  # (its environments' own models keep bare floors: ``model`` is the field their terrain is taken from)
        from .gpu_env import GpuDuckEnv

        from metal_mjx.model import WIDE_PATCH, ServoParams

        def setup(env):
            env.worlds = apply_worlds(env.models, env.model, ranges, seed, field=model)
            if r.get("stops"):
                _real_stops(env.models, seed)
            if r.get("joint"):
                # what the reward takes the winding's torque from (with ``back_emf`` the motor's force is the winding's own)
                env._damping[:] = 0.0 if r["joint"].get("back_emf") else r["joint"]["damping"]
            if lumps:
                env.terrain = floor_terrain(model, env.worlds, seed, height)
                floor_reference(env)
            # soles on the floor rather than in it, or, with things on the floor, above the tallest of them
            env.start_lift = START_LIFT + (height if lumps else 0.0)
            if "servo" in r:  # each environment's own servos: the gearbox's load friction is drawn per robot
                srng = np.random.default_rng(seed + 2000)
                base = ServoParams(**{**r["servo"], **(cfg.servo or {})})
                env.servo_params = [dataclasses.replace(base, load_friction=base.load_friction * srng.uniform(*r["load_friction"]))
                                    for _ in range(env.n)]

        # soft floors: every penetrating vertex of a sole is a contact candidate, as in native MuJoCo
        return GpuDuckEnv(task, num_envs, cfg, seed=seed, nthread=nthread, setup=setup, patch=WIDE_PATCH, device=device)
    if backend not in ("cpu", "metal"):
        raise ValueError(f"unknown backend {backend!r}")
    env = DuckEnv(task, num_envs, cfg, seed=seed, nthread=nthread, backend="cpu", model=model)
    env.worlds = apply_worlds(env.models, env.model, ranges, seed)
    if r.get("stops"):
        _real_stops(env.models, seed)
    if r.get("joint"):
        env._damping[:] = 0.0 if r["joint"].get("back_emf") else r["joint"]["damping"]
    if lumps:
        floor_reference(env)
    if backend == "metal":  # the kernel's physics under the numpy task logic (for comparisons; flat floor)
        from metal_mjx.engine import MetalEngine
        from metal_mjx.model import WIDE_PATCH

        env.engine = MetalEngine(env.model, num_envs, nsub=cfg.n_substeps, models=env.models, patch=WIDE_PATCH)
    # Lumps everywhere, also under the start: every episode begins just above the tallest lump and the robot settles
    # onto whatever is there. (Robots that start in a clear patch and wander for 20 s hardly ever cross a lump at
    # speed; a body trained that way tripped three times as often as its predecessor when walked straight across a lawn.)
    env.start_lift = START_LIFT + (height if lumps else 0.0)
    env.reset()
    return env
