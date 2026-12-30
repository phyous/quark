"""Simulated distance between falls under variations in assembly and calibration.

    python -m quark.built                                    # the legs in use, 96 robots, 8 minutes each, as built and with a jig
    python -m quark.built --legs runs/x/policy_latest.onnx --ways built ideal --robots 96 --minutes 8

Each generation as it was, on robots as built by the guide of its time (the servo at its gain of 32 for all of them):

    15          --legs assets/body_walk_v6.onnx --getup "" --roll-out 0 --ways built
    16          --legs assets/body_walk_v7.onnx --getup "" --roll-out 0 --ways built
    17, 18, 19  --legs assets/body_walk_v8.onnx --ways built                                (19: and --steer)
    20          --legs assets/body_walk_v9.onnx --build slim --touch load --one-switch --fresh-start --steer --ways built jig
    21          --legs assets/body_walk_v10.onnx --build slim2p --touch load+head --one-switch --fresh-start --steer --ways built jig     (its sealed walk of 23 December went with --touch load)
    23          the same with --ways left --left FILE, using precomputed calibration errors (not included)

quark/trials.py walks the robot of the drawings: joints zeroed to a degree, a balance sensor that sits level, a program that is never late.
Generation 18 walked 32 metres per fall there. In simulation, adding assembly errors reduced that figure to 4 metres per fall.
Each seed represents one robot, the same one in every condition, with

    joint zeros     1.5 degrees rms (0.5 with a printed jig)       Disney's and ToddlerBot's calibrations: 1.1 to 1.3
    balance sensor  2 degrees rms askew, pitch and roll (0.5 once calibrated in six poses)
    delay           20 or 40 ms from what it feels to what the motors do, the same all its life      a builder's logs: 10 ms, and 5.6 in the servo
    servos          the 12 V STS3215 as Rhoban measured it (quark/hardware.py home_12v_g32), each 10% rms stronger or weaker, stiffer or softer
    gears           up to twice the play
    foot switches   close at 1.5 N, and are read a step late
    speed it feels  from its encoders' 12 bits and its gyro through the legs of the drawings, not from the simulator
    floor           grip 0.3 to 0.9, up to 1 degree of slope
    battery         35 to 95% full;  trunk's balance 5 mm rms off

The sizes are the critic's estimates, and its own weak point: halve them all and generation 18 walks twice as far. When a robot has been built, its
measurements go here. No ceiling, and standing still scores nothing.

Seeds from 45000 are for development. The ones from 60000 are sealed (--sealed): only for a frozen generation, once. A list of faults nobody tunes on can go
with them (--faults FILE, a JSON list of settings of ``Robot``, e.g. [{"switch": "open"}, ...]; robot n gets fault n modulo the list). The list is
kept by whoever measures; it is not in this repository, and whoever trains legs does not read it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIRST, SEALED = 45_000, 60_000
R = np.radians


@dataclasses.dataclass
class Robot:
    """One robot's differences from the drawing. Everything at its default: the robot of quark/trials.py."""

    build: str = "home_12v"  # quark/hardware.py: with the servo as assumed until generation 19, or as measured at a gain of 32 or 16
    zero: float | None = None  # degrees rms: each joint's zero (None: the simulator's own draw, even over 1.7 degrees either way)
    imu: float = 0.0  # degrees rms, each of pitch and roll: how the balance sensor sits
    lag: float | None = None  # steps of 20 ms from the policy to the servo, the same all the time (None: 0, 1 or 2, anew at every step)
    odo: bool = False  # the trunk's speed worked out from encoders and gyro, as the robot has to
    switch_n: float = 0.0  # N on a sole before its switch closes (and it is read a step late); 0: any touch, at once
    switch: str = ""  # "open": the left switch never closes; "shut": it never opens
    strength: float = 1.0  # every servo's
    uneven: float = 0.0  # each servo's own gain and strength, rms share
    slack: float = 1.0  # play in the gears, times half a degree
    friction: float = 1.0  # in the joints
    grip: float | None = None  # of every floor
    slope: float = 0.0  # degrees
    soc: float = 0.9
    com_mm: float = 0.0  # the trunk's middle, rms each way
    left: dict | None = None  # what is left of its errors, joint by joint, instead of draws: a row of calibration errors
    glitch: float = 0.0  # bad samples a second from the balance sensor: one number of the six at full scale for a step
    guard: bool = True  # and a program that throws them away and uses the last good sample again


def built(seed: int, zero: float = 1.5, imu: float = 2.0, size: float = 1.0, build: str = "home_12v_g32", lags=(1, 2), **kw) -> Robot:
    """One home-built robot. ``size`` scales its builder's errors."""
    u = np.random.default_rng([seed, 2026]).uniform(size=8)
    a = dict(build=build, zero=size * zero, imu=size * imu, lag=int(lags[int(u[0] * len(lags))]), uneven=0.10 * size, odo=True, switch_n=1.5, slack=1.0 + size * u[1],
             grip=0.30 + 0.6 * u[2], slope=size * u[3], soc=0.35 + 0.6 * u[4], com_mm=5.0 * size)
    a.update(kw)
    return Robot(**a)


def LEFT(seed: int) -> dict:
    """This robot's line in the file of QUARK_LEFT."""
    return next(r for r in json.loads(Path(os.environ["QUARK_LEFT"]).read_text()) if r["seed"] == seed)


JIG = dict(zero=0.5, imu=0.5)  # a printed zeroing jig, and the balance sensor calibrated in six poses
WAYS = {
    "built": lambda k: built(k),
    "jig": lambda k: built(k, **JIG),
    "left": lambda k: dataclasses.replace(built(k), left=LEFT(k)),  # as each came out of its own setting up (--left FILE): since generation 23 by its joints' own ends
    "eye": lambda k: built(k, imu=0.5),  # the balance sensor levelled, the joints zeroed by eye instead of on the stand
    "ideal": lambda k: Robot(),  # the robot of quark/trials.py
    "drawn": lambda k: Robot(build="home_12v_g32"),  # the same with the servo as measured, and nothing else wrong
    "half": lambda k: built(k, size=0.5),
    "half_more": lambda k: built(k, size=1.5),
    "g16": lambda k: built(k, build="home_12v_g16"),  # what the guide told its builder to set until 2026-12-22, noon
    "g16jig": lambda k: built(k, build="home_12v_g16", **JIG),
    "late": lambda k: built(k, lags=(2, 3)),
    "quick": lambda k: built(k, lags=(0, 1)),
    "open": lambda k: built(k, switch="open"),
    "shut": lambda k: built(k, switch="shut"),
    "guarded": lambda k: built(k, glitch=1 / 3.5),
    "bare": lambda k: built(k, glitch=1 / 3.5, guard=False),
}


def fit(b, robot: Robot, seed: int):
    """Make body ``b`` (built as ``robot.build``) that robot."""
    env, m, L = b.env, b.env.models[0], b.env.L
    rng = np.random.default_rng([seed, 4242])
    n_zero, n_imu, n_gain, n_str, n_com = rng.normal(size=14), rng.normal(size=2), rng.normal(size=14), rng.normal(size=14), rng.normal(size=3)
    if robot.zero is not None:
        m.qpos0[L.actuator_qpos_adr] = env.model.qpos0[L.actuator_qpos_adr] + R(robot.zero) * np.clip(n_zero, -2.5, 2.5)
        if robot.left:  # (what its program takes for the zero is that much too far: the joint seems to stand as much too short)
            e = {**robot.left["zeros"], **robot.left["neck"]}
            m.qpos0[L.actuator_qpos_adr] = env.model.qpos0[L.actuator_qpos_adr] - R(np.array([e.get(n, 0.0) for n in L.actuator_names]))
    if robot.imu:
        s = m.site("imu").id
        askew = (-robot.left["tilt"][1], robot.left["tilt"][0]) if robot.left else robot.imu * np.clip(n_imu, -2.5, 2.5)
        for axis, deg in zip(([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]), askew):
            q, out = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(q, np.array(axis), R(deg))
            mujoco.mju_mulQuat(out, m.site_quat[s], q)
            m.site_quat[s] = out
        m.site_sameframe[s] = 0
    m.body_ipos[m.body("trunk_assembly").id] += 0.001 * robot.com_mm * n_com
    if robot.lag is not None:
        b.delay(20.0 * robot.lag)
    b._base_force = b._base_force * (robot.strength * np.clip(1 + robot.uneven * n_str, 0.4, 1.6))[:, None]
    b._base_gain = b._base_gain * np.clip(1 + robot.uneven * n_gain, 0.4, 1.6)
    if robot.friction != 1.0:
        m.dof_frictionloss[np.asarray(L.actuator_dof_adr)] *= robot.friction
        env.friction = None if env.friction is None else env.friction * robot.friction
    for j in range(m.njnt):
        if "backlash" in m.joint(j).name:
            m.jnt_range[j] *= robot.slack
    if robot.grip is not None:
        m.geom_friction[[g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("floor").id], 0] = robot.grip
        b._lumps.follow = lambda x, y: None  # (which would give each surface its own grip again)
    if robot.slope:
        a, way = R(robot.slope), rng.uniform(-math.pi, math.pi)
        m.opt.gravity[:] = [9.81 * math.sin(a) * math.cos(way), 9.81 * math.sin(a) * math.sin(way), -9.81 * math.cos(a)]
    _senses(b, robot, seed)
    return b


def as_built(b, way: str, seed: int):
    """For the other trials (quark/trials.py --as-built): the builder's errors alone. Floor and charge stay the trial's own."""
    r = WAYS[way](seed)
    return fit(b, dataclasses.replace(r, grip=None, slope=0.0, **(dict(switch_n=0.0, switch="") if os.environ.get("QUARK_TOUCH") else {})), seed)


def _senses(b, robot: Robot, seed: int) -> None:
    env, m, d = b.env, b.env.models[0], b.env._datas[0]
    rng, physics = np.random.default_rng([seed, 777]), env._physics
    soles = [m.geom(g).id for g in ("left_foot_bottom_tpu", "right_foot_bottom_tpu")]
    before, good = np.array([True, True]), None

    def _physics(ctrl):
        nonlocal before, good
        sim = physics(ctrl)
        if robot.switch_n or robot.switch:
            force, f = np.zeros(2), np.zeros(6)
            for c in range(d.ncon):
                for k, s in enumerate(soles):
                    if s in (d.contact[c].geom1, d.contact[c].geom2):
                        mujoco.mj_contactForce(m, d, c, f)
                        force[k] += f[0]
            now = force > robot.switch_n if robot.switch_n else np.asarray(sim.contact[0]).copy()
            seen, before = before.copy(), now
            if robot.switch:
                seen[0] = robot.switch == "shut"
            sim.contact = seen[None]
        if robot.glitch:
            sim.gyro, sim.accelerometer = sim.gyro.copy(), sim.accelerometer.copy()
            if rng.random() < robot.glitch * b.dt:
                k, sign = int(rng.integers(6)), rng.choice([-1.0, 1.0])
                if robot.guard and good is not None:
                    sim.gyro, sim.accelerometer = good
                elif not robot.guard:
                    (sim.gyro if k < 3 else sim.accelerometer)[0, k % 3] = sign * (35.0 if k < 3 else 320.0)
            good = sim.gyro.copy(), sim.accelerometer.copy()
        return sim

    if robot.switch_n or robot.switch or robot.glitch:
        env._physics = _physics
    if robot.odo:
        env._sense_balance = _odometry(b)


def _odometry(b):
    """The trunk's speed as the robot can work it out: the joints' angles as its encoders give them (12 bits a turn) and their change since the last step,
    its gyro, and the legs of the drawings. (The sense of up is as in training.)"""
    env, L, m, d = b.env, b.env.L, b.model, mujoco.MjData(b.model)
    feet, imu = [m.site(s).id for s in ("left_foot", "right_foot")], m.site("imu").id
    qa, da = np.asarray(L.actuator_qpos_adr), np.asarray(L.actuator_dof_adr)
    has = L.backlash_qpos_adr >= 0
    back, c, last, tick = np.where(has, L.backlash_qpos_adr, 0), env.cfg, None, 2 * math.pi / 4096

    def sense(sim, gyro, acc, contact):
        nonlocal last
        up, v = env.balance[:, :3], env.balance[:, 3:]
        up = up + c.ctrl_dt * np.cross(up, gyro)
        g = np.linalg.norm(acc, axis=1, keepdims=True)
        up = up + (c.ctrl_dt / c.balance_tau) * np.clip(1.0 - np.abs(g - 9.81) / 3.0, 0.0, 1.0) * (acc / np.maximum(g, 1e-3) - up)
        up = up / np.linalg.norm(up, axis=1, keepdims=True)
        q = np.round((sim.qpos[0][qa] + sim.qpos[0][back] * has) / tick) * tick
        w = np.zeros(14) if last is None else (q - last) / c.ctrl_dt
        last = q
        d.qpos[:] = 0.0
        d.qpos[3], d.qpos[qa] = 1.0, q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        turn, qv, J, got = d.site_xmat[imu].reshape(3, 3), np.zeros(m.nv), np.zeros((3, m.nv)), []
        qv[da], qv[3:6] = w, turn @ gyro[0]
        for k, s in enumerate(feet):
            if contact[0][k]:
                mujoco.mj_jacSite(m, d, J, None, s)
                foot = J @ qv
                mujoco.mj_jacSite(m, d, J, None, imu)
                got.append(turn.T @ (J @ qv - foot))
        v = v + c.balance_gain * (np.mean(got, axis=0)[None] - v) if got else 0.98 * v
        env.balance = np.concatenate([up, np.clip(v, -2.0, 2.0)], axis=1)
        return env.balance

    return sense


def walk(job) -> dict:
    """quark/trials.py ``errand``, and what each fall came from."""
    from . import trials as T
    from .house import RUG, Floor, _rect_edge_distance

    way, legs, seed, seconds, faults, build = job
    robot = _which(way, seed, build)
    if faults:
        robot = dataclasses.replace(robot, **faults[seed % len(faults)])
    b = fit(T._body(legs, robot.build, seed, Floor(scatter=((34, (-3.1, 1.5, -2.2, 1.8)),), threshold=False), soc=robot.soc), robot, seed)
    rng = np.random.default_rng(1000 + seed)
    b.place(0.8, 0.8, 0.0)
    target, metres, last = rng.uniform((-2.9, -2.0), (1.4, 1.6)), 0.0, b.state()
    bump, since, t0 = rng.uniform(15, 25), 0.0, b.t
    mark, tick, seen, why = last.pos[:2].copy(), b.t, dict(bump=-9.0, toy=-9.0, rug=-9.0), dict(bump=0, toy=0, rug=0, itself=0)
    changes, changed, after, near = 0, -9.0, 0, 0.0
    while b.t - t0 < seconds:
        cmd, dist = T._towards(b, last, target)
        since += b.dt
        if dist < 0.25 or since > 60:
            target, since = rng.uniform((-2.9, -2.0), (1.4, 1.6)), 0.0
        if b.t - t0 > bump:
            a, v = rng.uniform(-math.pi, math.pi), rng.uniform(0.3, 0.6)
            if os.environ.get("QUARK_NO_SHOVES") != "1":
                b.shove(v * math.cos(a), v * math.sin(a))
                seen["bump"] = b.t
            bump += rng.uniform(15, 25)
        s = b.step(cmd)
        if b.touched:
            seen["toy"] = b.t
        if _rect_edge_distance(RUG, *s.pos[:2]) < 0.12:
            seen["rug"] = b.t
        if b.legs is not None and b.legs.changes != changes:  # (another set of legs, or the other side of the mirror)
            changes, changed = b.legs.changes, b.t
        after += bool(s.fell and b.t - changed < 2.0)
        near += b.dt * (b.t - changed < 2.0)
        if s.fell:
            why[next((k for k, within in (("bump", 2.0), ("toy", 1.5), ("rug", 1.5)) if b.t - seen[k] < within), "itself")] += 1
        if s.fell or s.down:
            mark, tick = s.pos[:2].copy(), b.t
        elif b.t - tick >= 2.0:
            metres += float(np.hypot(*(s.pos[:2] - mark)))
            mark, tick = s.pos[:2].copy(), b.t
        last = s
        if b.power.dead:
            break
    return dict(way=way, legs=legs, seed=seed, metres=metres, falls=b.falls, helps=b.helps, why=why, minutes=(b.t - t0) / 60, dead=b.power.dead, changes=changes, after_change=int(after), near_change=near / 60,
                touch=b.env.touch.right / b.env.touch.asked if b.env.touch else None)


def kick(job) -> dict:
    """quark/trials.py ``kick``: one kick, by a robot as built."""
    from . import trials as T

    way, legs, seed, table, getup, speed, shot, build = job
    robot = _which(way, seed, build)
    if not hasattr(T, "_plain"):
        T._plain = T._body
    T._body = lambda policy, b, s, floor=None, soc=0.9, getup=None, kick=None: fit(T._plain(policy, b, s, floor, soc=robot.soc, getup=getup, kick=kick), robot, seed)
    try:
        return dict(T.kick((legs, robot.build, seed, table, getup, speed, shot)), way=way)
    finally:
        T._body = T._plain


def _which(way: str, seed: int, build: str) -> Robot:
    robot = WAYS[way](seed)
    if build:
        robot = dataclasses.replace(robot, build=robot.build.replace("home_12v", build))
    if os.environ.get("QUARK_TOUCH"):
        robot = dataclasses.replace(robot, switch_n=0.0, switch="")
    return robot


def score(rows: list[dict]) -> dict:
    """Metres a fall over all robots, with the middle 95% of what other robots of the same kind would have given."""
    m, f = np.array([r["metres"] for r in rows]), np.array([r["falls"] for r in rows])
    i = np.random.default_rng(0).integers(0, len(rows), (4000, len(rows)))
    lo, hi = np.percentile(m[i].sum(1) / (f[i].sum(1) + 0.5), [2.5, 97.5])
    return dict(per_fall=float(m.sum() / (f.sum() + 0.5)), low=float(lo), high=float(hi), robots=len(rows), metres=float(m.sum()), falls=int(f.sum()),
                helps=int(sum(r["helps"] for r in rows)), why={k: sum(r["why"][k] for r in rows) for k in rows[0]["why"]},
                worst=float(np.percentile(m / (f + 0.5), 10)))


def against(new: list[dict], old: list[dict]) -> tuple[float, float, float]:
    """How many times as far a fall as the other, on the same robots, with the middle 95%."""
    a, b = {r["seed"]: r for r in new}, {r["seed"]: r for r in old}
    k = sorted(set(a) & set(b))
    x = np.array([[a[s]["metres"], a[s]["falls"], b[s]["metres"], b[s]["falls"]] for s in k], dtype=np.float64)
    f = lambda t: (t[..., 0] / (t[..., 1] + 0.5)) / (t[..., 2] / (t[..., 3] + 0.5))
    i = np.random.default_rng(0).integers(0, len(k), (4000, len(k)))
    return float(f(x.sum(0))), *map(float, np.percentile(f(x[i].sum(1)), [2.5, 97.5]))


def main() -> None:
    import multiprocessing as mp

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--legs", nargs="+", default=[str(ROOT / "assets/body_walk_v8.onnx")])
    p.add_argument("--getup", default=str(ROOT / "assets/body_getup_v1.onnx"))
    p.add_argument("--roll-out", type=float, default=15.0, help="degrees: how far outwards the hips may be told to roll (0: no limit, as up to generation 16)")
    p.add_argument("--fresh-start", action="store_true", help="set down as from generation 20 on (quark/body.py)")
    p.add_argument("--one-switch", action="store_true", help="getting up hands over without both foot switches as well, as from generation 20 on")
    p.add_argument("--build", default="", help="another robot than home_12v (quark/hardware.py), e.g. slim: the ways' own servos are kept (slim_g32, slim_g16)")
    p.add_argument("--touch", default="", choices=["", "load", "load+head"], help="load: no foot switches, touch guessed from the servos' load by the robot's own program (robot/load.py); load+head: as from generation 21 on (quark/body.py _Touch)")
    p.add_argument("--no-shoves", action="store_true", help="nobody bumps into it: toys, rug and its own mistakes only")
    p.add_argument("--kick", default="", metavar="TABLE", help="the kick's trials (quark/trials.py --kick) with this table of swings, instead of the walk; the ball rolls straight")
    p.add_argument("--speeds", type=float, nargs="+", default=[0.6, 0.9, 1.2, 1.5], help="with --kick: the speeds asked for")
    p.add_argument("--steer", action="store_true", help="turns towards a place as from generation 19 on")
    p.add_argument("--ways", nargs="+", default=["built", "jig"], choices=list(WAYS))
    p.add_argument("--left", default="", help="with --ways left, a JSON array of simulated calibration errors keyed by seed")
    p.add_argument("--robots", type=int, default=96)
    p.add_argument("--minutes", type=float, default=8.0)
    p.add_argument("--first", type=int, default=FIRST)
    p.add_argument("--sealed", action="store_true", help=f"the seeds from {SEALED} on: once, for a frozen generation")
    p.add_argument("--faults", default="", help="a JSON list of faults, one a robot (see above)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="", help="where every robot's walk is written (default: runs/built/<time>.json)")
    a = p.parse_args()
    os.environ["QUARK_GETUP"], os.environ["QUARK_ROLL_OUT"] = a.getup, str(a.roll_out) if a.roll_out else ""
    for k, on in (("QUARK_FRESH_START", a.fresh_start), ("QUARK_ONE_SWITCH", a.one_switch), ("QUARK_TRIAL_STEER", a.steer)):
        os.environ[k] = "1" if on else "0"
    if a.left:
        os.environ["QUARK_LEFT"] = str(Path(a.left).resolve())
    os.environ["QUARK_TOUCH"], os.environ["QUARK_NO_SHOVES"] = a.touch, "1" if a.no_shoves else "0"
    first = SEALED if a.sealed else a.first
    if not a.sealed and first + a.robots > SEALED:
        p.error(f"the seeds from {SEALED} on are sealed")
    if a.kick:
        from .trials import kick_summary

        os.environ["QUARK_STRAIGHT_BALL"] = "1"
        kinds = [(v, 0.0) for v in a.speeds] + [(0.0, 1.0), (0.0, 2.0)]
        for legs in a.legs:
            for way in a.ways:
                with mp.get_context("spawn").Pool(a.workers) as pool:
                    rows = pool.map(kick, [(way, legs, s, a.kick, a.getup, v, d, a.build) for v, d in kinds for s in range(first, first + a.robots)], chunksize=1)
                print(f"{way}, {Path(a.kick).stem}, {legs}", flush=True)
                r = kick_summary(rows, a.kick, a.robots, first, a.speeds)
                if a.out:
                    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                    Path(a.out).with_suffix(f".{way}.{Path(legs).stem}.json").write_text(json.dumps(r, indent=1))
        return
    faults = json.loads(Path(a.faults).read_text()) if a.faults else None
    jobs = [(w, str(l), s, 60.0 * a.minutes, faults, a.build) for w in a.ways for l in a.legs for s in range(first, first + a.robots)]
    out = Path(a.out or ROOT / "runs" / "built" / f"{time.strftime('%m%d_%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=8) as pool:
        for r in pool.imap(walk, jobs, chunksize=1):
            rows.append(r)
            if r["seed"] == first + a.robots - 1:
                part = lambda legs: [x for x in rows if x["way"] == r["way"] and x["legs"] == legs]
                s = score(part(r["legs"]))
                more = ""
                if len(a.legs) > 1 and r["legs"] != str(a.legs[0]):
                    more = " | {:.2f} times the first ({:.2f} to {:.2f})".format(*against(part(r["legs"]), part(str(a.legs[0]))))
                print(f"{r['way']:9s} {Path(r['legs']).parent.name + '/' + Path(r['legs']).stem:42s} {s['per_fall']:6.1f} m a fall ({s['low']:.1f} to {s['high']:.1f}) | {s['falls']} falls in "
                      f"{s['metres']:.0f} m, {s['metres'] / sum(x['minutes'] for x in part(r['legs'])):.1f} m a minute | a robot in ten under {s['worst']:.1f} | {s['why']} | helped {s['helps']}{more}"
                      + (f" | {sum(x['changes'] for x in part(r['legs']))} changes of legs or side, {sum(x['after_change'] for x in part(r['legs']))} falls within 2 s of one "
                         f"({100 * sum(x['near_change'] for x in part(r['legs'])) / sum(x['minutes'] for x in part(r['legs'])):.0f}% of the time)" if any(x["changes"] for x in part(r["legs"])) else "")
                      + (f" | touch right {100 * np.mean([x['touch'] for x in part(r['legs'])]):.1f}%" if r["touch"] is not None else ""), flush=True)
    out.write_text(json.dumps(dict(args=vars(a), walks=rows)))
    print(f"{round(time.time() - t0)} s, {out}")


if __name__ == "__main__":
    main()
