"""Kicking a ball: where asked and how hard. The robot that is honest (duck/getup.py: parts that touch, real stops), a ball in the physics, what its
eyes know of the ball, and the search that finds a swing. What came out is a table that Quark reads (quark/kick.py, assets/body_kick_v1.json).

    uv run --extra train python -m duck.kick search --want 0:0.9 --walks walks.npz --start a.json --stages 24 48 --out b.json      # 0 degrees off straight, 0.9 m/s
    uv run --extra train python -m duck.kick table slow.json middle.json hard.json --out table.json

``walks.npz`` holds the moments in which Quark's own body arrived at a ball, with either foot (quark/kick_walks.py records them). The first
search has none: it starts from robots that stand (``--walker``: that the walker has brought to a stand).

The front of the foot is a flat plate 47 mm wide, upright from 4 to 17 mm above the sole. A ball 9 cm across has its middle at 45 mm: a foot that slides
along the floor meets it below the middle and sends a good part of the blow upwards; a foot lifted 25 to 30 mm meets it square, and then the ball leaves the
way the foot points.

Why a search and not a training: 52 million steps of reinforcement learning from the walk learnt to walk into the ball better, at 0.5 m/s whatever was asked,
and never tried a swing. (The head then also pointed the wrong way, see LOOK, so that run says less than it seems to.)
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from . import getup as U
from . import model as M
from .env import EnvConfig

BALL_R, BALL_KG = 0.045, 0.030  # Quark's (quark/house.py)
STEP = 0.02
SEE_EVERY = 2  # steps between two pictures (25 a second)
NOISE = dict(see=(0.007, 0.015), off=0.006, late=(3, 7), blind=(0.15, 0.22), odometry=0.0)


# ------------------------------------------------------------------------------------------- the scene

def add_ball(spec: mujoco.MjSpec, r: float = BALL_R, kg: float = BALL_KG, at=(50.0, 0.0)) -> None:
    """The ball, last in the model, as quark/house.py makes it."""
    b = spec.worldbody.add_body(name="ball", pos=[*at, r])
    b.add_freejoint(name="ball")
    g = b.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], mass=kg)
    g.contype, g.conaffinity, g.condim, g.priority = 1, 19, 6, 2
    g.friction, g.solref = [0.5, 0.004, 0.002], [0.02, 0.5]
    for key in spec.keys:
        key.qpos = np.concatenate([np.asarray(key.qpos), [*at, r, 1.0, 0.0, 0.0, 0.0]])


# for the reward and the measurements only: what the ball is against
SENSORS = [("kick_left", "foot_assembly", mujoco.mjtObj.mjOBJ_BODY), ("kick_right", "foot_assembly_2", mujoco.mjtObj.mjOBJ_BODY), ("kick_any", "base", mujoco.mjtObj.mjOBJ_XBODY)]


def ball_model() -> mujoco.MjModel:
    U.register()
    spec = mujoco.MjSpec.from_file(str(M.build_scene_xml(U.TOUCH)))
    add_ball(spec)
    for n, b, k in SENSORS:
        s = spec.add_sensor()
        s.name, s.type, s.dim = n, mujoco.mjtSensor.mjSENS_CONTACT, 3
        s.objtype, s.objname, s.reftype, s.refname = mujoco.mjtObj.mjOBJ_GEOM, "ball", k, b
        s.intprm[0], s.intprm[1], s.intprm[2] = 1 << int(mujoco.mjtConDataField.mjCONDATA_FORCE), 3, 1  # force, summed over all contacts
    return spec.compile()


ROBOT = os.environ.get("KICK_ROBOT", "order")  # whose robots: duck/rugged.py's "order" (generation 19), or "slim", with the servo as measured (generation 20)


def make_worlds(n: int, seed: int):
    """Robots as for getting up (their wear, their floors), each with a ball of its own: 6 to 15 cm across, 15 to 120 g, two in
    five the house's. (models, base model, worlds)"""
    models, base, worlds = U.make_worlds(n, seed, base=ball_model(), robot=ROBOT)
    rng = np.random.default_rng(seed + 501)
    g, b = base.geom("ball").id, base.body("ball").id
    for m, w in zip(models, worlds):
        usual = rng.random() < 0.4
        r = BALL_R if usual else rng.uniform(0.03, 0.075)
        kg = BALL_KG if usual else float(np.exp(rng.uniform(np.log(0.015), np.log(0.12))))
        m.geom_size[g, 0] = m.geom_rbound[g] = r
        m.geom_aabb[g, 3:] = r
        m.body_mass[b], m.body_inertia[b] = kg, rng.uniform(0.4, 0.667) * kg * r * r
        m.geom_friction[g] = [rng.uniform(0.35, 0.8), 0.004, 0.002 if usual else rng.uniform(0.0007, 0.004)]
        m.geom_solref[g] = [rng.uniform(0.012, 0.025), rng.uniform(0.35, 0.8)]
        w.update(ball_r=r, ball_kg=kg, usual=usual)
    return models, base, worlds


# ------------------------------------------------------------------------------------------- what the robot knows of the ball

def _turn(a, p: np.ndarray) -> np.ndarray:
    """p (n, 2) turned by a (n,) radians."""
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]], axis=1)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class BallSense:
    """Where the ball is and how it moves, from the robot's point of view: ahead and to the left of its middle, on the floor.

    The eyes give a place 25 times a second, 1 to 2 cm out and 60 to 120 ms old, and nothing once the ball is under the head.
    Between pictures, and after the last one, the estimate is carried on by what the robot feels of its own movement (its sense
    of balance: speed over the floor, turning rate). Quark's Body runs the same class for one robot."""

    def __init__(self, n: int, rng: np.random.Generator):
        self.n, self.rng = n, rng
        self.see, self.off = rng.uniform(*NOISE["see"], n), rng.normal(0, NOISE["off"], (n, 2))
        self.late, self.blind = rng.integers(*NOISE["late"], n), rng.uniform(*NOISE["blind"], n)
        self.p, self.v, self.age = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
        self.past = np.zeros((n, 8, 2))  # the estimate at the last few steps
        self.true = np.full((n, 8, 2), np.nan)  # what was there to be seen at the last few steps
        self.k = 0

    def start(self, mask: np.ndarray, p: np.ndarray, v: np.ndarray) -> None:
        """A ball it has been watching for a while: the estimate has settled."""
        m = int(mask.sum())
        if not m:
            return
        self.off[mask] = self.rng.normal(0, NOISE["off"], (m, 2))
        self.p[mask] = p[mask] + self.off[mask] + self.rng.normal(0, 1, (m, 2)) * 0.45 * self.see[mask][:, None]
        self.v[mask] = v[mask] + self.rng.normal(0, 0.02, (m, 2))
        self.past[mask], self.true[mask], self.age[mask] = self.p[mask][:, None], np.nan, 0.0

    def step(self, p: np.ndarray, v_body: np.ndarray, turn: np.ndarray, seen: np.ndarray | None = None) -> None:
        """``p``: where the ball really is now (n, 2). ``v_body``: how fast the robot feels itself go, ahead and left; ``turn``: its yaw rate.
        ``seen``: is it in the picture (``in_picture``)? Without it: whenever it is not under the head."""
        dt, n = STEP, self.n
        self.k += 1
        self.v = _turn(-turn * dt, self.v)
        slow = np.linalg.norm(self.v, axis=1, keepdims=True)
        self.v *= np.clip(1.0 - 0.3 * dt / np.maximum(slow, 1e-3), 0.0, 1.0)  # a rolling ball slows down
        self.p = _turn(-turn * dt, self.p + (self.v - v_body) * dt)
        self.past = np.concatenate([self.p[:, None], self.past[:, :-1]], axis=1)
        if seen is None:
            seen = (p[:, 0] > self.blind) & (np.abs(np.arctan2(p[:, 1], np.maximum(p[:, 0] - 0.05, 0.01))) < 0.9)
        self.true = np.concatenate([np.where(seen[:, None], p, np.nan)[:, None], self.true[:, :-1]], axis=1)
        self.age += dt
        if self.k % SEE_EVERY == 0:
            at = np.arange(n)
            z = self.true[at, self.late]
            new = np.isfinite(z[:, 0])
            far = np.nan_to_num(np.linalg.norm(z, axis=1))[:, None]  # (further off, a place on the floor is made out less exactly)
            miss = np.where(new[:, None], z + self.off + self.rng.normal(0, 1, (n, 2)) * (self.see[:, None] + 0.02 * np.maximum(far - 0.3, 0.0)) - self.past[at, self.late], 0.0)
            jump = np.linalg.norm(miss, axis=1) > 0.12  # it was not where it was thought to be at all: believe the eyes
            kp, kv = np.where(jump, 1.0, 0.25)[:, None], np.where(jump, 4.0, 0.8)[:, None]
            self.p = self.p + kp * miss
            self.past = self.past + (kp * miss)[:, None]
            self.v = np.clip(self.v + kv * miss, -3.0, 3.0)
            self.age[new] = 0.0


CAMERA_FOV = np.radians([102.0, 67.0])  # Raspberry Pi Camera Module 3 Wide, across and up and down (quark/grow.py)


def in_picture(eye, turn, ball, fov=CAMERA_FOV) -> bool:
    """Is a point in the camera's picture? ``eye``: where the camera is; ``turn`` (3, 3): its axes in the world, the first the way it looks,
    the second to its left, the third up; ``ball``: the point."""
    v = np.asarray(turn).T @ (np.asarray(ball, dtype=np.float64) - np.asarray(eye))
    return bool(v[0] > 0 and abs(v[1]) < v[0] * np.tan(fov[0] / 2) and abs(v[2]) < v[0] * np.tan(fov[1] / 2))


# The head while it kicks: 57 degrees down (a positive angle looks up). The camera, which sees 33 degrees either way from its middle, then has the
# ball in its picture from 8.5 to 70 cm ahead, the strike included (``in_picture``; tests/test_kick.py).
LOOK = np.array([-0.30, -0.70, 0.0, 0.0])


def blow_mark(err_deg, share) -> tuple[np.ndarray, np.ndarray]:
    """How good a strike was, each 0 to 1: direction (degrees off) and speed (share of what was asked)."""
    e = np.abs(err_deg)
    way = 0.3 * np.exp(-((e / 30) ** 2)) + 0.3 * np.exp(-((e / 12) ** 2)) + 0.4 * np.exp(-((e / 5) ** 2))
    much = 0.5 * np.exp(-(((share - 1) / 0.6) ** 2)) + 0.5 * np.exp(-(((share - 1) / 0.2) ** 2))
    return way, much


def walker_config(run: str | Path) -> dict:
    """The walker's own settings, from its run's config.json."""
    e = json.loads((Path(run).parent / "config.json").read_text())["env"]
    names = {f.name for f in dataclasses.fields(EnvConfig)}
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in e.items() if k in names}


# ------------------------------------------------------------------------------------------- a swing found by search

LEGS = np.r_[0:5, 9:14]
FAST = 4.92 * STEP  # rad a step: how fast a servo's target may move (the 12 V servo's top speed)
KNOTS, KNOT, HOLD = 11, 5, 40  # knots of a searched swing, steps between them, steps of standing after the last
FEEL = 8  # gains of its sense of balance
AIMED = np.array([0, 1, 5, 6])  # of the ten leg joints: the hips' turning and rolling, which a swing sets by what was seen of the ball
AIM = 3 * len(AIMED)


class Field(U.Sim):
    """Robots with a ball each (``make_worlds``), standing with the head down (``LOOK``)."""

    def __init__(self, n: int, seed: int, nthread: int, nsub: int = 5):
        from mujoco import rollout

        self.models, self.base, self.worlds = make_worlds(n, seed)
        for m in [self.base, *self.models]:
            m.opt.timestep = STEP / nsub
        self.n, self.nsub, self.L = n, nsub, M.make_layout(self.base)
        self.pool = rollout.Rollout(nthread=nthread)
        self.datas = [mujoco.MjData(self.base) for _ in range(nthread)]
        L = self.L
        self.sl, self.back, self.damping = L.sensor_slices, L.backlash_qpos_adr, 0.66 if ROBOT == "order" else 0.0
        self.lo, self.hi = U.reach(L.actuator_names)
        for j, s in ((L.actuator_names.index("left_hip_roll"), 1), (L.actuator_names.index("right_hip_roll"), -1)):  # generation 17's hips
            self.lo[j], self.hi[j] = max(self.lo[j], -np.radians(15)) if s < 0 else self.lo[j], min(self.hi[j], np.radians(15)) if s > 0 else self.hi[j]
        self.home = np.asarray(L.home_ctrl, dtype=np.float64).copy()
        self.stand = self.home.copy()
        self.stand[5:9] += LOOK
        self.r = np.array([w["ball_r"] for w in self.worlds])
        self.lag = np.array([w["lag"] for w in self.worlds])
        self.qpos, self.qvel, self.warm = np.tile(L.home_qpos, (n, 1)), np.zeros((n, L.nv)), np.zeros((n, L.nv))
        self.sens = np.zeros((n, self.base.nsensordata))
        self.away()
        self.qpos[:, 2] += 0.013
        for _ in range(100):
            self.run(np.tile(self.stand, (n, 1)))
        self.ok = (U.up_in_trunk(self.qpos[:, 3:7])[:, 2] > 0.97) & (np.abs(self.qvel[:, :-6]).max(axis=1) < 0.7)
        self.target = np.tile(self.stand, (n, 1))

    def after_walking(self, walker: str | Path, seed: int) -> "Field":
        """The same robots as the walker leaves them: having walked about, told to stand and to look down at the ball (it takes them 0.6 to 1.5 s)."""
        import torch

        from .env import DuckEnv

        e = walker_config(walker)
        e.update(push_enable=False, command_resample_steps=10**9, head_resample_prob=0.0, tall_start=0.0, tall_shove=False, steady_lag=True, action_min_delay=0, action_max_delay=4,
                 sim_dt=STEP / self.nsub, random_phase=True, episode_length=10**9)
        env = DuckEnv("touch", self.n, EnvConfig(**e), seed=seed, nthread=len(self.datas), backend="cpu", model=self.base)
        env.models[:] = self.models
        env._damping[:] = self.damping
        obs = env.reset()["state"]
        env.qpos[:], env.qvel[:], env.warmstart[:] = self.qpos, self.qvel, self.warm  # (set down in the standing pose, settled)
        act = walker_net(torch.load(walker, map_location="cpu", weights_only=False)["agent"])
        rng = np.random.default_rng(seed + 3)
        stop = rng.integers(30, 75, self.n)
        env.command[:] = env.sample_command(self.n)
        for t in range(150):
            env.command[t >= 150 - stop] = np.r_[0.0, 0.0, 0.0, LOOK]
            obs = env.step(act(obs))[0]["state"]
        self.qpos, self.qvel, self.warm, self.target = env.qpos.copy(), env.qvel.copy(), env.warmstart.copy(), env.motor_targets.copy()
        self.sens = env._sens_out[:, -1].copy()
        self.ok = (U.up_in_trunk(self.qpos[:, 3:7])[:, 2] > 0.95) & (np.linalg.norm(self.qvel[:, :2], axis=1) < 0.15) & (self.sens[:, self.L.contact_adr] > 0).all(axis=1)
        env.close()
        self.away()
        return self

    def from_walks(self, pool: str | Path, seed: int) -> "Field":
        """The states in which Quark's own body begins its swing after walking up to a ball (recorded in simulation), each with where the
        ball then really lay, what the robot thought, and how far it was turned from the asked way."""
        z = np.load(pool)
        k = np.random.default_rng(seed + 5).permutation(len(z["qpos"]))
        k = k[np.arange(self.n) % len(k)]
        m = z["qpos"].shape[1]
        self.qpos[:, :m], self.qvel[:, :-6], self.warm[:] = z["qpos"][k], z["qvel"][k], 0.0
        self.target = z["target"][k].copy()
        self.qpos[:, 2] += 0.0005
        self.away()
        for _ in range(3):  # (these robots and floors are others than the ones the states come from: their feet settle)
            self.run(self.target)
        self.true, self.thought = z["true"][k], z["thought"][k]  # (n, 3): ahead, left (from PLACE), turned; as the right foot has it (mirrored for the left)
        self.side = np.where(z["foot"][k] > 0, -1.0, 1.0)  # -1: this one kicks with its left foot
        self.ok = (U.up_in_trunk(self.qpos[:, 3:7])[:, 2] > 0.95) & (np.abs(self.qvel[:, :-6]).max(axis=1) < 6.0)
        return self

    def away(self) -> None:
        self.qpos[:, -7:] = np.concatenate([np.tile([40.0, 0.0], (self.n, 1)), self.r[:, None], np.tile([1.0, 0, 0, 0], (self.n, 1))], axis=1)
        self.qvel[:, -6:] = 0.0

    def run(self, ctrl, nstep=None) -> None:
        L, k = self.L, nstep or self.nsub
        st = np.concatenate([np.zeros((self.n, 1)), self.qpos, self.qvel], axis=1)
        out, sens = self.pool.rollout(self.models, self.datas, st, np.repeat(ctrl[:, None, :], k, axis=1), initial_warmstart=self.warm)
        prev = out[:, -2, 1 + L.nq :] if k > 1 else self.qvel
        self.qpos, self.qvel = out[:, -1, 1 : 1 + L.nq].copy(), out[:, -1, 1 + L.nq :].copy()
        self.warm = np.ascontiguousarray((self.qvel - prev) / self.base.opt.timestep)
        self.sens = sens[:, -1].copy()
        self.all_sens = sens

    def most(self, name: str) -> np.ndarray:  # over the physics steps of this control step
        return np.linalg.norm(self.all_sens[:, :, self.sl[name]], axis=2).max(axis=1)


def pose_at(knots: np.ndarray, step: float) -> np.ndarray:
    """Where a swing's targets are (from ``REST``) at a step: straight lines from knot to knot. knots (..., KNOTS + 2, 10)"""
    g = min(max(step / KNOT, 0.0), knots.shape[-2] - 1.0)
    i = min(int(g), knots.shape[-2] - 2)
    return knots[..., i, :] * (1 - (g - i)) + knots[..., i + 1, :] * (g - i)


def balance(gain: np.ndarray, lean: np.ndarray, spin: np.ndarray) -> np.ndarray:
    """What the sense of balance adds to the legs' targets (n, 10): ankles and hips against the lean. ``lean``: forwards and to the left, rad;
    ``spin``: how fast. The right hip's joints are mirrored in the model."""
    g, z = gain, np.zeros(len(lean))
    ankle, hip = g[:, 0] * lean[:, 0] + g[:, 1] * spin[:, 0], g[:, 2] * lean[:, 0] + g[:, 3] * spin[:, 0]
    rl, rr = g[:, 4] * lean[:, 1] + g[:, 5] * spin[:, 1], g[:, 6] * lean[:, 1] + g[:, 7] * spin[:, 1]
    return np.stack([z, rl, hip, z, ankle, z, rr, -hip, z, ankle], axis=1)


SCALE = np.tile([0.25, 0.25, 0.6, 0.6, 0.5], 2)  # rad: how far from the standing pose a searched knot of 1 is
REST = np.radians([0.0, 5.0, 0.0, 16.2, -7.6, 0.0, -5.0, 0.0, 16.2, -7.6])  # the walker's legs when it stands, from the model's standing pose: a swing begins and ends there
PLACE = np.array([[0.105, 0.0], [-0.072, 0.012]])  # m: where the ball should lie, ahead and to the left; and how far off that a swing may want it


OFF = np.array([0.014, 0.009])  # m, rms: how far off its place the ball is, ahead and to the side


MIRROR = np.array([-1.0, -1.0, -1.0, 1.0, 1.0])  # a leg's joints seen in a mirror


def aim_at(aim: np.ndarray, thought: np.ndarray, step: float) -> np.ndarray:
    """What a swing adds to the hips for the ball lying off its place and the robot being turned: (n, 10). ``aim`` (n, 4, 3), ``thought`` (n, 3): m, m, rad."""
    out = np.zeros((len(aim), 10))
    out[:, AIMED] = np.einsum("nij,nj->ni", aim, thought) * min(step / 6.0, 1.0) * min(max((KNOTS * KNOT - step) / 15.0, 0.0), 1.0)
    return out


def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    aim = x[:, KNOTS * 10 + FEEL + 2 :].reshape(-1, len(AIMED), 3) * np.array([3.0, 3.0, 0.8]) if x.shape[1] > KNOTS * 10 + FEEL + 2 else np.zeros((len(x), len(AIMED), 3))
    k = np.concatenate([np.zeros((len(x), 1, 10)), x[:, : KNOTS * 10].reshape(-1, KNOTS, 10) * SCALE, np.zeros((len(x), 1, 10))], axis=1)
    return k, x[:, KNOTS * 10 : KNOTS * 10 + FEEL] * np.array([0.5, 0.05] * 4), PLACE[:, 0] + PLACE[:, 1] * x[:, KNOTS * 10 + FEEL : KNOTS * 10 + FEEL + 2], aim


def play(f: Field, whose: np.ndarray, x: np.ndarray, off: np.ndarray, speed: float, psi_deg: float = 0.0, film: list | None = None, same: int = 1) -> dict:
    """Swings x (n, D), each by the robot whose[i] of ``f`` (n of them), the ball ``off`` metres (n, 2) from where the swing wants it.
    ``same``: how many times over the same robots stand in ``whose`` (they then meet the same sensor noise)."""
    n = len(x)
    knots, gain, place, aim = unpack(x)
    s = Field.__new__(Field)
    s.__dict__.update({k: v for k, v in f.__dict__.items() if k not in ("qpos", "qvel", "warm", "sens")})
    s.n, s.models = n, [f.models[i] for i in whose]
    s.qpos, s.qvel, s.warm, r, lag = f.qpos[whose].copy(), f.qvel[whose].copy(), f.warm[whose].copy(), f.r[whose], f.lag[whose]
    w_, x_, y_, z_ = s.qpos[:, 3:7].T
    yaw = np.arctan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
    walked = getattr(f, "true", None) is not None
    psi, thought, side = np.zeros(n), np.zeros((n, 3)), np.ones(n)
    if walked:  # the place, the thought and the asked way are along that way, as quark/kick.py has them
        side = f.side[whose]
        psi, thought = side * f.true[whose, 2], f.thought[whose].copy()
        off = f.true[whose, :2]
        thought[:, 0] += PLACE[0, 0] - place[:, 0]  # (this swing may want the ball a little elsewhere than the one that was walked up for)
        thought[:, 1] += PLACE[1, 0] - place[:, 1]
        place = np.tile(PLACE[:, 0], (n, 1))
    ball = place + off
    ball[:, 0] += r - BALL_R
    ball[:, 1] *= side
    ball = _turn(psi, ball)
    s.qpos[:, -7:-5], s.qpos[:, -5], s.qpos[:, -4:], s.qvel[:, -6:] = s.qpos[:, :2] + _turn(yaw, ball), r + 0.0003, [1.0, 0, 0, 0], 0.0
    at = np.arange(n)
    cur = f.target[whose].copy()
    queue = np.repeat(cur[:, None], 4, axis=1)
    up0 = U.up_in_trunk(s.qpos[:, 3:7])
    rng = np.random.default_rng(int(1e6 * abs(off[0, 0])) + 1)
    err_up, err_gyro = np.tile(rng.normal(0, 0.01, (n // same, 2)), (same, 1)), 0.1  # (each candidate meets the same errors)
    lean, spin = np.zeros((n, 2)), np.zeros((n, 2))
    hit, free, hit_t, wrong, low = np.zeros(n, bool), np.zeros(n, int), np.full(n, np.nan), np.zeros(n, bool), np.ones(n)
    way, go, wind, knock, judged = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
    T = (KNOTS + 1) * KNOT + HOLD
    for t in range(T):
        want = np.tile(s.stand, (n, 1))
        legs = REST + pose_at(knots, t + 1) + balance(gain, lean * np.stack([np.ones(n), side], axis=1), spin * np.stack([np.ones(n), side], axis=1)) + aim_at(aim, thought, t + 1)
        want[:, LEGS] += np.where(side[:, None] > 0, legs, np.concatenate([MIRROR * legs[:, 5:], MIRROR * legs[:, :5]], axis=1))
        cur = np.clip(np.clip(want, cur - FAST, cur + FAST), s.lo, s.hi)
        queue = np.concatenate([cur[:, None], queue[:, :-1]], axis=1)
        s.run(queue[at, lag])
        if film is not None:
            film.append(s.qpos.copy())
        up = U.up_in_trunk(s.qpos[:, 3:7])
        gyro = s.sens[:, s.sl["gyro"]]
        lean = np.stack([-(up - up0)[:, 0], -(up - up0)[:, 1]], axis=1) + err_up
        spin = np.stack([gyro[:, 1], -gyro[:, 0]], axis=1) + np.tile(rng.uniform(-err_gyro, err_gyro, (n // same, 2)), (same, 1))
        low = np.minimum(low, up[:, 2])
        rf, any_ = np.where(side > 0, s.most("kick_right"), s.most("kick_left")) > 0.01, s.most("kick_any") > 0.01
        new = any_ & ~hit
        hit_t[new] = (t + 1) * STEP
        hit |= any_
        wrong |= any_ & ~rf & ~judged
        free = np.where(any_, 0, free + 1)
        v = s.qvel[:, -6:-4]
        judge = hit & ~judged & (free >= 3) & ((t + 1) * STEP - np.nan_to_num(hit_t) > 0.09)
        way[judge], go[judge] = np.degrees(_wrap(np.arctan2(v[:, 1], v[:, 0]) - yaw - psi))[judge], np.linalg.norm(v, axis=1)[judge]
        judged |= judge
        w = s.sens[:, s.L.frc_slice] - s.damping * s.qvel[:, s.L.actuator_dof_adr]
        wind += np.sum(np.square(w[:, LEGS]), axis=1) * STEP
        knock = np.maximum(knock, s.most("touch_feet"))
    ends = np.linalg.norm(s.qvel[:, :3], axis=1)
    err = np.degrees(_wrap(np.radians(way - psi_deg)))
    qd, qs = blow_mark(err, go / speed)
    fell = (low < 0.6) | (up[:, 2] < 0.97)
    mark = (10 * qd * (0.35 + 0.65 * qs) * judged - 15 * fell + 15 * np.minimum(low, 0.95) - 3 * ~judged - 5 * (np.nan_to_num(hit_t, nan=9.0) < 0.1)
            - 2 * wrong - np.minimum(ends, 1.0) - 0.05 * np.minimum(wind, 40.0) - 0.5 * np.minimum(knock / 24.0, 3.0))
    return dict(mark=mark, err=err, go=go, fell=fell, struck=judged, when=hit_t, wind=wind, low=low, wrong=wrong)


def summary(g: dict) -> dict:
    """In figures: how many were struck, how far off the way (rms, median), how fast (10th, 50th and 90th in a hundred), how many fell."""
    k = g["struck"]
    e = np.minimum(np.abs(g["err"][k]), 90)
    return dict(struck=round(float(k.mean()), 3), rms=round(float(np.sqrt(np.mean(e**2))), 1) if k.any() else 99.0, median=round(float(np.median(e)), 1) if k.any() else 99.0,
                go=[round(float(v), 2) for v in np.percentile(g["go"][k], [10, 50, 90])] if k.any() else [], fell=round(float(g["fell"].mean()), 3),
                when=round(float(np.nanmedian(g["when"])), 2) if k.any() else 9.0, wind=round(float(g["wind"].mean()), 1), mark=round(float(g["mark"].mean()), 2))


def search(psi_deg: float, speed: float, seed: int, nthread: int, iters: int = 80, budget: int = 1536, init=None, wide: float = 1.0, stages=(2, 6, 12), walker: str = "", walks: str = "", log=print) -> dict:
    """A swing of the right foot that sends the ball ``psi_deg`` off straight ahead at ``speed``, by cross-entropy: joint targets every tenth of a
    second, eight gains against leaning over, and where the ball should lie. It is tried on ``stages`` robots at a time, first few, then many, drawn afresh
    for every round from sixty-four of them (worn servos, lags, soft and sloping floors), with the ball a centimetre from its place."""
    f = Field(384 if walks else 192, seed, nthread)
    if walks:
        f.from_walks(walks, seed)
    elif walker:
        f.after_walking(walker, seed)
    usual = np.array([w["usual"] for w in f.worlds])
    good = np.flatnonzero(f.ok)
    rng = np.random.default_rng(seed + 9)
    D = KNOTS * 10 + FEEL + 2 + (AIM if walks else 0)
    mu = np.zeros(D)
    if init is not None:
        mu[: len(init)] = init
    sd = np.concatenate([np.full(KNOTS * 10, 0.5), np.full(FEEL, 0.6), [0.6, 0.6], np.full(AIM if walks else 0, 0.8)]) * wide
    for it in range(iters):
        k = stages[min(it * len(stages) // iters, len(stages) - 1)]
        pop = budget // k
        x = np.clip(mu + sd * rng.standard_normal((pop, D)), -1.6, 1.6)
        x[0] = mu
        who = rng.choice(good[usual[good]] if k <= 2 else good, k, replace=False)
        off = rng.normal(0, 1, (k, 2)) * OFF * (0.5 if k <= 2 else 1.0)
        g = play(f, np.tile(who, pop), np.repeat(x, k, axis=0), np.tile(off, (pop, 1)), speed, psi_deg, same=pop)
        m = g["mark"].reshape(pop, k)
        m = m.mean(axis=1) + 0.3 * m.min(axis=1)
        o = np.argsort(-m)[: max(pop // 10, 10)]
        mu, sd = 0.3 * mu + 0.7 * x[o].mean(axis=0), 0.3 * sd + 0.7 * x[o].std(axis=0) + 0.01
        if it % 10 == 9:
            log(f"   it {it + 1} on {k}: best {m[o[0]]:.1f} middle {np.median(m):.1f} spread {sd.mean():.2f} | the middle one: {summary({q: v[:k] for q, v in g.items()})}")
    res = dict(psi=psi_deg, speed=speed, seed=seed, x=mu.tolist())
    res["held_back"] = check(mu, speed, psi_deg, seed + 7000, nthread, walker=walker, walks=walks)
    log(f"asked {psi_deg:+.0f} deg {speed} m/s: {res['held_back']}")
    return res


def check(x, speed: float, psi_deg: float, seed: int, nthread: int, n: int = 768, off=None, walker: str = "", walks: str = "") -> dict:
    """A swing on 192 other robots, four times each, the ball a centimetre off; also those with the house's ball alone."""
    f = Field(768 if walks else 192, seed, nthread)
    if walks:
        f.from_walks(walks, seed)
    elif walker:
        f.after_walking(walker, seed)
    who = np.flatnonzero(f.ok) if walks else np.repeat(np.flatnonzero(f.ok), 4)[:n]
    g = play(f, who, np.tile(np.asarray(x)[None], (len(who), 1)), np.random.default_rng(seed).normal(0, 1, (len(who), 2)) * (OFF if off is None else off), speed, psi_deg)
    u = np.array([w["usual"] for w in f.worlds])[who]
    left = (f.side[who] < 0) if walks else np.zeros(len(who), bool)
    feet = dict(left=summary({k: v[left] for k, v in g.items()}), right=summary({k: v[~left] for k, v in g.items()})) if left.any() else {}
    return dict(all=summary(g), usual=summary({k: v[u] for k, v in g.items()}), **feet, place=[round(float(v), 3) for v in unpack(np.asarray(x)[None])[2][0]])


def table(files, out, about: str = "") -> dict:
    """The swings of some search files as quark/kick.py reads them: angles in rad from ``rest`` (which itself is from the standing pose), for the right
    foot; ``place``: where the ball should lie, ahead of the robot's middle and to the side of the foot that kicks, m."""
    rows = []
    for f in files:
        for r in json.loads(Path(f).read_text()):
            k, g, at, aim = unpack(np.asarray(r["x"])[None])
            rows.append(dict(way=r["psi"], speed=r["speed"], place=[round(float(at[0, 0]), 4), round(float(-at[0, 1]), 4)], knots=np.round(k[0, 1:-1], 4).tolist(),
                             gain=np.round(g[0], 4).tolist(), aim=np.round(aim[0], 4).tolist(), held_back=r["held_back"]))
    d = dict(task="kick", about=about, step=STEP, knot=KNOT, fast=round(FAST / STEP, 3), rest=np.round(REST, 4).tolist(), look=LOOK.tolist(),
             ball=dict(radius=BALL_R, kg=BALL_KG), swings=sorted(rows, key=lambda r: (r["way"], r["speed"])))
    Path(out).write_text(json.dumps(d, indent=1))
    return d


def walker_net(ck: dict):
    """The walker's own answer (its mean action) as a function of its 107 numbers, on the processor."""
    import torch

    from .ppo import PPO, PPOConfig

    a = PPO(107, 107, 14, PPOConfig(), device="cpu")
    a.policy.load_state_dict(ck["policy"])
    a.stats_state.load_state_dict(ck["stats_state"])
    return lambda o: a.act_deterministic(torch.from_numpy(np.ascontiguousarray(o, dtype=np.float32))).numpy()


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("search", help="strikes to learn from: left foot; a list of direction:speed")
    q.add_argument("--out", required=True)
    q.add_argument("--want", nargs="+", required=True)
    q.add_argument("--threads", type=int, default=12)
    q.add_argument("--seeds", type=int, default=2)
    q.add_argument("--iters", type=int, default=80)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--budget", type=int, default=1536)
    q.add_argument("--stages", type=int, nargs="+", default=[2, 6, 12])
    q.add_argument("--walker", default="", help="the walker's checkpoint: the swings begin from the way it stands after walking")
    q.add_argument("--walks", default="", help="or from the states recorded in Quark's own body (.npz)")
    q.add_argument("--start", default="", help="a file of swings: begin from its last one")
    q.add_argument("--wide", type=float, default=1.0, help="how widely to look at first")
    q = sub.add_parser("table", help="swings found by search, written for quark/kick.py")
    q.add_argument("files", nargs="+")
    q.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "search":
        keep = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else []
        init = json.loads(Path(a.start).read_text())[-1]["x"] if a.start else None
        for w in a.want:
            psi, v = (float(x) for x in w.split(":"))
            say = lambda t: print(t, flush=True)
            keep.append(max((search(psi, v, s, a.threads, a.iters, a.budget, init, a.wide, tuple(a.stages), a.walker, a.walks, say) for s in range(a.seed, a.seed + a.seeds)), key=lambda r: r["held_back"]["all"]["mark"]))
            Path(a.out).write_text(json.dumps(keep))
        return None
    if a.cmd == "table":
        return print([(r["way"], r["speed"], r["place"], r["held_back"]["usual"]) for r in table(a.files, a.out)["swings"]])


if __name__ == "__main__":
    main()
