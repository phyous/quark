"""Quark's body: the simulated Open Duck Mini and the walking policy that keeps it upright.

One duck in native MuJoCo, stepped at 50 Hz by the policy trained in metal-mjx. Everything above
this layer talks to it through seven numbers, the command the policy was trained to follow:

    forward speed, sideways speed, turn rate, neck pitch, head pitch, head yaw, head roll

and reads back where the duck is and whether it is still on its feet.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import mujoco
import os

import numpy as np
import onnxruntime as ort
from duck.clearance import MARGIN, clamp_head, head_gap
from duck.env import DuckEnv, EnvConfig

from . import hardware
from .parts import PowerAndHeat

ASSETS = Path(__file__).resolve().parent.parent / "assets"

# what the policy was trained on (duck/env.py): speeds in m/s and rad/s, head angles in rad
LIMITS = dict(vx=(-0.15, 0.15), vy=(-0.2, 0.2), wz=(-1.0, 1.0), neck_pitch=(-0.34, 1.1), head_pitch=(-0.78, 0.78),
              head_yaw=(-1.5, 1.5), head_roll=(-0.5, 0.5))
_LO = np.array([v[0] for v in LIMITS.values()])
_HI = np.array([v[1] for v in LIMITS.values()])


HEAD = slice(5, 9)  # actuators: neck pitch, head pitch, head yaw, head roll
HEAD_SPEED = 4.0  # rad/s, how fast the head servos are asked to move (generations 0 to 4)
HEAD_ACCEL = 0.0  # rad/s^2, how quickly that speed may change (0: no limit, the head jerks to full speed)
GENTLE_HEAD = (2.5, 20.0)  # speed and acceleration that keep the neck servos out of saturation (10% of the time -> under 1%)


def policy_env(policy) -> dict:
    """Settings of the training task that belong to a policy and must be the same when it is run: how far its actions
    move the joints, whether it is told which way is up and how fast it moves, and how many steps it remembers. From its sidecar ("env": {...}) or its training run's config.json."""
    import json

    p = Path(policy)
    side, run = p.with_suffix(".json"), p.parent / "config.json"
    e = json.loads(side.read_text()).get("env", {}) if side.exists() else ((json.loads(run.read_text()).get("env") or {}) if run.exists() else {})
    return {k: e[k] for k in ("action_scale", "still_beat", "balance_obs", "balance_tau", "balance_gain", "past") if k in e}


def policy_gait(policy) -> str:
    """The reference gait (duck/gait.py GAITS; "" is upstream's) a policy file was trained with."""
    import json

    p = Path(policy)
    side, run = p.with_suffix(".json"), p.parent / "config.json"
    if side.exists():
        return json.loads(side.read_text()).get("gait", "")
    if run.exists():
        return (json.loads(run.read_text()).get("env") or {}).get("gait", "")
    if p.name in ("body_walk_v1.onnx", "body_walk_v2.onnx", "body_walk_v3.onnx", "body_walk_v4.onnx", "body_walk_v5.onnx", "body_asbuilt_v6.onnx"):
        return ""
    raise FileNotFoundError(f"{side}: say which reference gait {p.name} was trained with, e.g. {{\"gait\": \"high\"}}")


class _Env(DuckEnv):
    """The training environment with the head driven directly.

    The walking policy sees the head command but was never rewarded for following it, so (as the
    real robot's runtime does) the four head servos get their targets from the command, and the
    policy keeps its balance around whatever the head is doing. The targets follow a speed and
    acceleration limit: the head weighs 400 g, and jumping it to full speed saturates the neck
    servos.
    """

    head_accel = HEAD_ACCEL
    head_speed = HEAD_SPEED
    roll_out = None  # rad
    ball_slows = 0.0  # m/s^2: what a ball that rolls straight loses of its speed (0: the simulator's own rolling resistance, see Body)
    gears = None  # how the servos' friction grows with their load (quark/hardware.py Build.servo "load"; None: it does not)
    friction = None  # each servo's constant friction, as a share of the usual
    touch = None  # which foot is down without switches (``_Touch``)
    last_force = None  # torque each servo made on the last physics step, N m

    def _pre_physics(self, action):
        targets = super()._pre_physics(action)
        want = self.default_actuator[HEAD] + self.command[:, 3:7]
        cur = self.motor_targets[:, HEAD]
        dt = self.cfg.ctrl_dt
        if getattr(self, "_head_vel", None) is None or self._head_vel.shape != cur.shape:
            self._head_vel = np.zeros_like(cur)
        err = want - cur
        if self.head_accel > 0:
            # the fastest speed from which the head can still stop at the target, capped at HEAD_SPEED
            v = np.sign(err) * np.minimum(self.head_speed, np.sqrt(2 * self.head_accel * np.abs(err)))
            v = np.clip(v, self._head_vel - self.head_accel * dt, self._head_vel + self.head_accel * dt)
            step = np.where(np.abs(err) < np.abs(v) * dt, err, v * dt)
        else:
            step = np.clip(err, -self.head_speed * dt, self.head_speed * dt)
        self._head_vel = step / dt
        targets[:, HEAD] = cur + step
        if self.roll_out is not None:  # the hips roll outwards no further than this: beyond about 17 degrees the thigh meets the body
            targets[:, 1], targets[:, 10] = np.minimum(targets[:, 1], self.roll_out), np.maximum(targets[:, 10], -self.roll_out)
        return targets

    def _physics(self, ctrl):
        if self.gears:  # friction in the gears: the constant part, a share of the load that went through them at the last step, and more near standstill
            g, m, d, dofs = self.gears, self.models[0], self._datas[0], np.asarray(self.L.actuator_dof_adr)
            if self.friction is None:
                self.friction = m.dof_frictionloss[dofs] / 0.137
            own, n = np.zeros(m.nv), d.nefc
            fr = d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
            np.add.at(own, d.efc_id[:n][fr], d.efc_force[:n][fr])
            load = np.abs(d.qfrc_constraint[dofs] - d.qfrc_bias[dofs] - own[dofs] - d.qfrc_actuator[dofs])
            slow = np.exp(-np.abs(d.qvel[dofs] / g["speed"]) ** g["power"])
            m.dof_frictionloss[dofs] = self.friction * (g["base"] + slow * g["stribeck"]) + g["share"] * np.minimum(load, 6.0)
        sim = super()._physics(ctrl)
        self.last_imu = (sim.gyro[0].copy(), sim.accelerometer[0].copy())  # what a perfect gyro and accelerometer in the trunk read, walking, kicking or on the floor (quark/reckon.py)
        if self.touch is not None:
            sim.contact = self.touch(sim, ctrl)
        if self.ball_slows:
            v = self.qvel[0, -6:]
            fast = float(np.hypot(v[0], v[1]))
            if fast > 1e-6 and self.qpos[0, -5] < 0.053:  # (on the floor or the rug, not in the air)
                v *= max(0.0, 1.0 - self.ball_slows * self.cfg.ctrl_dt / fast)
        return sim

    def _post_physics(self, action, motor_targets, sim):
        self.last_force = sim.actuator_force[0].copy()
        self.last_feet = (sim.feet_vel[0].copy(), np.asarray(sim.contact[0]).copy())  # each foot's velocity, and whether it is down
        return super()._post_physics(action, motor_targets, sim)


@dataclasses.dataclass
class BodyState:
    t: float
    pos: np.ndarray  # world x, y, z of the trunk
    yaw: float  # heading, rad
    vel: np.ndarray  # world planar velocity (x, y), m/s
    up: float  # z of the body's up axis: 1 upright, < 0 fallen
    fell: bool  # went down on this step (the body is then stood back up where it was)
    head_pos: np.ndarray  # world position of the head (where the camera and microphones are)
    head_dir: np.ndarray  # unit vector the face points along, world frame
    qpos: np.ndarray  # full joint state, for rendering
    down: bool = False  # lying where it fell, waiting to be stood up
    load: np.ndarray | None = None  # each servo's torque as a share of its limit, -1 to 1 (what a real servo reports as "load")
    getting_up: bool = False  # on the floor and getting up by itself (``down`` is true as well; only with Body(getup=...))
    helped: bool = False  # on this step someone stood it up, because it could not (only with Body(getup=...))


class Body:
    def __init__(self, policy: str | Path = ASSETS / "body_walk_v3.onnx", seed: int = 0, pushes: bool = False,
                 randomize: bool = True, sensor_noise: float = 1.0, build: str = "cad", ground: str = "lab",
                 gentle_head: bool = False, reachable_head: bool = False, smart_gaze: bool = False,
                 real_parts: bool = False, soc: float = 1.0, down_s: float = 0.0, floor=None, real_stops: bool = False, getup: str | Path | None = None,
                 roll_out: float | None = None, kick: str | Path | None = None, straight_ball: bool = False,
                 fresh_start: bool = False, one_switch: bool = False, touch: str = "", delay_ms: float | None = None):
        """``build`` and ``ground`` name entries of quark/hardware.py: what the robot carries and how strong its
        servos are, and what it stands on. ``floor`` (a quark/house.py Floor) replaces the ground with a house's
        floor: hardwood and tile, a rug, a threshold strip and this seed's toys.

        ``getup`` (off by default): a getting-up policy (metal-mjx duck/getup.py, an ONNX file). The robot's parts then
        touch the floor, what lies on it and each other; a robot that falls lies where it fell, gets up by itself, and
        is stood up as before only if it has not managed in GETUP_S seconds (``helps`` counts those).

        ``straight_ball`` (off by default, from generation 20): the simulator's friction (the pyramid of MuJoCo's two cones, with which the legs were
        trained) bends the way of a rolling ball by up to 6 degrees in 2 m and lets it roll 40% further along the room's diagonals. With this the ball has no
        rolling resistance from the simulator, and loses quark/house.py ROLLS of its speed each second whichever way it goes.

        ``fresh_start`` (off by default, from generation 20): set down, it looks at itself before it takes its first step. Until then the walking policy
        made its first decision from the last observation of wherever it had been before, and 20 robots of 1,200 went over backwards within the first
        second (with this, none). The soles then also start on the floor and not a centimetre inside it.

        ``one_switch`` (off by default, from generation 20): getting up also hands over when it has been standing quietly for a second without
        both foot switches saying so. Without it a robot with one dead switch stays on the floor: 81 of 85 falls needed someone.

        ``delay_ms``: how long after it has felt something the servos begin to do something about it, the same all the time (from generation 20: 20 ms, what
        robot/ takes through emulated wires). None, as up to generation 19: 0, 20 or 40 ms, drawn anew at every step, so that orders overtake each other.

        ``touch="load"`` (off by default): no switches in the soles. Which foot is down is guessed from how hard each leg's servos push, by the robot's own
        program (robot/load.py), for everything that asks: the legs, getting up, standing at ease, the kick.

        ``kick`` (off by default): a table of swings (quark/kick.py). ``body.kick.ask(body, way, speed)`` then has it walk up to the
        ball of this floor and kick it; until ``body.kick.phase`` is empty again it does what that asks and not what ``step`` is told."""
        self.getup = _Riser(getup, seed, one_switch) if getup else None
        self.kick = None
        self.edge_sense = None  # (where it is, which way) -> how far ahead the floor ends, or None: its cliff sensor's word while the kick has the legs (quark/house.py ``edge_ahead``; from generation 21)
        if kick:
            from .kick import Kicker

            self.kick = Kicker(kick, seed)
            self.kick.belongs(policy)
        # ``roll_out`` (degrees): how far outwards the walker may tell the hips to roll. With legs v7 it changes nothing about falls or shoves,
        # and the thighs come within 1 mm of the body 0.1% of the time instead of 1.5% (work/tmp/rollcap.py)
        task = self.getup.task if getup else "flat_terrain_backlash"
        # The legs step to a beat: the phase of the reference gait they were trained with is one of their inputs. Which
        # gait that was is written beside the policy (body_walk_v6.json {"gait": "high"}, or a training run's config.json).
        # Until 2026-12-21 every policy was given upstream's 0.54 s beat here, legs v6 (trained at 0.80 s) included.
        self.gait = policy_gait(policy)
        # how fast this policy may be asked to go: what it was trained on (its sidecar's "limits", e.g. {"vx": [-0.2, 0.3]},
        # or its training run's config.json)
        import json

        side, run = Path(policy).with_suffix(".json"), Path(policy).parent / "config.json"
        self.limits = dict(LIMITS)
        if side.exists():
            self.limits.update({k: tuple(v) for k, v in json.loads(side.read_text()).get("limits", {}).items()})
        elif run.exists():
            e = json.loads(run.read_text()).get("env") or {}
            self.limits.update({k: tuple(e[c]) for k, c in (("vx", "lin_vel_x"), ("vy", "lin_vel_y"), ("wz", "ang_vel_yaw")) if c in e})
        self._lo, self._hi = np.array([v[0] for v in self.limits.values()]), np.array([v[1] for v in self.limits.values()])
        env_set = policy_env(policy)
        cfg = EnvConfig(gait=self.gait, **env_set, push_enable=pushes, domain_randomization=randomize, noise_level=sensor_noise,
                        command_resample_steps=10**9, episode_length=10**9,
                        max_motor_velocity=hardware.BUILDS[build].max_speed or EnvConfig.max_motor_velocity,
                        servo_ramp=float((hardware.BUILDS[build].servo or {}).get("ramp", 0.0)))
        # legs that can feel how fast they go (balance_obs) can be held to what was asked (quark/pace.py): the sidecar's "pace"
        want = json.loads(side.read_text()).get("pace", False) if side.exists() else os.environ.get("QUARK_PACE", "1") == "1"
        self.pace = None
        if want and env_set.get("balance_obs"):
            from .pace import Pace

            self.pace = Pace(self._lo, self._hi, cfg.ctrl_dt)
        self._rest = (json.loads(side.read_text()).get("rest", False) if side.exists() else os.environ.get("QUARK_REST", "0") == "1") and bool(env_set.get("balance_obs"))
        self.legs = None  # one network for everything, unless the sidecar says otherwise ("sides", "second": ``Legs``), made below
        self.rest = None  # standing at ease (quark/rest.py), made below once the legs' resting pose is known
        self.floor, self.fresh_start = floor, fresh_start
        self.build, self.ground = hardware.BUILDS[build], hardware.GROUNDS["lab" if floor is not None else ground]
        if floor is not None:
            base = floor.model(task, cfg.sim_dt, seed=seed)
        else:
            base = hardware.base_model(task, cfg.sim_dt, self.ground, seed=seed)
        self.env = _Env(task, 1, cfg, seed=seed, nthread=1, backend="cpu", model=base)
        hardware.apply(self.env.models[0], self.build, self.ground, base=self.env.model)
        self.env.roll_out = float(np.radians(roll_out)) if roll_out is not None else None
        servo = self.build.servo or {}
        self.env.gears = servo.get("load")
        if touch in ("load", "load+head"):
            self.env.touch = _Touch(self.env, float((servo or {}).get("kp", 0.0)), own_head=touch.endswith("+head"))
        if real_stops:  # the legs' joints end where the printed parts meet, not where upstream's model says (metal-mjx duck/stops.py)
            from duck.stops import apply_stops

            apply_stops(self.env.models[0])
            # and every contact is looked for: MuJoCo's collision index keeps its boxes in the frame of each body's inertia as compiled, and
            # the parts list's inertias are written in afterwards; about one contact in fifty on toys, rugs and strips was missed
            self.env.models[0].opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
        if gentle_head:
            self.env.head_speed, self.env.head_accel = GENTLE_HEAD
        # The simulator lets the head pass through the trunk; a real head cannot. With reachable_head, head commands
        # are pulled back to poses with air between the two (generations 0 to 6 were examined without this).
        self.reachable_head = reachable_head
        # what keeps the ground under the robot: a lawn's patch of lumps, or a house's floor (its surfaces and toys)
        self._lumps = floor.attach(self.env.models[0], seed) if floor is not None else hardware.LumpField(self.env.models[0])
        if self.getup:
            self.getup.fit(self)
        if self.kick:
            self.kick.fit(self)
        if delay_ms is not None:
            self.delay(delay_ms)
        self.helps = 0  # times someone had to stand it up: every fall, unless it gets up by itself
        self.touched: set[int] = set()  # toys (by index in ``floor.toys``) a foot is against right now
        self.stairs = 0  # times it went over the edge of the stairs going down (counted by the scene, not as falls)
        self.dt = cfg.ctrl_dt
        # The bought parts' own limits (quark/parts.py): a battery that sags and runs down, servos that heat up and
        # cut out. With real_parts the motors' strength follows the supply voltage and a tripped servo goes limp.
        m0 = self.env.models[0]
        self._act_dof = np.asarray(self.env.L.actuator_dof_adr)
        self._base_force = m0.actuator_forcerange.copy()
        self._base_gain = m0.actuator_gainprm[:, 0].copy()
        from .parts import identified_servo

        # which servo and battery this build has: a named parts profile (the 12 V build), or the 7.4 V servo as measured
        # on real units (builds with the model's torque), or as its datasheet has it
        strong = self.build.torque_nm > 2.5 and not self.build.power
        # (with the motor's braking inside its torque, the force the physics reports is the windings' own)
        self.power = PowerAndHeat(m0.nu, soc=soc, damping=0.0 if servo.get("back_emf") else float(m0.dof_damping[self._act_dof[0]]),
                                  servo=identified_servo() if strong else None,
                                  profile=os.environ.get("QUARK_POWER", self.build.power)) if real_parts else None
        self.down_s = down_s  # a fallen robot stays down this long before someone stands it up (0: at once)
        self.down_until = -1.0
        self._settled_at = 0.0  # the parts' model is not stepped until this time (see step)
        self.collapsed = False  # the battery cut out and it fell: it lies there for the rest of the scene (one fall, not one a second)
        self.time_down = 0.0
        self.policy = ort.InferenceSession(str(policy), providers=["CPUExecutionProvider"])
        more = json.loads(side.read_text()) if side.exists() else {}
        self.turn_least = more.get("turn_least")  # the least turn on the spot they answer, rad/s (None: quark/steer.py LEAST)
        if more.get("sides") or more.get("second"):
            self.legs = Legs(self.policy, more.get("sides"), more.get("second"), side.parent)
        self.made_with = dict(policy=str(policy), build=build, gentle_head=gentle_head, reachable_head=reachable_head, smart_gaze=smart_gaze)
        self.model = self.env.model
        self._data = mujoco.MjData(self.model)  # for kinematics queries
        self._head = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "head")
        self.t = 0.0
        self.falls = 0
        self.command = np.zeros(7)
        self._obs = self.env.first_obs["state"]
        if self._rest:
            from .rest import Rest

            self.rest = Rest(self.env.default_actuator, cfg.action_scale, cfg.ctrl_dt, guessed=self.env.touch is not None)
            if self.env.touch is not None:
                self.env.touch.rest = self.rest
        self._home = np.asarray(self.env.L.home_qpos, dtype=np.float64).copy()
        # a ball in this floor's physics (quark/house.py Floor.ball) comes last in the state: seven numbers of position, six of speed
        self.nq = len(self._home) - (7 if floor is not None and getattr(floor, "ball", None) is not None else 0)
        self.has_ball = self.nq < len(self._home)
        if straight_ball and self.has_ball:
            from .house import ROLLS

            for x in (self.env.model, self.env.models[0]):
                x.geom_condim[x.geom("ball").id] = 3
            self.env.ball_slows = ROLLS
        if smart_gaze:
            self._gaze_table_reachable()
        else:
            self._gaze_table()
        self.place(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ gaze

    def _head_dir_local(self, neck_pitch: float, head_pitch: float, head_yaw: float) -> np.ndarray:
        """Direction of the face in the trunk's frame for given head joint offsets (trunk level, facing +x)."""
        d, L = self._data, self.env.L
        q = self._home.copy()
        q[3:7] = [1.0, 0.0, 0.0, 0.0]
        adr = np.asarray(L.actuator_qpos_adr)[HEAD]
        q[adr[:3]] += [neck_pitch, head_pitch, head_yaw]
        d.qpos[:] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xmat[self._head].reshape(3, 3)[:, 0].copy()

    def _gaze_table(self) -> None:
        """Tabulate head joint offsets for a grid of gaze directions (azimuth, elevation in the trunk frame)."""
        self._az = np.linspace(-1.7, 1.7, 35)
        self._el = np.linspace(-0.9, 0.9, 19)
        table = np.zeros((len(self._az), len(self._el), 3))
        for i, az in enumerate(self._az):
            for j, el in enumerate(self._el):
                want = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
                x = np.array([-el * 0.4, -el * 0.6, az])  # neck pitch, head pitch, head yaw (positive pitch looks down)
                for _ in range(12):  # Gauss-Newton with a small ridge, inside the joint ranges
                    f = self._head_dir_local(*x) - want
                    J = np.stack([(self._head_dir_local(*(x + e)) - self._head_dir_local(*x)) / 1e-4 for e in np.eye(3) * 1e-4], axis=1)
                    x = x - np.linalg.solve(J.T @ J + 1e-3 * np.eye(3), J.T @ f)
                    x = np.clip(x, _LO[3:6], _HI[3:6])
                table[i, j] = x
        self._gaze = table

    def _gaze_table_reachable(self) -> None:
        """The same table built only from poses the real head can reach: for each direction, the reachable pose
        whose face points closest to it. (Looking up is what the neck is short of: 31 degrees straight ahead,
        17 with the head turned a radian to the side. Without this the head is first aimed at a pose inside the
        trunk and then pulled back, which lands well short of the best it could do.)"""
        self._az = np.linspace(-1.7, 1.7, 35)
        self._el = np.linspace(-0.9, 0.9, 19)
        n = np.linspace(_LO[3], _HI[3], 17)
        p = np.linspace(_LO[4], _HI[4], 17)
        y = np.linspace(_LO[5], _HI[5], 31)
        poses = np.array([[a, b, c] for a in n for b in p for c in y])
        ok = head_gap(np.concatenate([poses, np.zeros((len(poses), 1))], axis=1)) >= MARGIN + 0.002
        poses = poses[ok]
        dirs = np.array([self._head_dir_local(*q) for q in poses])
        effort = 0.004 * np.abs(poses).sum(axis=1)  # between equally good poses, the one nearer to neutral
        table = np.zeros((len(self._az), len(self._el), 3))
        for i, az in enumerate(self._az):
            for j, el in enumerate(self._el):
                want = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
                table[i, j] = poses[int(np.argmax(dirs @ want - effort))]
        self._gaze = table

    def gaze_command(self, direction_world: np.ndarray, yaw: float | None = None) -> np.ndarray:
        """Head joint offsets (neck pitch, head pitch, head yaw) that point the face along a world direction,
        as far as the neck allows."""
        yaw = self._yaw() if yaw is None else yaw
        c, s_ = np.cos(-yaw), np.sin(-yaw)
        x, y, z = direction_world / (np.linalg.norm(direction_world) + 1e-9)
        lx, ly = c * x - s_ * y, s_ * x + c * y
        az = float(np.clip(np.arctan2(ly, lx), self._az[0], self._az[-1]))
        el = float(np.clip(np.arcsin(np.clip(z, -1, 1)), self._el[0], self._el[-1]))
        fi = (az - self._az[0]) / (self._az[1] - self._az[0])
        fj = (el - self._el[0]) / (self._el[1] - self._el[0])
        i, j = min(int(fi), len(self._az) - 2), min(int(fj), len(self._el) - 2)
        a, b = fi - i, fj - j
        T = self._gaze
        return (1 - a) * (1 - b) * T[i, j] + a * (1 - b) * T[i + 1, j] + (1 - a) * b * T[i, j + 1] + a * b * T[i + 1, j + 1]

    # ------------------------------------------------------------------ pose

    def _yaw(self) -> float:
        w, x, y, z = self.env.qpos[0, 3:7]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def place(self, x: float, y: float, yaw: float) -> None:
        """Stand the duck at (x, y) facing yaw, at rest. On a house floor: at the nearest spot to there with no toy
        or lip under its feet (a robot set down on one is thrown), and the rug's thickness higher on the rug."""
        env = self.env
        if self.getup:
            self.getup.phase = ""
        q = self._home.copy()
        ball = self.ball_state()
        if self.floor is not None:
            x, y = self._lumps.clear_spot(x, y)
            q[2] += self._lumps.lift(x, y)
        q[0], q[1] = x, y
        q[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        env.qpos[0] = q
        env.qvel[0] = 0.0
        self._put_ball(ball)  # (the ball stays where it is)
        q = env.qpos[0].copy()
        # the controller starts afresh too: with the last tumble's motor targets still set, the robot is yanked
        # towards them and falls again at once
        env.clean_bookkeeping(np.array([True]))
        env.memory[:] = np.nan
        env._head_vel = None
        if self.pace is not None:
            self.pace.reset()
        if self.rest is not None:
            self.rest.reset()
        if self.legs is not None:
            self.legs.reset()
        self._settled_at = getattr(self, "t", 0.0) + 0.5
        self._lumps.set_down(x, y)
        mujoco.mj_resetData(self.model, self._data)
        self._data.qpos[:] = q
        mujoco.mj_forward(self.model, self._data)
        env.warmstart[0] = self._data.qacc
        if self.fresh_start:
            env.qpos[0, 2] += SOLES
            env.command[0], env.warmstart[0] = 0.0, 0.0
            sim = env._physics(np.asarray(env.default_actuator, dtype=np.float64).reshape(1, -1))
            self._obs = env._get_obs(sim, sim.contact)["state"]

    def delay(self, ms: float) -> None:
        """From now on every order reaches the servos this long after what it answers was felt."""
        env = self.env
        k = int(round(ms / (1000.0 * env.cfg.sim_dt)))
        env.cfg = dataclasses.replace(env.cfg, steady_lag=True)
        env.lag, env.lag_part = np.array([k // env.cfg.n_substeps]), np.array([k % env.cfg.n_substeps])
        env.action_history = np.zeros((1, max(int(env.lag[0]) + 1, 3), 14))
        if self.getup:
            self.getup.lag = min(int(env.lag[0]), 3)
        if self.kick:
            self.kick.lag = min(int(env.lag[0]), 3)

    def ball_state(self) -> np.ndarray | None:
        """The ball in the physics: position (3), orientation (4), velocity (3), spin (3); None without one."""
        return np.concatenate([self.env.qpos[0, self.nq:], self.env.qvel[0, -6:]]) if self.has_ball else None

    def _put_ball(self, state) -> None:
        if state is not None:
            self.env.qpos[0, self.nq:], self.env.qvel[0, -6:] = state[:7], state[7:]

    def set_ball(self, pos, vel=(0.0, 0.0, 0.0)) -> None:
        """Lay or roll the ball: where its middle is (x, y, z) and how fast it goes."""
        self._put_ball(np.array([*pos, 1.0, 0.0, 0.0, 0.0, *vel, -vel[1] / 0.045, vel[0] / 0.045, 0.0], dtype=np.float64))

    def state(self, fell: bool = False) -> BodyState:
        d = self._data
        d.qpos[:] = self.env.qpos[0]
        mujoco.mj_kinematics(self.model, d)
        R = d.site_xmat[self._head].reshape(3, 3)
        w, x, y, z = self.env.qpos[0, 3:7]
        up = 1 - 2 * (x * x + y * y)
        return BodyState(t=self.t, pos=self.env.qpos[0, :3].copy(), yaw=self._yaw(), vel=self.env.qvel[0, :2].copy(), up=float(up),
                         fell=fell, head_pos=d.site_xpos[self._head].copy(), head_dir=R[:, 0].copy(), qpos=self.env.qpos[0, : self.nq].copy(),
                         load=None if self.env.last_force is None else self.env.last_force / np.maximum(self._base_force[:, 1], 1e-6))

    # ------------------------------------------------------------------ step

    def _beside_an_edge(self, command) -> np.ndarray:
        """The kicker walks up to its ball, and the floor may end on the way: no step further then; and a ball less than 30 cm from there is left, as is one that it would have to kick within 28 cm
        of it, on one foot (robot/mind/kick.py does the same by the robot's own two sensors)."""
        e = self.edge_sense(self.env.qpos[0, :2], self._yaw())
        if e is None:
            return command
        if e < 0.28 or float(np.hypot(*(self.kick.sense.p[0] - np.array([e, 0.0])))) < 0.30:
            self.kick.stop(self, "too near an edge")
            return np.zeros(7)
        command = np.array(command, dtype=np.float64)
        command[0], command[1] = min(command[0], 0.0), 0.0
        return command

    def step(self, command) -> BodyState:
        """Advance one control step (20 ms) following ``command`` (clipped to what the policy knows)."""
        if self.getup and self.getup.phase:
            if self.kick and self.kick.phase:
                self.kick.stop(self, "fell")
            return self.getup.step(self)
        if self.kick and self.kick.phase:
            if self.collapsed or self.t < self.down_until:
                self.kick.stop(self, "fell")
            else:
                if self.kick.phase != "swing":
                    command = self.kick.command(self)
                    if self.edge_sense is not None and self.kick.phase:
                        command = self._beside_an_edge(command)
                if self.kick.phase == "swing":
                    s = self.kick.swing(self)
                    return s if s is not None else self._over((float(self.env.qpos[0, 0]), float(self.env.qpos[0, 1]), self._yaw()))
        cmd = np.clip(np.asarray(command, dtype=np.float64), self._lo, self._hi)
        if self.collapsed:  # no power: nothing moves again until someone charges it
            self.command = np.zeros(7)
            self.t += self.dt
            self.time_down += self.dt
            st = self.state(False)
            st.down = True
            return st
        if self.reachable_head:
            cmd[3:7] = clamp_head(cmd[3:7])
        down = self.t < self.down_until
        if down:  # on the ground, waiting to be stood up: nothing it is asked to do happens
            cmd = np.zeros(7)
            self.time_down += self.dt
        self.command = cmd
        env = self.env
        if self.pace is not None and not down:
            cmd = np.concatenate([self.pace.adjust(cmd[:3], self._obs[0]), cmd[3:]])
        env.command[0] = cmd
        before = (env.qpos[0, 0], env.qpos[0, 1], self._yaw())
        self._apply_power()
        standing = (env.qpos[0].copy(), env.qvel[0].copy()) if self.getup else None
        action = self.legs(self._obs, self.command) if self.legs else self.policy.run(None, {"obs": self._obs.astype(np.float32)})[0]
        if self.rest is not None and not down:
            action = self.rest.adjust(action[0].astype(np.float64), self._obs[0], self.command[:3])[None]
        self._lumps.follow(before[0], before[1])
        ball = self.ball_state()
        obs, _, done, _, _ = env.step(action)
        self._obs = obs["state"]
        self.t += self.dt
        # (not in the half second after it is set down: the model's start pose has the soles in the floor, and the jolt of
        # settling draws a current no real robot draws when stood on its feet; at low charge it tripped the battery at t = 0.1 s)
        if self.power is not None and env.last_force is not None and self.t >= self._settled_at:
            self.power.step(env.last_force, env.qvel[0][self._act_dof], self.dt)
        if self.floor is not None:  # which toys a foot is against (the contacts of the last physics step)
            d, tg = env._datas[0], self._lumps.toy_geoms
            self.touched = {tg[g] for c in d.contact[: d.ncon] for g in (int(c.geom1), int(c.geom2)) if g in tg} if tg else set()
        fell = bool(done[0])
        if self.kick and self.kick.phase and (fell or (self.getup and self.getup.fallen(self))):
            self.kick.stop(self, "fell")
        if self.getup and (fell or self.getup.fallen(self)):
            if fell:  # (past 90 degrees within one step: the environment has set it back to its start; undo that)
                env.qpos[0], env.qvel[0] = standing
            return self.getup.fall(self, before)
        if fell:  # the environment has reset itself to its start pose: stand the duck up where it fell
            self.falls += 1
            self.helps += 1
            self._put_ball(ball)  # (the environment's fresh start took the ball back too)
            self.place(*before)
            if self.down_s > 0:
                self.down_until = self.t + self.down_s
            if self.power is not None and self.power.dead:
                self.collapsed = True
        st = self.state(fell)
        st.down = down or (fell and self.down_s > 0)
        return st

    def _over(self, before) -> BodyState:
        """It went over in a kick: it gets up by itself, or is stood up where it was."""
        if self.getup:
            return self.getup.fall(self, before)
        self.falls += 1
        self.helps += 1
        self.place(*before)
        if self.down_s > 0:
            self.down_until = self.t + self.down_s
        s = self.state(True)
        s.down = self.down_s > 0
        return s

    def _apply_power(self) -> None:
        """The motors are as strong as the supply voltage, their heat and their protection leave them."""
        if self.power is None:
            return
        scale = self.power.torque_scale()
        m0 = self.env.models[0]
        m0.actuator_forcerange[:] = self._base_force * scale[:, None]
        m0.actuator_gainprm[:, 0] = self._base_gain * scale
        m0.actuator_biasprm[:, 1] = -self._base_gain * scale

    def head_rate(self) -> float:
        """How fast the fastest head servo is turning now, rad/s (what it is asked for can be a step of any size)."""
        return float(np.abs(self.env.qvel[0][self._act_dof[HEAD]]).max())

    def shove(self, vx: float, vy: float) -> None:
        """A push: the trunk is given this much extra velocity (m/s, world frame), as a hand or a toddler would."""
        self.env.qvel[0, 0] += vx
        self.env.qvel[0, 1] += vy

    def carried_back(self, x: float, y: float, yaw: float, seconds: float = 0.0) -> None:
        """It went somewhere it must never go (down the stairs): someone carries it back and stands it at (x, y).
        It does nothing for ``seconds`` (as after a fall, when falls cost time)."""
        self.stairs += 1
        self.place(x, y, yaw)
        if seconds > 0:
            self.down_until = self.t + seconds


    def walk_floor(self) -> float | None:
        """The state of charge below which this robot cannot walk: the battery's protection cuts out under the load of
        walking. It depends on the parts' model (quark/parts.py: the path resistance above all), so it is measured, not
        assumed: robots like this one are walked from different charges until the charge is found at which the pack
        just survives 25 s. Measured once per parts model and legs, and kept in work/walk_floor.json."""
        if self.power is None:
            return None
        import dataclasses
        import hashlib
        import json

        key = hashlib.sha1(json.dumps(["v2", dataclasses.asdict(self.power.servo), dataclasses.asdict(self.power.battery), Path(self.made_with["policy"]).name,
                                       self.made_with["build"]], sort_keys=True, default=str).encode()).hexdigest()[:12]
        f = ASSETS.parent / "work" / "walk_floor.json"
        known = json.loads(f.read_text()) if f.exists() else {}
        if key not in known:
            def walks(soc: float) -> bool:
                """Two robots, half a minute each of walking flat out with a turn on the spot every few seconds."""
                for seed in (1, 2):
                    b = Body(seed=seed, real_parts=True, soc=soc, **self.made_with)
                    for i in range(30 * 50):
                        turning = (i // 50) % 6 >= 4
                        b.step(np.array([0.0 if turning else 0.12, 0.0, 0.7 if turning else 0.0, 0.0, 0.0, 0.0, 0.0]))
                        if b.power.dead:
                            return False
                return True

            lo, hi = 0.15, 0.98
            if not walks(hi):
                lo = hi  # it cannot walk at all on this battery
            else:
                while hi - lo > 0.02:
                    mid = 0.5 * (lo + hi)
                    lo, hi = (lo, mid) if walks(mid) else (mid, hi)
            known = json.loads(f.read_text()) if f.exists() else {}
            known[key] = round(hi, 3)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(known, indent=1))
        return float(known[key])


class Legs:
    """Which legs do what, where one network does not do everything well (generation 20).

    ``sides``: a network that does one side of a turn better than the other is asked only for the better one: what is to go the other way is shown to it in a
    mirror, and what it does is mirrored back (metal-mjx duck/mirror.py). {"turn": 1}: left is its good side.
    ``second``: another network for the kinds of ask the first does poorly: {"legs": "body_walk_v8.onnx", "for": ["back", "aside", "spin"]};
    ``sides`` in it say the same of its steps to the side: {"aside": -1}, to the right.

    The two see the same observation, the last actions in it included (mirrored along with it), and mean the same by an action, so a change is no jerk. It comes only
    when another kind of thing is asked, with both feet down, or after a third of a second whatever the feet do."""

    TURN, STEER, ASIDE, BACK, WAIT = 0.15, 0.9, 0.025, 0.02, 15  # rad/s on the spot, and while walking ahead (gentler bends it does as well either way), m/s, m/s, steps
    SPIN = 1.3  # rad/s on the spot: a quick turn
    GOING = 0.15  # m/s: walking ahead this fast, a little to the side (as on a lap round the table) stays with the first: 14 falls in 48 laps with the second, whose steps those then were

    def __init__(self, first, sides: dict | None = None, second: dict | None = None, folder: Path = ASSETS):
        from duck.mirror import action_mirror, obs_mirror

        self.sides, self.kinds, self.nets = sides or {}, tuple((second or {}).get("for", ())), [first]
        self.aside = (second or {}).get("sides", {}).get("aside", 0)
        if second:
            self.nets.append(ort.InferenceSession(str(folder / second["legs"]), providers=["CPUExecutionProvider"]))
        self.obs, self.act, self.changes = obs_mirror(107), action_mirror(), 0
        self.reset()

    def reset(self) -> None:
        self.now, self.due = (0, False), 0  # which network, and whether it sees a mirror

    def wanted(self, ask) -> tuple[int, bool]:
        ahead, left, turn = (float(v) for v in ask[:3])
        if ("aside" in self.kinds and abs(left) > self.ASIDE and ahead < self.GOING) or ("back" in self.kinds and ahead < -self.BACK) \
                or ("spin" in self.kinds and abs(ahead) < 0.06 and abs(turn) > (self.SPIN if self.now[0] == 0 else 0.85 * self.SPIN)):
            return 1, bool(self.aside and abs(left) > self.ASIDE and np.sign(left) != self.aside)
        good = self.sides.get("turn", 0)
        if good and abs(turn) > (self.STEER if ahead > 0.06 else self.TURN):
            return 0, bool(np.sign(turn) != good)
        return 0, self.now[1]  # (nothing with a side to it: as it is)

    def __call__(self, obs: np.ndarray, ask) -> np.ndarray:
        want = self.wanted(ask)
        if want == self.now:
            self.due = 0
        else:
            self.due += 1
            if (obs[0, 97] and obs[0, 98]) or self.due >= self.WAIT:
                self.now, self.due, self.changes = want, 0, self.changes + 1
        k, mirrored = self.now
        if not mirrored:
            return self.nets[k].run(None, {"obs": obs.astype(np.float32)})[0]
        (o, so), (a, sa) = self.obs, self.act
        return self.nets[k].run(None, {"obs": (obs[:, o] * so).astype(np.float32)})[0][:, a] * sa


SETTLED_S, STIR = 2.2, (0.25, 1.6)  # robot/feet.py: s; rad/s, and m/s^2 off one g
OWN_HEAD, HEAD_S = 0.5, 0.4  # likewise (its HEAD)


class _Touch:
    """The robot's own guess of which foot is down (robot/load.py), from what its servos report. ``right``: how often it was, foot by foot."""

    FULL = 6.6  # N m: what a servo's position loop would make at full voltage by the identified model: its load register is what it asks for over this

    def __init__(self, env, gain: float, own_head: bool = False):
        """``own_head``: it knows that its own head stirs it as well (robot/feet.py ``HEAD``; touch="load+head", from generation 21). Without that it takes its head for a hand, and treads on the
        spot whenever it looks about. And from then on the servos' load is that of the aim they can take: the legs of 21 send their knees to 95 degrees in the crouch, the motor's range ends at 90 (there
        the robot's program and MuJoCo stop as well), and load worked out from the 95 was a push that nobody made: both feet on the floor, none felt, and 9 of 24 robots never stood at ease."""
        from types import SimpleNamespace

        from robot.load import FromLoad

        self.rest, self.stirred = None, False
        self.env, self.own_head, self.head = env, own_head, 0.0
        self.L, self.gain, self.right, self.asked = env.L, gain, 0, 0
        self.back = np.maximum(self.L.backlash_qpos_adr, 0)
        self.has = self.L.backlash_qpos_adr >= 0
        self.guess, self.reading = FromLoad(SimpleNamespace(home=np.asarray(env.default_actuator, dtype=np.float64).copy())), SimpleNamespace
        self.true = None

    def __call__(self, sim, ctrl) -> np.ndarray:
        q, L = sim.qpos[0], self.L
        if self.own_head:
            ctrl = np.clip(ctrl, *self.env.models[0].actuator_ctrlrange.T)
        joint = q[L.actuator_qpos_adr]
        gyro, acc = sim.gyro[0], sim.accelerometer[0]
        self.guess.know(ctrl[0], gyro, acc)
        got = self.guess.read(self.reading(load=np.clip(self.gain * (ctrl[0] - joint) / self.FULL, -1.0, 1.0), angle=joint + q[self.back] * self.has, speed=sim.qvel[0][L.actuator_dof_adr]))
        # (robot/feet.py) at ease, legs nearly straight, friction holds the servos and their load says nothing about the floor: it stands on both until something
        # stirs it; for the moment in which it straightens up nothing counts as that
        at = self.rest.t if self.rest is not None and self.rest.on else 0.0
        if self.own_head:
            sent = getattr(self.env, "_head_vel", None)
            self.head = max(self.head * (1.0 - 0.02 / HEAD_S), 0.0 if sent is None else float(np.abs(sent).max()))
        if at < SETTLED_S:
            self.stirred = False
        elif np.linalg.norm(gyro) > STIR[0] + OWN_HEAD * self.head or abs(np.linalg.norm(acc) - 9.81) > STIR[1]:
            self.stirred = True
        if at > 0.0:
            got = np.full(2, not self.stirred)
        self.true = np.asarray(sim.contact[0], dtype=bool)
        self.right, self.asked = self.right + int((got == self.true).sum()), self.asked + 2
        return got[None]


SOLES = 0.0135  # m: how far inside the floor the model's standing pose has its soles
FALLEN_UP = 0.5  # leaning 60 degrees: it will not come back from that
STILL_S = 0.5  # it lies still for this long before it starts to get up
GETUP_S = 12.0  # and is stood up if it is not on its feet by then


class _Riser:
    """A fallen robot lies where it is until it is still, gets up with the getting-up policy, and hands back to the walking
    policy. It works only from what the robot measures: joint angles and speeds, gyro, accelerometer, foot switches."""

    def __init__(self, policy: str | Path, seed: int, one_switch: bool = False):
        from duck import getup as G

        self.one_switch = one_switch

        self.G, self.task = G, G.register()
        side = Path(policy).with_suffix(".json")
        if side.exists():
            import json

            c = json.loads(side.read_text()).get("controller", {})
            now = dict(rate=G.RATE, pull=G.PULL, lead=G.LEAD, tau=G.TAU, obs=G.OBS)
            if any(abs(c[k] - v) > 1e-9 for k, v in now.items() if k in c):
                raise ValueError(f"{policy} was trained with another controller ({c}) than duck/getup.py has now ({now})")
        self.net = ort.InferenceSession(str(policy), providers=["CPUExecutionProvider"])
        self.rng = np.random.default_rng(seed + 90_000)  # its own draws: the walking robot's stay as they are
        self.phase = ""  # "" on its feet, "down" lying still, "up" getting up
        self.log: list[dict] = []  # one entry per fall: seconds lying, seconds getting up, and whether it was helped

    def fit(self, body: "Body") -> None:
        """This robot's own stops and shell, and a contact solver good enough for a dozen contacts at once."""
        G, rng, m, L = self.G, self.rng, body.env.models[0], body.env.L
        for x in (m, body.env.model):
            x.opt.iterations, x.opt.ls_iterations = G.SOLVER
            G.check_everything(x)
        stops = m.actuator_trnid[:, 0]
        m.jnt_range[stops] += G.R(rng.uniform(-G.STOPS_VARY, G.STOPS_VARY, (len(stops), 2)))
        self.pieces = np.array(list(G.piece_geoms(m).values()))
        self.shell, self.lag = float(rng.uniform(*G.SHELL_RANGE)), int(rng.integers(0, 4))
        m.geom_friction[self.pieces, 0] = self.shell
        self.plane = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.rug = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "house_rug")
        self.lo, self.hi = G.reach(L.actuator_names)
        self.home = L.home_qpos[L.actuator_qpos_adr].copy()
        self._soft(body)

    def _soft(self, body) -> None:
        """The shell meets the floor as softly as the sole does: the rug's softness on the rug."""
        m = body.env.models[0]
        on_rug = self.rug >= 0 and body._lumps.lift(*body.env.qpos[0, :2]) > 0
        m.geom_solref[self.pieces, 0] = m.geom_solref[self.rug if on_rug else self.plane, 0]

    # what the robot itself measures
    def _measure(self, body, sim) -> None:
        G, L, u = self.G, body.env.L, lambda k: self.rng.uniform(-1, 1, k)
        back = L.backlash_qpos_adr
        q = sim.qpos[0]
        self.angle = q[L.actuator_qpos_adr] + np.where(back >= 0, q[np.maximum(back, 0)], 0.0) + u(14) * G.NOISE["angle"]
        self.speed = sim.qvel[0][L.actuator_dof_adr] + u(14) * G.NOISE["speed"]
        self.gyro, self.acc = sim.gyro[0] + u(3) * G.NOISE["gyro"], sim.accelerometer[0] + u(3) * G.NOISE["acc"]
        self.contact = np.asarray(sim.contact[0]).astype(np.float64)
        self.up = G.feel_up(self.up, self.gyro, self.acc)

    def fallen(self, body) -> bool:
        w, x, y, z = body.env.qpos[0, 3:7]
        return 1 - 2 * (x * x + y * y) < FALLEN_UP

    def fall(self, body, before) -> BodyState:
        """It has just gone over: the servos hold where they are."""
        env = body.env
        q = env.qpos[0]
        body.falls += 1
        self.phase, self.since, self.quiet, self.before = "down", 0.0, 0.0, before
        self.target = np.clip(q[env.L.actuator_qpos_adr], self.lo, self.hi)
        self.queue = np.tile(self.target, (4, 1))
        self.up = np.array([0.0, 0.0, 1.0])
        if body.power is not None and body.power.dead:  # no power: it lies there for good, as without a getting-up policy
            body.collapsed = True
            body.helps += 1
        s = body.state(True)
        s.down = True
        return s

    def lay(self, body, qpos: np.ndarray, target: np.ndarray) -> None:
        """Put the robot down lying (or in the air) in a given state, its servos holding ``target``: for the trials."""
        env = body.env
        env.qpos[0], env.qvel[0], env.warmstart[0] = qpos, 0.0, 0.0
        self.phase, self.since, self.quiet, self.before = "down", 0.0, 0.0, (float(qpos[0]), float(qpos[1]), 0.0)
        self.target, self.up = np.clip(target, self.lo, self.hi), np.array([0.0, 0.0, 1.0])
        self.queue = np.tile(self.target, (4, 1))

    def step(self, body) -> BodyState:
        G, env = self.G, body.env
        body.command = np.zeros(7)
        body._apply_power()
        body._lumps.follow(*env.qpos[0, :2])
        self._soft(body)
        self.queue = np.concatenate([self.target[None], self.queue[:3]])
        sim = env._physics(self.queue[self.lag][None])
        env.last_force = sim.actuator_force[0].copy()
        body.t += body.dt
        body.time_down += body.dt
        self.since += body.dt
        if body.power is not None:
            body.power.step(env.last_force, env.qvel[0][body._act_dof], body.dt)
        self._measure(body, sim)
        helped = False
        if self.phase == "down":
            calm = np.linalg.norm(self.gyro) < 0.5 and abs(np.linalg.norm(self.acc) - 9.81) < 1.0
            self.quiet = self.quiet + body.dt if calm else 0.0
            if self.quiet >= STILL_S or self.since > 4.0:
                self.phase, self.lay_s, self.since, self.stood = "up", self.since, 0.0, 0
                self.up = self.acc / np.linalg.norm(self.acc)
                self.acts = [np.zeros(14)] * 3
        if self.phase == "up":
            obs = G.observation(self.up, self.gyro, self.acc, self.angle, self.speed, self.target, self.contact, self.acts, self.home)
            action = self.net.run(None, {"obs": obs[None]})[0][0].astype(np.float64)
            self.target = G.move_targets(self.target, action, self.angle, self.home, self.lo, self.hi)
            self.acts = [action, *self.acts[:2]]
            both = self.contact.all()
            ready = self.up[2] > 0.97 and (both or self.one_switch) and np.abs(self.angle - self.home).max() < 0.35 and np.linalg.norm(self.gyro) < 0.8
            # (upright, joints as in standing and quiet is standing, whatever a switch says; without both it takes twice as long to believe: robot/getup.py)
            self.stood = self.stood + (1 if both else 0.5) if ready else 0
            if self.stood >= 25:
                self._hand_back(body, sim)
            elif self.since >= GETUP_S:
                helped = True
        if helped or (body.power is not None and body.power.dead):
            helped = True
            body.helps += 1
            self.log.append(dict(lay=self.since if self.phase == "down" else self.lay_s, up=self.since, helped=True))
            body.place(*self.before)
            if body.down_s > 0:
                body.down_until = body.t + body.down_s
            body.collapsed = body.power is not None and body.power.dead
        s = body.state(False)
        s.down, s.getting_up, s.helped = bool(self.phase) or helped, self.phase == "up", helped
        return s

    def _hand_back(self, body, sim) -> None:
        """On its feet: the walking policy goes on from this pose, with a clean memory."""
        env = body.env
        self.log.append(dict(lay=self.lay_s, up=self.since, helped=False))
        self.phase = ""
        env.clean_bookkeeping(np.array([True]))
        env.memory[:] = np.nan
        env._head_vel = None
        for keeper in (body.pace, body.rest):
            if keeper is not None:
                keeper.reset()
        env.motor_targets[0] = self.target
        env.balance[0, :3] = self.up
        env.command[0] = 0.0
        body._obs = env._get_obs(sim, sim.contact)["state"]
