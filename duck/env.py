# Copyright 2025 DeepMind Technologies Limited
# Copyright 2025 Antoine Pirrone - Steve Nguyen
# Copyright 2025 The Brax Authors.
#
# Upstream portions licensed under the Apache License, Version 2.0.
# See NOTICE.md and hardware/cad/upstream/LICENSE.
#
# Modified for Quark. The Open Duck joystick task, Brax episode wrapper and
# MuJoCo Playground reset wrapper now run in batches with NumPy and MuJoCo.

"""Batched native-MuJoCo port of the upstream Open Duck Mini v2 joystick task.

This follows upstream ``playground/open_duck_mini_v2/joystick.py`` (Apache-2.0,
Copyright 2025 DeepMind Technologies Limited / Antoine Pirrone / Steve Nguyen)
step for step, together with the two brax wrappers the upstream trainer puts
around it (``EpisodeWrapper`` and mujoco_playground's ``BraxAutoResetWrapper``).

Physics runs either on the Apple GPU (``backend="metal"``, the metal_mjx
engine, a port of MJX) or in native MuJoCo on a CPU thread pool
(``backend="cpu"``, ``mujoco.rollout``); everything else is vectorised numpy
over the environments.
"""

from __future__ import annotations

import dataclasses
import os

import mujoco
import json

import numpy as np
from mujoco import rollout

from . import model as M


HEAD_ACTUATORS = slice(5, 9)  # neck pitch, head pitch, head yaw, head roll


@dataclasses.dataclass
class EnvConfig:
    """Upstream ``default_config()`` values."""

    ctrl_dt: float = 0.02
    sim_dt: float = 0.002
    episode_length: int = 1000
    action_scale: float = 0.25
    dof_vel_scale: float = 0.05
    max_motor_velocity: float = 5.24  # rad/s
    # noise
    noise_level: float = 1.0
    action_min_delay: int = 0  # env steps
    action_max_delay: int = 3  # env steps (exclusive, as in upstream's randint)
    noise_hip_pos: float = 0.03
    noise_knee_pos: float = 0.05
    noise_ankle_pos: float = 0.08
    noise_joint_vel: float = 2.5
    # Upstream's joint noise is laid on by a wrong index (duck/model.py make_layout): on the left leg, the neck and one joint of the right leg, and none on the
    # other four; and its speeds are off by up to 2.5 rad/s, as much as a walking leg's joints turn. A real servo says its angle in 4,096 counts a turn.
    noise_joints: float = -1.0  # rad, either way, the same for every joint (negative: upstream's, by its wrong index)
    encoders: bool = False  # the robot reads its joints as the real one does: 12 bits a turn, up to a millisecond old, and a speed is the difference of two readings
    # 20 ms apart. Whatever noise is asked for comes on top
    noise_gyro: float = 0.1
    noise_accelerometer: float = 0.05
    # rewards
    scale_tracking_lin_vel: float = 2.5
    scale_tracking_ang_vel: float = 6.0
    scale_torques: float = -1.0e-3
    scale_action_rate: float = -0.5
    scale_stand_still: float = -0.2
    scale_alive: float = 20.0
    scale_imitation: float = 1.0
    tracking_sigma: float = 0.01
    use_imitation_reward: bool = True
    imitate_own_frame: bool = False  # the reference walk's speed over the ground is ahead and to the left of the robot; upstream compares it with the room's x and y,
    # which is right for one heading and, over all of them, pays for going slowly
    push_calm: tuple[float, float] = (0.0, 0.0)  # share of the robots that nobody pushes; and of those pushed as in Quark's trial (quark/built.py): the trunk's
    # middle, 0.3 to 0.6 m/s, every 15 to 25 s. The rest are pushed as push_magnitude_range and so on say, which fells a robot far oftener than a home does
    use_motor_speed_limits: bool = True
    # pushes
    push_enable: bool = True
    push_interval_range: tuple[float, float] = (5.0, 10.0)
    push_magnitude_range: tuple[float, float] = (0.1, 1.0)
    roll_out: float = 0.0  # degrees: the hips are told to roll outwards no further than this (0: no limit). Past about 17 the thigh meets the body
    push_straight: float = 0.0  # share of the pushes that come from straight ahead or behind, give or take 15 degrees. A robot on two
    # feet side by side shrugs off a diagonal push; nearly all its falls are from these, and one push in six is one
    # commands
    lin_vel_x: tuple[float, float] = (-0.15, 0.15)
    lin_vel_y: tuple[float, float] = (-0.2, 0.2)
    ang_vel_yaw: tuple[float, float] = (-1.0, 1.0)
    neck_pitch_range: tuple[float, float] = (-0.34, 1.1)
    head_pitch_range: tuple[float, float] = (-0.78, 0.78)
    head_yaw_range: tuple[float, float] = (-1.5, 1.5)
    head_roll_range: tuple[float, float] = (-0.5, 0.5)
    head_range_factor: float = 1.0
    command_resample_steps: int = 500
    # Not in upstream, for a robot whose head is aimed by something other than the walking policy:
    # the four head servos take their targets from the command (rate-limited like every motor), the
    # head part of the command is resampled with this probability per step, and the walk part of a
    # new command is zero with probability stand_prob (negative: upstream's 10% all-zero rule).
    head_follows_command: bool = False
    head_resample_prob: float = 0.0
    stand_prob: float = -1.0
    # model randomization (upstream randomize.domain_randomize)
    domain_randomization: bool = True
    # Upstream's auto-reset puts a fallen robot back on its feet but leaves the task's bookkeeping as it was: the motor
    # targets and the last actions are still those of the tumble, so the robot is yanked towards them and often falls
    # again within a second or two. With clean_reset the bookkeeping starts afresh too, as it would for a real robot
    # that is picked up and restarted.
    clean_reset: bool = False
    # The second objective (2026-12-21), each part off at its default. Upstream's rewards pay a robot mostly for staying up
    # (alive: 20 against 2.5 for going at the speed asked), judge speed by the body's velocity at one instant (it sways
    # with every step), forgive any sideways error under 0.1 m/s, and say nothing about how the feet land or how the
    # body shakes.
    track_filter: float = 0.0  # s: judge speed and turning by a running mean over this long, with no dead band (0: upstream's way)
    track_sigma: tuple[float, float] = (0.003, 0.06)  # (m/s)^2: half the mark for being close, half for being on the way there
    track_sigma_yaw: tuple[float, float] = (0.04, 0.6)  # (rad/s)^2
    scale_impact: float = 0.0  # penalty (negative) per landing foot: its downward speed squared just before touching down
    scale_shake: float = 0.0  # penalty on the trunk's pitching and rolling rate, squared
    scale_slip: float = 0.0  # penalty on a planted foot's sliding speed, squared
    scale_power: float = 0.0  # penalty on the leg motors' winding torque squared, summed (heat and battery)
    power_standing: float = 1.0  # how many times dearer that torque is while it is asked to stand still: a home robot stands most of
    # the day, and legs left to themselves stand in the walking crouch with the knees pressed against each other's feet
    scale_jerk: float = 0.0  # penalty on the change of the change of the actions, squared
    tall_start: float = 0.0  # share of the robots that begin their episodes already standing tall (stand_crouch), so that the policy
    # finds out how good that is: from the walking crouch the way there leads through poses it knows nothing about, and it sinks onto the
    # knees' end stops instead. With it, all robots begin with their motors aimed at where their joints are
    tall_shove: bool = False  # a robot that begins standing tall is pushed within its first half second: a second later it has
    # sunk into its crouch, and what it does about a push from up there would never be practised
    still_legs: bool = False  # standing still is judged by the legs only: the head follows its own commands, and its distance from
    # rest (1.5 rad when it looks over its shoulder) and its speed drown what the legs could do about the stance
    still_beat: bool = False  # the beat it steps to reads (0, 0) while it is asked to stand still. Otherwise the only thing that tells
    # "stand" from "turn gently" is a command of 0 against one of 0.3, a third of that input's spread, and policies answer both by standing
    balance_obs: bool = False  # the policy is also told which way is up and how fast its trunk is moving, both worked out
    # from what the robot measures itself (see _sense_balance). Upstream gives it the raw gyro and accelerometer only
    balance_tau: float = 0.7  # s: how slowly the accelerometer corrects the gyro's idea of up
    balance_gain: float = 0.5  # how much of each step's leg odometry is believed
    noise_odometry: float = 0.1  # m/s: joint encoders, gear play and a sole that gives
    scale_answer: float = 0.0  # reward for the share of the asked speed and the asked turn that is delivered (needs track_filter): the
    # tracking rewards pay almost full marks for standing still when little is asked, and that is what a policy then does
    lag_ms: tuple = ()  # with steady_lag, instead of whole steps: (share, from, to) in ms, ...: from feeling to the servo's obeying, one draw a robot
    servo_ramp: float = 0.0  # rad/s: how fast the servo's own aim moves to where it is told, between physics steps (0: it jumps there at once)
    lag_share: tuple[float, ...] = ()  # with steady_lag: how many robots have a lag of 0, 1, 2, ... steps (shares; empty: all alike)
    answer_asked: bool = False  # and only what was asked counts: told to step aside, the turn that nobody asked for no longer earns half of it.
    # And it is judged by how far off it is, as a share of what was asked: too much counts like too little, and told to go ahead and aside
    # at once, going ahead alone is no longer nine tenths of it
    steady_lag: bool = False  # each robot keeps one control lag, as a real servo bus does, instead of a new one every 20 ms
    random_phase: bool = False  # each robot starts its episodes at its own point of the stride. Upstream (and every run here
    # until 2026-12-21) starts all of them at the same one and never lets them drift apart: with 20-step rollouts and a
    # 27- to 40-step stride, every PPO update then sees only part of a step, the same part for all 8,192 robots
    reward_floor: float = 0.0  # the least a step's reward (before the time step's factor) can be. Upstream: 0, which hides any
    # penalty large enough to matter at the moment it applies
    cmd_mix: bool = False  # walk commands as a home asks for them (see sample_command) instead of uniform in every direction
    cmd_second: bool = False  # instead of any mix: only what a robot's second set of legs is for (quark/body.py Legs): three in ten steps back, three
    # in ten steps straight to the side, two in ten to the side while going or turning, two in ten quick turns on the spot
    cmd_first: bool = False  # and only what the first set is for: seven in ten ahead (one in three of them slowly), bending up to 1 rad/s either way; three in
    # ten turns on the spot, to the left up to 1.4 rad/s, to the right up to 0.55 (quicker ones it is shown in the mirror)
    cmd_hard: bool = False  # with cmd_mix: the asks that are hard come as often as the easy ones: turns on the spot of any size alike (not mostly gentle ones),
    # and one ask in eight a step straight to the side. Legs that look far ahead (discount 0.995) otherwise stop answering what is rare and risky:
    # generation 20's first ones made 0.3 of a quick turn to the right and of a brisk step to the left (2026-12-22)
    scale_clearance: float = 0.0  # reward for lifting the swing foot (see DuckEnv._home_rewards)
    clearance_target: float = 0.022  # m
    scale_heat: float = 0.0  # penalty (negative) on the hottest leg servo's heating
    heat_tau: float = 3.0  # s
    heat_sustainable: float = 1.36  # N m RMS a servo can hold for ever (0.9 by the datasheet's constants)
    stand_pose: tuple[float, ...] | None = None  # standing still: the left leg's joints in degrees (hip yaw, roll, pitch, knee, ankle), mirrored
    # for the right; instead of stand_crouch. (0, 3, -27, 50, -23) has the soles level and the mass centre over their middle
    stand_crouch: float = 1.0  # standing still: this share of the walking crouch (0.4: tall)
    gait: str = ""  # a rebuilt reference gait from duck/gait.py GAITS ("": upstream's)
    robot: str = ""  # "parts": every body's mass, centre of mass and inertia from Quark's parts list
    robot_torque: float = 1.0  # servo strength of that robot against the model's 3.23 N m (0.59: the datasheet's 1.91)
    # The model has no self-collision, and over a third of upstream's head command range puts the head inside the
    # trunk (duck/clearance.py). With head_clearance, sampled head commands are pulled back to poses the real head
    # can reach. (In the GPU task logic they are drawn from a pool of such poses made ahead of time.)
    head_clearance: bool = False
    # The servo in the loop (metal_mjx/model.py ServoParams; GPU task logic only): gearbox friction that grows with
    # load, a battery bus shared by the servos, a winding temperature per servo. ``servo``: overrides of ServoParams'
    # fields. State of charge is drawn per environment and the winding temperatures per servo from these ranges, when
    # the environment is made; every episode of that environment starts from them.
    servo_model: bool = False
    servo: dict | None = None
    servo_soc: tuple[float, float] = (1.0, 1.0)
    servo_temp: tuple[float, float] = (25.0, 25.0)
    # reward terms on the servos' state: per watt of winding heat (i^2 R, all servos, averaged over the control
    # step) and per kelvin a winding is above servo_hot_from, summed over the servos. Negative scales penalise.
    scale_servo_heat: float = 0.0
    scale_servo_hot: float = 0.0
    servo_hot_from: float = 55.0
    # append each servo's temperature, (T - 25) / 50, and the supply, volts / 7.4, to the privileged observation
    servo_obs: bool = False
    # The robot as people build it (2026-12-22, build tolerances), each part off at its default: what the simulated robot
    # has perfect and a home-built one has not. What belongs to a robot is drawn once for it and stays (``DuckEnv._build_robots``).
    imu_tilt: float = 0.0  # degrees rms, pitch and roll each: how far from level the balance sensor sits
    imu_lean: float = 0.0  # degrees: and on average it reads this much nose down. Which way it errs is not all the same: legs that believe they lean
    # forwards when they stand level sit back and go over; the other way round four degrees do them no harm. Trained about +1.5, level is on their safe side
    imu_hold: float = 0.0  # chance a step that the balance sensor's sample is a bad one: the robot's program throws it away and uses the last again
    switch_late: float = 0.0  # share of the robots whose foot switches are read a step late
    switch_wrong: float = 0.0  # chance a step that a foot switch says the opposite (bounce; or the guess from the leg's load that stands in for it)
    touch_guess: float = 0.0  # share of the robots without foot switches: whether a foot is down is guessed from how hard the leg's servos push
    # (the contact estimator, the network the robot itself runs; right about 24 times in 25, wrong mostly as a foot lands or leaves)
    touch_bias: float = 1.0  # and each of them believes in "down" a little sooner or later than that network does (log odds, rms): a real duck's is another
    switch_dead: tuple[float, float] = (0.0, 0.0)  # shares of the robots with one switch that never closes, and with one that never opens
    push_head: float = 0.0  # share of the pushes that meet the head instead of the trunk
    push_head_scale: float = 0.6  # those are this much weaker (the head is a long lever: it takes half the push to fell the robot there)
    push_side: float = 0.0  # m: a push at the trunk meets it up to this far off the middle, along each axis
    push_lean: float = 0.0  # share of the pushes that last, 0.5 to 2 s: a cat, a hand, a door
    lean_force: tuple[float, float] = (0.5, 3.5)  # N at the head; twice that at the trunk
    past: int = 0  # steps of memory: what it felt and what it asked of its motors (PAST_COLS of the observation) at each of the last so many steps
    tell_robot: bool = False  # the policy is told it too: legs that know their own body, as no real robot's can (what a memory could gain at the very most)
    robot_obs: bool = False  # the critic (not the policy) is told how this robot was built: lag, zeros, tilt, switches, motors, floor
    heat_by_torque: bool = False  # with the servo model: the heat penalty from the running mean of torque squared all the same, not from the windings' temperatures

    @property
    def n_substeps(self) -> int:
        return int(round(self.ctrl_dt / self.sim_dt))


# what the memory (EnvConfig.past) keeps of each step's observation: gyro 3, joint angles 14, motor targets 14, foot switches 2
PAST_COLS = np.r_[0:3, 13:27, 83:97, 97:99]
ENCODER = 2 * np.pi / 4096  # rad: a count of the servos' encoders
_TOUCH: dict = {}


def touch_net() -> dict:
    """The robot's own guess of which foot is down (robot/data/load.npz; $DUCK_TOUCH names another file)."""
    if not _TOUCH:
        z = np.load(os.environ.get("DUCK_TOUCH") or M.ROOT / "robot" / "data" / "load.npz")
        # the servo's load register: its gain (39.31 N m/rad) times its error, over what it would make at full voltage by that model (6.6 N m)
        _TOUCH.update({k: np.asarray(z[k], dtype=np.float64) for k in z.files}, gain=39.31 / 6.6)
    return _TOUCH


SOLE_HALF_LENGTH = 0.05  # m: the sole is 103 mm long
REWARD_NAMES = ["tracking_lin_vel", "tracking_ang_vel", "torques", "action_rate", "alive", "imitation", "stand_still",
                "servo_heat", "servo_hot"]


@dataclasses.dataclass
class SimOut:
    """What the task reads from the simulator after a control step.

    ``qpos``/``qvel`` are the integrated state. Everything else is as of the
    last physics substep's forward pass, which is what both ``mjx.step`` and
    ``mj_step`` leave in their data (sensors, forces and contacts are computed
    before the integration).
    """

    qpos: np.ndarray
    qvel: np.ndarray
    gyro: np.ndarray
    accelerometer: np.ndarray
    local_linvel: np.ndarray
    upvector: np.ndarray
    global_angvel: np.ndarray
    gravity: np.ndarray  # imu site_xmat.T @ [0, 0, -1]
    quat: np.ndarray  # the imu's orientation
    feet_z: np.ndarray  # (n, 2) left, right
    feet_vel: np.ndarray  # (n, 6) left xyz, right xyz
    actuator_force: np.ndarray
    contact: np.ndarray  # (n, 2) bool, left, right


def quat_to_gravity(quat: np.ndarray) -> np.ndarray:
    """R(quat).T @ [0, 0, -1] for unit quaternions (w, x, y, z)."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return -np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1)


class DuckEnv:
    """``num_envs`` joystick environments stepped together."""

    def __init__(
        self,
        task: str = "flat_terrain_backlash",
        num_envs: int = 8192,
        cfg: EnvConfig | None = None,
        seed: int = 0,
        nthread: int | None = None,
        backend: str = "metal",
        model: mujoco.MjModel | None = None,
    ):
        if backend not in ("metal", "cpu"):
            raise ValueError(f"unknown backend {backend!r}")
        self.backend = backend
        self.cfg = cfg or EnvConfig()
        if self.cfg.servo_model and type(self) is DuckEnv:
            raise ValueError("the servo model runs in the GPU task logic only (backend gpu)")
        self.n = num_envs
        self.rng = np.random.default_rng(seed)
        # ``model``: a compiled variant of the task's model (for tests on other floors); CPU backend only
        self.model = model if model is not None else M.load_model(task, self.cfg.sim_dt)
        if self.cfg.robot and model is None:  # the robot of a parts list instead of the CAD's: on every backend
            from .rugged import INERTIALS, apply_inertials

            base = M.load_model(task, self.cfg.sim_dt)
            apply_inertials(self.model, json.loads(INERTIALS.read_text()), base)
            self.model.actuator_forcerange[:] *= self.cfg.robot_torque
        self.L = M.make_layout(
            self.model,
            {"hip_pos": self.cfg.noise_hip_pos, "knee_pos": self.cfg.noise_knee_pos, "ankle_pos": self.cfg.noise_ankle_pos},
        )
        self.models = M.randomized_models(self.model, num_envs, self.rng, self.cfg.domain_randomization)
        if self.cfg.use_imitation_reward:
            from .gait import reference

            self.prm = reference(self.cfg.gait)  # upstream's reference motions, or a rebuilt gait (duck/gait.py)
        else:
            self.prm = None
        self.ref_dim = self.prm.ndim if self.prm else 0

        self.nthread = nthread or os.cpu_count() or 1
        self._pool = rollout.Rollout(nthread=self.nthread)
        self._datas = [mujoco.MjData(self.model) for _ in range(self.nthread)]
        L = self.L
        ns = self.cfg.n_substeps
        self._state_in = np.zeros((num_envs, L.nstate))
        self._state_out = np.zeros((num_envs, ns, L.nstate))
        self._sens_out = np.zeros((num_envs, ns, self.model.nsensordata))
        self._ctrl_in = np.zeros((num_envs, ns, L.nu))
        self.engine = None
        if backend == "metal":
            from metal_mjx.engine import MetalEngine

            self.engine = MetalEngine(self.model, num_envs, nsub=1 if self.cfg.servo_ramp or self.cfg.lag_ms else ns, models=self.models)

        self.action_size = L.nu
        self._joint_noise = L.qpos_noise_scale if self.cfg.noise_joints < 0 else np.full(L.nu, self.cfg.noise_joints)
        self.default_actuator = L.home_ctrl.copy()
        self._has_backlash = L.backlash_qpos_adr >= 0
        self._backlash_adr = np.where(self._has_backlash, L.backlash_qpos_adr, 0)
        self._scales = np.array([getattr(self.cfg, f"scale_{k}") for k in REWARD_NAMES])
        self._foot_z0 = None
        self.heat = np.zeros((self.n, self.L.nu))
        self.vel_mean = np.zeros((self.n, 3))  # running mean of forward, sideways and turning speed (track_filter)
        self.balance = np.tile([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (self.n, 1))  # up and velocity, in the trunk's frame (balance_obs)
        self.feet_vz = np.zeros((self.n, 2))  # each foot's vertical speed one step ago (scale_impact)
        self._damping = self.model.dof_damping[self.L.actuator_dof_adr].copy()
        # where to stand when asked to stand still: the walking crouch, or taller (the legs' pitch joints at
        # ``stand_crouch`` of it): a tall stand costs the knees a third of the torque
        self._stand_pose = self.default_actuator.copy()
        pitch = [i for i in range(self.L.nu) if any(k in mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for k in ("hip_pitch", "knee", "ankle"))]
        self._stand_pose[pitch] *= self.cfg.stand_crouch
        if self.cfg.stand_pose is not None:
            leg = np.radians(self.cfg.stand_pose)
            self._stand_pose[0:5], self._stand_pose[9:14] = leg, leg * np.array([-1, -1, -1, 1, 1])
        self._still = np.r_[0:5, 9:14] if self.cfg.still_legs else np.arange(self.L.nu)
        self._arange = np.arange(num_envs)
        self.obs_size = None  # set by reset()
        # Every reset sets the robot down this far above the model's start pose (duck/rugged.py: above the
        # lumps). The first observation is still that of the start pose.
        self.start_lift = 0.0
        self._build_robots(seed)
        self.reset()

    # ------------------------------------------------------------------ as built

    def _build_robots(self, seed: int) -> None:
        """What each robot's builder got wrong, from a stream of its own (so that nothing else is drawn differently with it)."""
        c, n = self.cfg, self.n
        self._brng = rng = np.random.default_rng(seed + 6007)
        self.imu_off = np.radians(c.imu_tilt) * np.clip(rng.normal(size=(n, 2)), -2.5, 2.5)  # pitch, roll
        self.imu_off[:, 0] += np.radians(c.imu_lean)
        a, b = self.imu_off.T
        o, i = np.zeros(n), np.ones(n)
        Ry = np.stack([np.cos(a), o, np.sin(a), o, i, o, -np.sin(a), o, np.cos(a)], axis=1).reshape(n, 3, 3)
        Rx = np.stack([i, o, o, o, np.cos(b), -np.sin(b), o, np.sin(b), np.cos(b)], axis=1).reshape(n, 3, 3)
        self.imu_turn = Ry @ Rx  # the sensor's axes in the trunk's
        self.late = rng.random(n) < c.switch_late
        u, foot = rng.random(n), rng.integers(0, 2, n)
        self.dead = np.zeros((n, 2), dtype=np.int64)  # 0: works, 1: never closes, 2: never opens
        kind = np.where(u < c.switch_dead[0], 1, np.where(u < sum(c.switch_dead), 2, 0))
        self.dead[np.arange(n), foot] = kind
        self.guesses = rng.random(n) < c.touch_guess
        self.sooner = c.touch_bias * np.clip(rng.normal(size=n), -2.0, 2.0)
        self.lean = np.zeros((n, 7))  # steps left, impulse a step (world, N s), where it is met (trunk's frame)
        self.imu_last = np.zeros((n, 6))
        self.seen = np.zeros((n, 2), dtype=bool)
        self.memory = np.zeros((n, c.past, len(PAST_COLS)))
        self._push_table = None
        self.read_last = np.full((n, self.L.nu), np.nan)  # the joints' angles as last read (encoders)

    def robot_card(self) -> np.ndarray:
        """What the critic is told about each robot (EnvConfig.robot_obs), every number about 1 in size."""
        L, n, base = self.L, self.n, self.model
        q, dofs = L.actuator_qpos_adr, L.actuator_dof_adr
        ms = self.models
        col = lambda f: np.array([f(m) for m in ms], dtype=np.float64).reshape(n, -1)
        ref = lambda x: x / np.median(x)
        fl = mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        return np.concatenate([
            (self.lag[:, None] + self.lag_part[:, None] / self.cfg.n_substeps) / 2.0, self.imu_off / 0.05, (self.dead == 1) & ~self.guesses[:, None], (self.dead == 2) & ~self.guesses[:, None],
            self.late[:, None], *([self.guesses[:, None], (self.guesses * self.sooner)[:, None]] if self.cfg.touch_guess else []),
            col(lambda m: m.qpos0[q] - base.qpos0[q]) / 0.03,
            5.0 * (ref(col(lambda m: m.actuator_gainprm[:, 0])) - 1.0), 5.0 * (ref(col(lambda m: m.actuator_forcerange[:, 1])) - 1.0),
            ref(col(lambda m: m.dof_frictionloss[dofs].mean())), col(lambda m: m.geom_friction[fl, 0]), col(lambda m: m.opt.gravity[:2]),
            5.0 * (ref(col(lambda m: m.body_mass.sum())) - 1.0),
        ], axis=1)

    def guess_touch(self, target, q, angle, speed, gyro, acc) -> np.ndarray:
        """Log odds (n, 2) that each foot carries something, as the robot's own program works it out (the contact estimator ``features`` and
        ``FromLoad``): the share of full voltage each servo applies, angles, speeds, how far it is from where it was told to be, gyro, accelerometer."""
        z = touch_net()
        load = np.clip(z["gain"] * (target - q), -1.0, 1.0)
        legs, turn, way = (np.r_[0:5], np.r_[9:14]), np.array([-1.0, -1.0, -1.0, 1.0, 1.0]), np.array([1.0, -1.0, 1.0])
        out = []
        for k in (0, 1):
            x = []
            for j in (k, 1 - k):
                s, f = legs[j], turn if j else np.ones(5)
                x += [load[:, s] * f * 5.0, angle[:, s] * f, speed[:, s] * f * 0.1, (target[:, s] - angle[:, s]) * f * 5.0]
            x = np.concatenate([*x, gyro * (-way if k else 1.0) * 0.3, acc * (way if k else 1.0) * 0.1], axis=1)
            out.append((np.tanh((x - z["mean"]) / z["std"] @ z["w0"] + z["b0"]) @ z["w1"] + z["b1"])[:, 0])
        return np.stack(out, axis=1)

    def push_table(self) -> dict:
        """For a push that meets the robot somewhere (EnvConfig.push_head and so on): the 6 x 6 matrix that turns an impulse and its moment
        about the trunk's origin into the change of the trunk's speed and turning, in the trunk's frame, with the joints held (200:1 gears);
        the robot's middle, its head and its mass. Of the mean robot standing at home."""
        if self._push_table is None:
            d, few = mujoco.MjData(self.model), self.models[: min(self.n, 64)]
            A, com, head, kg = [], [], [], []
            for m in few:
                mujoco.mj_resetData(m, d)
                d.qpos[:] = self.L.home_qpos
                d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                mujoco.mj_forward(m, d)
                M_ = np.zeros((m.nv, m.nv))
                mujoco.mj_fullM(m, M_, d.qM)
                A.append(np.linalg.inv(M_[:6, :6]))
                com.append(d.subtree_com[1] - d.qpos[:3]); head.append(d.body("head_assembly").xipos - d.qpos[:3]); kg.append(float(M_[0, 0]))
            self._push_table = dict(turn=np.mean(A, axis=0), com=np.mean(com, axis=0), head=np.mean(head, axis=0), mass=float(np.mean(kg)))
        return self._push_table

    def _pushed_somewhere(self, now: np.ndarray, way: np.ndarray, magnitude: np.ndarray) -> None:
        """Pushes that meet the head, or the trunk off its middle, or last (``now``: which robots a push begins on; ``way``: unit vectors)."""
        c, n, rng, tab = self.cfg, self.n, self._brng, self.push_table()
        if now.any():
            u = rng.random((n, 4))
            hard = self.calm == 0
            at_head, lasts = (u[:, 0] < c.push_head) & hard, (u[:, 1] < c.push_lean) & hard
            steps = np.where(lasts, np.floor(25 + 75 * u[:, 2]), 1.0)
            newton = (c.lean_force[0] + (c.lean_force[1] - c.lean_force[0]) * u[:, 3]) * np.where(at_head, 1.0, 2.0)
            size = np.where(lasts, newton * c.ctrl_dt, magnitude * tab["mass"] * np.where(at_head, c.push_head_scale, 1.0))
            where = np.where(at_head[:, None], tab["head"] + 0.03 * rng.uniform(-1, 1, (n, 3)), tab["com"] + (c.push_side * hard)[:, None] * rng.uniform(-1, 1, (n, 3)))
            new = np.concatenate([steps[:, None], way * size[:, None], np.zeros((n, 1)), where], axis=1)
            self.lean = np.where(now[:, None], new, self.lean)
        on = self.lean[:, 0] > 0
        if on.any():
            w, x, y, z = self.qpos[:, 3:7].T
            R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                          2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(n, 3, 3)
            P = np.einsum("nji,nj->ni", R, self.lean[:, 1:4])
            dv = np.concatenate([P, np.cross(self.lean[:, 4:7], P)], axis=1) @ tab["turn"].T
            self.qvel[:, 0:3] += on[:, None] * np.einsum("nij,nj->ni", R, dv[:, :3])
            self.qvel[:, 3:6] += on[:, None] * dv[:, 3:]
            self.lean[:, 0] -= on

    def close(self) -> None:
        self._pool.close()

    # ------------------------------------------------------------------ sim

    def _extract(self, qpos: np.ndarray, qvel: np.ndarray, sens: np.ndarray) -> SimOut:
        s = self.L.sensor_slices
        # How far each sole is from level (0: flat; 1: on its toe or heel), for the clearance reward. The feet's
        # "upvector" sensors are framexaxis: the foot site's x axis, which points forward along the sole, so its
        # height is the sine of the sole's pitch. (This took it for an up axis and used sqrt(1 - z^2): 1 for a
        # level sole. The lowest point of the sole then came out 50 mm under the foot whatever its pitch, and
        # the clearance reward paid nothing until a foot was 50 mm up, which a walking duck's never is.)
        fwd = np.stack([sens[:, s["left_foot_upvector"]][:, 2], sens[:, s["right_foot_upvector"]][:, 2]], axis=1)
        self._feet_tilt = np.abs(fwd)
        return SimOut(
            qpos=qpos,
            qvel=qvel,
            gyro=sens[:, s["gyro"]],
            accelerometer=sens[:, s["accelerometer"]],
            local_linvel=sens[:, s["local_linvel"]],
            upvector=sens[:, s["upvector"]],
            global_angvel=sens[:, s["global_angvel"]],
            gravity=quat_to_gravity(sens[:, s["orientation"]]),
            quat=sens[:, s["orientation"]],
            feet_z=np.stack([sens[:, s["left_foot_pos"]][:, 2], sens[:, s["right_foot_pos"]][:, 2]], axis=1),
            feet_vel=np.concatenate([sens[:, s["left_foot_global_linvel"]], sens[:, s["right_foot_global_linvel"]]], axis=1),
            actuator_force=sens[:, self.L.frc_slice],
            contact=sens[:, self.L.contact_adr] > 0,
        )

    def _physics(self, ctrl: np.ndarray) -> SimOut:
        aims = None
        if self.cfg.servo_ramp or self.lag_part.any():
            aim, far, aims = self.aim, (self.cfg.servo_ramp or 1e9) * self.cfg.sim_dt, []
            for i in range(self.cfg.n_substeps):
                aim = aim + np.clip(np.where((i >= self.lag_part)[:, None], ctrl, self.order) - aim, -far, far)
                aims.append(aim)
            self.aim, self.order = aim, np.array(ctrl, dtype=np.float64)
        if self.engine is not None:
            eng = self.engine
            eng.qpos[:], eng.qvel[:], eng.warm[:] = self.qpos, self.qvel, self.warmstart
            for c in aims or [ctrl]:
                eng.ctrl[:] = c
                eng.step()
            # float32 from the GPU; the kernel leaves the last substep's
            # acceleration in the warm-start buffer
            self.qpos = eng.qpos.astype(np.float64)
            self.qvel = eng.qvel.astype(np.float64)
            self.warmstart = eng.warm.astype(np.float64)
            return self._extract(self.qpos, self.qvel, eng.sensordata.astype(np.float64))
        L = self.L
        st = self._state_in
        st[:, 0] = 0.0
        st[:, 1 : 1 + L.nq] = self.qpos
        st[:, 1 + L.nq :] = self.qvel
        self._ctrl_in[:] = ctrl[:, None, :] if aims is None else np.stack(aims, axis=1)
        self._pool.rollout(
            self.models,
            self._datas,
            st,
            self._ctrl_in,
            nstep=self.cfg.n_substeps,
            initial_warmstart=self.warmstart,
            skip_checks=True,  # buffers are preallocated to the exact shapes; the checks cost ~7 ms per call
            state=self._state_out,
            sensordata=self._sens_out,
        )
        last = self._state_out[:, -1]
        self.qpos = last[:, 1 : 1 + L.nq].copy()
        self.qvel = last[:, 1 + L.nq :].copy()
        # With the Euler integrator and eulerdamp disabled (upstream's
        # settings) qvel advances by exactly dt * qacc, so the last substep's
        # acceleration is recoverable and serves as the next solver warmstart.
        prev_qvel = self._state_out[:, -2, 1 + L.nq :] if self.cfg.n_substeps > 1 else st[:, 1 + L.nq :]
        self.warmstart = np.ascontiguousarray((self.qvel - prev_qvel) / self.cfg.sim_dt)
        return self._extract(self.qpos, self.qvel, self._sens_out[:, -1])

    # ---------------------------------------------------------------- reset

    def sample_command(self, n: int) -> np.ndarray:
        c, rng = self.cfg, self.rng
        f = c.head_range_factor
        cmd = np.stack(
            [
                rng.uniform(*c.lin_vel_x, n),
                rng.uniform(*c.lin_vel_y, n),
                rng.uniform(*c.ang_vel_yaw, n),
                rng.uniform(c.neck_pitch_range[0] * f, c.neck_pitch_range[1] * f, n),
                rng.uniform(c.head_pitch_range[0] * f, c.head_pitch_range[1] * f, n),
                rng.uniform(c.head_yaw_range[0] * f, c.head_yaw_range[1] * f, n),
                rng.uniform(c.head_roll_range[0] * f, c.head_roll_range[1] * f, n),
            ],
            axis=1,
        )
        if c.head_clearance:
            from .clearance import clamp_head

            cmd[:, 3:7] = clamp_head(cmd[:, 3:7])
        if c.cmd_first:
            u, v, r = rng.random(n), rng.random(n), rng.random(n)
            ahead, w = u < 0.7, cmd[:, 2] / c.ang_vel_yaw[1]
            cmd[:, 0] = np.where(ahead, np.where(v < 1 / 3, 0.04 + 0.11 * r, 0.15 + (c.lin_vel_x[1] - 0.15) * np.sqrt(r)), 0.0)
            cmd[:, 1], cmd[:, 2] = 0.0, np.where(ahead, w * np.abs(w), np.where(v < 0.7, 0.2 + 1.2 * r, -0.2 - 0.35 * r))
        elif c.cmd_second:
            u, v = rng.random(n), rng.random(n)
            back, aside, both = u < 0.3, (u >= 0.3) & (u < 0.6), (u >= 0.6) & (u < 0.8)
            sign = lambda x: np.where(x < 0, -1.0, 1.0)
            y, w = cmd[:, 1] / c.lin_vel_y[1], cmd[:, 2] / c.ang_vel_yaw[1]
            side, spin = sign(y) * (0.04 + (c.lin_vel_y[1] - 0.04) * np.abs(y)), sign(w) * (1.0 + (c.ang_vel_yaw[1] - 1.0) * np.abs(w))
            cmd[:, 0] = np.where(back, c.lin_vel_x[0] + (-0.04 - c.lin_vel_x[0]) * v, np.where(both, -0.05 + 0.25 * v, 0.0))
            cmd[:, 1] = np.where(aside | both, side, 0.0)
            cmd[:, 2] = np.where(both, 0.4 * cmd[:, 2], np.where(back | aside, 0.0, spin))
        elif c.cmd_mix:  # 40%: ahead, steering a little; 20%: turning on the spot, gently more often than fast; 10%: back; the rest any mixture
            u = rng.random(n)
            e = (0.30, 0.50, 0.60) if c.cmd_hard else (0.4, 0.6, 0.7)
            ahead, spot, odd = u < e[0], (u >= e[0]) & (u < e[1]), (u >= e[1]) & (u < e[2])
            cmd[ahead, 0] = rng.uniform(0.04, c.lin_vel_x[1], int(ahead.sum()))
            cmd[ahead, 1] = 0.0
            cmd[ahead, 2] *= 0.4
            cmd[spot, :2] = 0.0
            turn = cmd[spot, 2] / c.ang_vel_yaw[1]  # -1 to 1
            cmd[spot, 2] = np.sign(turn) * (0.2 + (c.ang_vel_yaw[1] - 0.2) * (np.abs(turn) if c.cmd_hard else np.square(turn)))
            cmd[odd, 0] = rng.uniform(c.lin_vel_x[0], -0.04, int(odd.sum()))
            cmd[odd, 2] = 0.0
            if c.cmd_hard:
                aside = (u >= 0.60) & (u < 0.72)
                way = cmd[aside, 1] / c.lin_vel_y[1]
                cmd[aside, 0], cmd[aside, 2] = 0.0, 0.0
                cmd[aside, 1] = np.sign(way) * (0.04 + (c.lin_vel_y[1] - 0.04) * np.abs(way))
        if c.stand_prob >= 0:
            cmd[rng.random(n) < c.stand_prob, :3] = 0.0  # stand still; the head keeps its command
        else:
            cmd[rng.random(n) < 0.1] = 0.0  # 10% chance of an all-zero command
        return cmd

    def _push_soon(self, mask: np.ndarray) -> None:
        self.push_step[mask] = self.push_interval_steps[mask] - 3 - self.rng.integers(0, 22, int(mask.sum()))

    def _tall_by(self) -> float:
        """How much higher the trunk is over level soles in the tall stance than in the walking crouch, m."""
        m, d, z = self.model, self._datas[0], []
        for pose in (self.default_actuator, self._stand_pose):
            mujoco.mj_resetData(m, d)
            d.qpos[:] = self.L.home_qpos
            d.qpos[self.L.actuator_qpos_adr] = pose
            mujoco.mj_kinematics(m, d)
            z.append(0.5 * (d.site("left_foot").xpos[2] + d.site("right_foot").xpos[2]))
        return float(z[0] - z[1])

    def reset(self) -> dict[str, np.ndarray]:
        """Initial reset of every environment (upstream ``Joystick.reset``).

        The resulting state and observation are kept: as in upstream's
        auto-reset wrapper, an environment that finishes an episode goes back
        to its own first state and first observation.
        """
        c, L, n, rng = self.cfg, self.L, self.n, self.rng
        nu = L.nu
        qpos = np.tile(L.home_qpos, (n, 1))
        qvel = np.zeros((n, L.nv))
        qpos[:, 0:2] += rng.uniform(-0.05, 0.05, (n, 2))
        yaw = rng.uniform(-3.14, 3.14, n)
        home_quat = L.home_qpos[3:7]
        yaw_quat = np.stack([np.cos(yaw / 2), np.zeros(n), np.zeros(n), np.sin(yaw / 2)], axis=1)
        qpos[:, 3:7] = _quat_mul(np.tile(home_quat, (n, 1)), yaw_quat)
        qpos[:, L.actuator_qpos_adr] *= rng.uniform(0.5, 1.5, (n, nu))
        qvel[:, 0:6] = rng.uniform(-0.05, 0.05, (n, 6))
        if c.tall_start:
            tall = rng.random(n) < c.tall_start
            legs = np.r_[0:5, 9:14]
            qpos[np.ix_(tall, L.actuator_qpos_adr[legs])] = self._stand_pose[legs] * rng.uniform(0.9, 1.1, (int(tall.sum()), 10))
            qpos[tall, 2] += self._tall_by()
        ctrl = qpos[:, L.actuator_qpos_adr].copy()

        sens = np.zeros((n, self.model.nsensordata))
        warm = np.zeros((n, L.nv))
        d = self._datas[0]
        for i in range(n):
            m = self.models[i]
            mujoco.mj_resetData(m, d)
            d.qpos[:] = qpos[i]
            d.qvel[:] = qvel[i]
            d.ctrl[:] = ctrl[i]
            mujoco.mj_forward(m, d)
            sens[i] = d.sensordata
            warm[i] = d.qacc
        self.qpos, self.qvel, self.warmstart = qpos, qvel, warm

        self.command = self.sample_command(n)
        push_interval = rng.uniform(*c.push_interval_range, n)
        self.push_interval_steps = np.round(push_interval / c.ctrl_dt).astype(np.int64)
        self.calm = np.zeros(n, dtype=np.int64)  # 1: pushed as in the trial, 2: not at all
        if any(c.push_calm):
            u = self._brng.random((n, 2))
            self.calm = np.where(u[:, 0] < c.push_calm[0], 2, np.where(u[:, 0] < sum(c.push_calm), 1, 0))
            trial = np.round((15.0 + 10.0 * u[:, 1]) / c.ctrl_dt).astype(np.int64)
            self.push_interval_steps = np.where(self.calm == 2, 10**8, np.where(self.calm == 1, trial, self.push_interval_steps))
        self.cmd_step = np.zeros(n, dtype=np.int64)
        if c.random_phase:  # and their commands do not all change on the same step
            self.cmd_step = rng.integers(0, max(c.command_resample_steps, 1), n)
        self.last_act = np.zeros((n, nu))
        self.last_last_act = np.zeros((n, nu))
        self.last_last_last_act = np.zeros((n, nu))
        self.motor_targets = ctrl.copy() if c.tall_start else np.tile(self.default_actuator, (n, 1))
        self.aim, self.order = self.motor_targets.copy(), self.motor_targets.copy()  # where each servo aims at this moment, and what it was last told (servo_ramp, lag_ms)
        self.feet_air_time = np.zeros((n, 2))
        self.last_contact = np.zeros((n, 2), dtype=bool)
        self.swing_peak = np.zeros((n, 2))
        self.push = np.zeros((n, 2))
        self.push_step = np.zeros(n, dtype=np.int64)
        if c.tall_start and c.tall_shove:
            self._begins_tall = tall
            self._push_soon(tall & (self.calm == 0))
        self.action_history = np.zeros((n, max(c.action_max_delay, 1), nu))
        self.imitation_i = rng.integers(0, self.prm.nb_steps_in_period, n) if c.random_phase and self.prm is not None else np.zeros(n, dtype=np.int64)
        self.first_phase = self.imitation_i.copy()
        self.lag = rng.integers(c.action_min_delay, max(c.action_max_delay, c.action_min_delay + 1), n) if c.steady_lag else np.zeros(n, dtype=np.int64)
        self.lag_part = np.zeros(n, dtype=np.int64)  # physics steps of a control step in which the servo still has its last order
        if c.steady_lag and c.lag_ms:
            share, lo, hi = np.array(c.lag_ms, dtype=np.float64).T
            k = self._brng.choice(len(share), n, p=share / share.sum())
            sub = np.round(self._brng.uniform(lo[k], hi[k]) / (1000.0 * c.sim_dt)).astype(np.int64)
            self.lag, self.lag_part = np.minimum(sub // c.n_substeps, max(c.action_max_delay, 1) - 1), sub % c.n_substeps
        if c.steady_lag and c.lag_share:
            self.lag = self._brng.choice(len(c.lag_share), n, p=np.array(c.lag_share) / sum(c.lag_share))
        self.imitation_phase = np.zeros((n, 2))
        self.current_reference_motion = self._reference_motion()
        self.ep_steps = np.zeros(n, dtype=np.int64)
        self.prev_done = np.zeros(n, dtype=bool)

        self.balance = np.tile([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (n, 1))
        self._card = self.robot_card() if c.robot_obs else None
        self.lean[:] = 0.0
        self.seen[:] = False
        self.read_last[:] = np.nan
        self.imu_last[:] = np.nan
        self.memory[:] = np.nan  # (nothing yet: filled with the first observation)
        sim = self._extract(qpos, qvel, sens)
        obs = self._get_obs(sim, sim.contact)
        self.first_memory, self.first_imu, self.first_seen = self.memory.copy(), self.imu_last.copy(), self.seen.copy()
        self.first_read = self.read_last.copy()
        self.first_balance = self.balance.copy()
        self.first_qpos, self.first_qvel, self.first_warmstart = qpos.copy(), qvel.copy(), warm.copy()
        self.first_obs = {k: v.copy() for k, v in obs.items()}
        self.obs_size = {k: v.shape[1] for k, v in obs.items()}
        if self.start_lift:
            self.qpos[:, 2] += self.start_lift
            self.first_qpos[:, 2] += self.start_lift
        return obs

    def _reference_motion(self) -> np.ndarray:
        if self.prm is None:
            return np.zeros((self.n, 0))
        cmd = self.command
        return self.prm.get(cmd[:, 0], cmd[:, 1], cmd[:, 2], self.imitation_i)

    # ----------------------------------------------------------------- step

    def step(self, action: np.ndarray):
        """One control step for every environment.

        Returns ``(obs, reward, done, truncation, metrics)``. ``obs`` is
        already the reset observation for environments that just finished.
        """
        c = self.cfg
        action = np.asarray(action, dtype=np.float64)

        # brax AutoResetWrapper: clear the step count of episodes that ended.
        self.ep_steps[self.prev_done] = 0

        motor_targets = self._pre_physics(action)
        sim = self._physics(motor_targets)
        obs, reward, done, metrics = self._post_physics(action, motor_targets, sim)

        # brax EpisodeWrapper
        self.ep_steps += 1
        timeout = self.ep_steps >= c.episode_length
        truncation = timeout & ~done
        done = done | timeout

        # mujoco_playground BraxAutoResetWrapper: back to the first state and
        # first observation; the task's own bookkeeping carries on.
        if done.any():
            self.qpos[done] = self.first_qpos[done]
            self.qvel[done] = self.first_qvel[done]
            self.warmstart[done] = self.first_warmstart[done]
            for k in obs:
                obs[k][done] = self.first_obs[k][done]
            if c.random_phase:  # back to the point of the stride its first observation shows
                self.imitation_i[done] = self.first_phase[done]
            self.vel_mean[done] = 0.0
            self.balance[done] = self.first_balance[done]
            if c.tall_start and c.tall_shove:
                self._push_soon(done & self._begins_tall & (self.calm == 0))
            self.feet_vz[done] = 0.0
            self.read_last[done] = self.first_read[done]
            self.lean[done], self.imu_last[done], self.seen[done], self.memory[done] = 0.0, self.first_imu[done], self.first_seen[done], self.first_memory[done]
            if c.clean_reset:
                self.clean_bookkeeping(done)
        self.prev_done = done
        return obs, reward, done, truncation, metrics

    def clean_bookkeeping(self, mask: np.ndarray) -> None:
        """Start the task's memory afresh for the masked environments: no previous actions, motors aimed at the
        default pose, no action delay queue, feet timers at zero."""
        self.last_act[mask] = 0.0
        self.last_last_act[mask] = 0.0
        self.last_last_last_act[mask] = 0.0
        self.order[mask] = self.aim[mask] = self.first_qpos[mask][:, self.L.actuator_qpos_adr] if self.cfg.tall_start and hasattr(self, "first_qpos") else self.default_actuator
        self.motor_targets[mask] = self.first_qpos[mask][:, self.L.actuator_qpos_adr] if self.cfg.tall_start and hasattr(self, "first_qpos") else self.default_actuator
        self.action_history[mask] = 0.0
        self.feet_air_time[mask] = 0.0
        self.last_contact[mask] = False
        self.swing_peak[mask] = 0.0
        self.balance[mask] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    def _pre_physics(self, action: np.ndarray) -> np.ndarray:
        c, n, rng = self.cfg, self.n, self.rng
        if self.prm is not None:
            nb = self.prm.nb_steps_in_period
            self.imitation_i = (self.imitation_i + 1) % nb
            ang = self.imitation_i / nb * 2 * np.pi
            self.imitation_phase = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        self.current_reference_motion = self._reference_motion()

        # action delay
        self.action_history[:, 1:] = self.action_history[:, :-1].copy()
        self.action_history[:, 0] = action
        if c.steady_lag:
            idx = self.lag
        elif c.action_max_delay > c.action_min_delay:
            idx = rng.integers(c.action_min_delay, c.action_max_delay, n)
        else:
            idx = np.full(n, c.action_min_delay)
        action_w_delay = self.action_history[self._arange, idx]

        # random pushes on the base's planar velocity
        theta = rng.uniform(0.0, 2 * np.pi, n)
        if c.push_straight > 0:
            w, x, y, z = self.qpos[:, 3:7].T
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            along = yaw + np.pi * (rng.random(n) < 0.5) + rng.uniform(-0.26, 0.26, n)
            theta = np.where(rng.random(n) < c.push_straight, along, theta)
        magnitude = rng.uniform(*c.push_magnitude_range, n)
        if any(c.push_calm):
            lo, hi = c.push_magnitude_range
            magnitude = np.where(self.calm == 1, 0.3 + 0.3 * (magnitude - lo) / max(hi - lo, 1e-9), magnitude)
        push = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        push *= (np.mod(self.push_step + 1, self.push_interval_steps) == 0)[:, None]
        push *= float(c.push_enable)
        if c.push_head or c.push_side or c.push_lean:
            self._pushed_somewhere(np.any(push != 0, axis=1), np.stack([np.cos(theta), np.sin(theta)], axis=1), magnitude)
        else:
            self.qvel[:, 0:2] += push * magnitude[:, None]
        self._pending_push = push

        motor_targets = self.default_actuator + action_w_delay * c.action_scale
        if c.roll_out > 0:
            r = np.radians(c.roll_out)
            motor_targets[:, 1], motor_targets[:, 10] = np.minimum(motor_targets[:, 1], r), np.maximum(motor_targets[:, 10], -r)
        if c.use_motor_speed_limits:
            lim = c.max_motor_velocity * c.ctrl_dt
            motor_targets = np.clip(motor_targets, self.motor_targets - lim, self.motor_targets + lim)
        if c.head_follows_command:
            h = HEAD_ACTUATORS
            lim = c.max_motor_velocity * c.ctrl_dt
            want = self.default_actuator[h] + self.command[:, 3:7]
            motor_targets[:, h] = np.clip(want, self.motor_targets[:, h] - lim, self.motor_targets[:, h] + lim)
        return motor_targets

    def _post_physics(self, action: np.ndarray, motor_targets: np.ndarray, sim: SimOut):
        c = self.cfg
        self.motor_targets = motor_targets
        contact = sim.contact
        self.feet_air_time += c.ctrl_dt
        self.swing_peak = np.maximum(self.swing_peak, sim.feet_z)

        obs = self._get_obs(sim, contact)
        done = (sim.upvector[:, 2] < 0.0) | np.isnan(sim.qpos).any(axis=1) | np.isnan(sim.qvel).any(axis=1)

        rewards = self._get_rewards(sim, action, contact) * self._scales  # (n, k)
        reward = np.clip((rewards.sum(axis=1) + self._home_rewards(sim, contact)) * c.ctrl_dt, c.reward_floor * c.ctrl_dt, 10000.0)

        self.push = self._pending_push
        self.cmd_step += 1
        self.push_step += 1
        self.last_last_last_act = self.last_last_act
        self.last_last_act = self.last_act
        self.last_act = action.copy()
        resample = self.cmd_step > c.command_resample_steps
        if resample.any():
            self.command[resample] = self.sample_command(int(resample.sum()))
        if c.head_resample_prob > 0:
            head = self.rng.random(self.n) < c.head_resample_prob
            if head.any():
                self.command[head, 3:7] = self.sample_command(int(head.sum()))[:, 3:7]
        self.cmd_step[done | resample] = 0
        self.feet_air_time *= ~contact
        self.last_contact = contact
        self.swing_peak *= ~contact

        metrics = {name: rewards[:, i] for i, name in enumerate(REWARD_NAMES)}
        return obs, reward, done, metrics

    def _sense_balance(self, sim: SimOut, gyro: np.ndarray, acc: np.ndarray, contact: np.ndarray) -> np.ndarray:
        """Which way is up and how fast the trunk is moving, in its own frame (n, 6), as the robot can work them out:

        up        the gyro turns it; the accelerometer pulls it back over ``balance_tau`` seconds, and is believed less the
                  further its length is from one g (a footfall is not gravity)
        velocity  a foot on the floor stands still, so the trunk moves the way that foot seems to move backwards: joint
                  angles, joint speeds and the gyro give that. Averaged over the feet that are down, smoothed; in the
                  air the last value is kept, fading
        """
        c = self.cfg
        up, v = self.balance[:, :3], self.balance[:, 3:]
        up = up + c.ctrl_dt * np.cross(up, gyro)
        g = np.linalg.norm(acc, axis=1, keepdims=True)
        trust = np.clip(1.0 - np.abs(g - 9.81) / 3.0, 0.0, 1.0)
        up = up + (c.ctrl_dt / c.balance_tau) * trust * (acc / np.maximum(g, 1e-3) - up)
        up = up / np.linalg.norm(up, axis=1, keepdims=True)
        noise = (2.0 * self.rng.random((self.n, 3)) - 1.0) * (c.noise_level * c.noise_odometry)
        w, q = sim.quat[:, :1], sim.quat[:, 1:4]
        down = contact.astype(np.float64)
        foot = (sim.feet_vel[:, 0:3] * down[:, :1] + sim.feet_vel[:, 3:6] * down[:, 1:]) / np.maximum(down.sum(axis=1, keepdims=True), 1.0)
        t = 2.0 * np.cross(q, foot)
        leg = sim.local_linvel - (foot - w * t + np.cross(q, t)) + noise
        v = np.where(down.sum(axis=1, keepdims=True) > 0, v + c.balance_gain * (leg - v), 0.98 * v)
        self.balance = np.concatenate([up, np.clip(v, -2.0, 2.0)], axis=1)
        return self.balance

    def _get_obs(self, sim: SimOut, contact: np.ndarray) -> dict[str, np.ndarray]:
        c, L, n, rng = self.cfg, self.L, self.n, self.rng
        nu = L.nu
        lvl = c.noise_level

        # one block of U(-1, 1) noise: gyro 3, accelerometer 3, joint angles nu, joint velocities nu
        noise = 2.0 * rng.random((n, 6 + 2 * nu), dtype=np.float32) - 1.0
        noisy_gyro = sim.gyro + noise[:, 0:3] * (lvl * c.noise_gyro)
        # (Upstream's "+1.3 on accelerometer x" line discards its result.)
        noisy_accelerometer = sim.accelerometer + noise[:, 3:6] * (lvl * c.noise_accelerometer)

        felt = raw = contact
        if c.imu_tilt:
            noisy_gyro, noisy_accelerometer = (np.einsum("nji,nj->ni", self.imu_turn, x) for x in (noisy_gyro, noisy_accelerometer))
        if c.imu_hold:
            bad = (self._brng.random(n) < c.imu_hold) & ~np.isnan(self.imu_last[:, 0])  # (the first sample of all is taken as it comes)
            noisy_gyro = np.where(bad[:, None], self.imu_last[:, :3], noisy_gyro)
            noisy_accelerometer = np.where(bad[:, None], self.imu_last[:, 3:], noisy_accelerometer)
        self.imu_last = np.concatenate([noisy_gyro, noisy_accelerometer], axis=1).astype(np.float64)
        if c.switch_late or c.switch_wrong or any(c.switch_dead) or c.touch_guess:
            felt = np.where(self.late[:, None], self.seen, contact)
            if c.touch_guess:
                q = sim.qpos[:, L.actuator_qpos_adr]
                odds = self.guess_touch(self.motor_targets, q, q + sim.qpos[:, self._backlash_adr] * self._has_backlash, sim.qvel[:, L.actuator_dof_adr], noisy_gyro, noisy_accelerometer)
                raw = np.where(self.guesses[:, None], odds + self.sooner[:, None] > 0, contact)
                felt = np.where(self.late[:, None], self.seen, raw)
            if c.switch_wrong:
                felt = felt ^ (self._brng.random((n, 2)) < c.switch_wrong)
            felt = np.where((self.dead == 1) & ~self.guesses[:, None], False, np.where((self.dead == 2) & ~self.guesses[:, None], True, felt))
        self.seen = np.array(raw, dtype=bool)
        joint_angles = sim.qpos[:, L.actuator_qpos_adr] + sim.qpos[:, self._backlash_adr] * self._has_backlash
        joint_vel = sim.qvel[:, L.actuator_dof_adr]
        read, speed = joint_angles, joint_vel
        if c.encoders:
            read = np.round((joint_angles - joint_vel * (0.001 * lvl * self._brng.random((n, nu)))) / ENCODER) * ENCODER
            speed = np.where(np.isnan(self.read_last), 0.0, read - self.read_last) / c.ctrl_dt
            self.read_last = read.copy()
        noisy_joint_angles = read + noise[:, 6 : 6 + nu] * (lvl * self._joint_noise)
        noisy_joint_vel = speed + noise[:, 6 + nu :] * (lvl * c.noise_joint_vel)

        state_parts = [
            noisy_gyro,  # 3
            noisy_accelerometer,  # 3
            self.command,  # 7
            noisy_joint_angles - self.default_actuator,  # 14
            noisy_joint_vel * c.dof_vel_scale,  # 14
            self.last_act,  # 14
            self.last_last_act,  # 14
            self.last_last_last_act,  # 14
            self.motor_targets,  # 14
            felt,  # 2
            self.imitation_phase * (np.linalg.norm(self.command[:, :3], axis=1, keepdims=True) > 0.01) if c.still_beat else self.imitation_phase,  # 2
        ]
        if c.balance_obs:
            state_parts.append(self._sense_balance(sim, noisy_gyro, noisy_accelerometer, felt))  # 6
        if c.past:
            now = np.concatenate(state_parts, axis=1)[:, PAST_COLS]
            fresh = np.isnan(self.memory[:, 0, 0])
            if fresh.any():
                self.memory[fresh] = now[fresh][:, None, :]
            state_parts.append(self.memory.reshape(n, -1).copy())  # newest first
            self.memory = np.concatenate([now[:, None, :], self.memory[:, :-1]], axis=1)
        priv_parts = [
            *([self._card] if c.robot_obs else []),
            sim.gyro,
            sim.accelerometer,
            sim.gravity,
            sim.local_linvel,
            sim.global_angvel,
            joint_angles - self.default_actuator,
            joint_vel,
            sim.qpos[:, 2:3],  # root height
            sim.actuator_force,
            contact,
            sim.feet_vel,
            self.feet_air_time,
            self.current_reference_motion,
            self.imitation_i[:, None],
            self.imitation_phase,
        ]
        if c.servo_obs:  # winding temperatures and supply voltage: filled in by the GPU task (duck/task.h)
            priv_parts.append(np.zeros((n, nu + 1)))
        ns = sum(x.shape[1] for x in state_parts) + (self._card.shape[1] if c.tell_robot else 0)  # (the robot's card comes first of what only the critic sees)
        privileged = np.empty((n, sum(x.shape[1] for x in state_parts + priv_parts)), dtype=np.float32)
        o = 0
        for x in state_parts + priv_parts:
            privileged[:, o : o + x.shape[1]] = x
            o += x.shape[1]
        return {"state": privileged[:, :ns].copy(), "privileged_state": privileged}

    def _home_rewards(self, sim: SimOut, contact: np.ndarray) -> np.ndarray:
        """Terms that upstream's task does not have (each off unless its scale is set):

        (The GPU task logic has them too, duck/task.h; with the servo model in the step its heat term reads the
        windings' temperatures instead.)

        clearance   while the reference gait has a foot in the air, how much of ``clearance_target`` the lowest point
                    of its sole is above where it stands (0 to 1 per foot). Without it the policy shuffles: the imitation reward alone does
                    not buy lift on a flat floor.
        heat        the hottest leg servo's heating against what it can lose: a running mean (``heat_tau`` seconds) of
                    winding torque squared per joint, over ``heat_sustainable`` squared. This is the reward Unitree's
                    quadrupeds and Disney's Olaf were given to stop overheating; it needs no temperature input.
        """
        c, L = self.cfg, self.L
        out = np.zeros(self.n)
        self.last_home = {"clearance": out, "heat": out}  # each term's share of the reward at this step
        vz = sim.feet_vel[:, [2, 5]]
        if c.scale_impact:
            land = contact & ~self.last_contact
            self.last_home["impact"] = c.scale_impact * np.sum(land * np.minimum(np.square(np.minimum(self.feet_vz, 0.0)), 0.5), axis=1)
            out = out + self.last_home["impact"]
        self.feet_vz = vz.copy()
        if c.scale_shake:
            self.last_home["shake"] = c.scale_shake * np.minimum(np.sum(np.square(sim.gyro[:, :2]), axis=1), 10.0)
            out = out + self.last_home["shake"]
        if c.scale_slip:
            v2 = np.stack([np.sum(np.square(sim.feet_vel[:, 0:2]), axis=1), np.sum(np.square(sim.feet_vel[:, 3:5]), axis=1)], axis=1)
            self.last_home["slip"] = c.scale_slip * np.sum(contact * np.minimum(v2, 1.0), axis=1)
            out = out + self.last_home["slip"]
        if c.scale_power:
            wind = sim.actuator_force - self._damping * sim.qvel[:, L.actuator_dof_adr]
            still = np.linalg.norm(self.command[:, :3], axis=1) < 0.01
            self.last_home["power"] = c.scale_power * np.where(still, c.power_standing, 1.0) * np.sum(np.square(wind[:, np.r_[0:5, 9:14]]), axis=1)
            out = out + self.last_home["power"]
        if c.scale_answer:
            cmd, v = self.command, self.vel_mean
            ask, turn = np.sum(np.square(cmd[:, :2]), axis=1), np.square(cmd[:, 2])
            walk = np.where(ask > 1e-4, np.clip(np.sum(v[:, :2] * cmd[:, :2], axis=1) / np.maximum(ask, 1e-4), -1.0, 1.0), 1.0)
            spin = np.where(turn > 2.5e-3, np.clip(v[:, 2] * cmd[:, 2] / np.maximum(turn, 2.5e-3), -1.0, 1.0), 1.0)
            if c.answer_asked:
                walk = np.where(ask > 1e-4, np.maximum(1.0 - np.linalg.norm(v[:, :2] - cmd[:, :2], axis=1) / np.sqrt(np.maximum(ask, 1e-4)), -1.0), 1.0)
                spin = np.where(turn > 2.5e-3, np.maximum(1.0 - np.abs(v[:, 2] - cmd[:, 2]) / np.sqrt(np.maximum(turn, 2.5e-3)), -1.0), 1.0)
                a, b = ask > 1e-4, turn > 2.5e-3
                share = np.where(a | b, (walk * a + spin * b) / np.maximum(a.astype(int) + b, 1), 1.0)
            else:
                share = 0.5 * (walk + spin)
            self.last_home["answer"] = c.scale_answer * share
            out = out + self.last_home["answer"]
        if c.scale_jerk:
            self.last_home["jerk"] = c.scale_jerk * np.sum(np.square(self._action_now - 2.0 * self.last_act + self.last_last_act), axis=1)
            out = out + self.last_home["jerk"]
        if c.scale_clearance:
            if self._foot_z0 is None:
                self._foot_z0 = float(np.median(sim.feet_z[contact])) if contact.any() else float(np.median(sim.feet_z))
            cmd_on = np.linalg.norm(self.command[:, :3], axis=1) > 0.01
            swing = self.current_reference_motion[:, 32:34] < 0.5
            # the lowest point of the sole, not its middle: a foot carried toe-down drags its toe however high the
            # ankle goes (the first run with this reward on the ankle lifted it 27 mm with the toe at 8)
            low = sim.feet_z - self._foot_z0 - SOLE_HALF_LENGTH * self._feet_tilt
            lift = np.clip(low / c.clearance_target, 0.0, 1.0)
            self.last_home["clearance"] = c.scale_clearance * np.sum(lift * swing, axis=1) * cmd_on
            out = out + self.last_home["clearance"]
        if c.scale_heat:
            winding = sim.actuator_force - self._damping * sim.qvel[:, L.actuator_dof_adr]  # what the motor itself makes
            self.heat += (c.ctrl_dt / c.heat_tau) * (np.square(winding) - self.heat)
            legs = np.r_[0:5, 9:14]
            self.last_home["heat"] = c.scale_heat * self.heat[:, legs].max(axis=1) / c.heat_sustainable**2
            out = out + self.last_home["heat"]
        return out

    @staticmethod
    def _own_frame(sim: SimOut) -> np.ndarray:
        """The trunk's speed (n, 6) with the room's x and y turned into ahead and left."""
        w, x, y, z = sim.qpos[:, 3:7].T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        v, (c, s) = sim.qvel[:, 0:6].copy(), (np.cos(yaw), np.sin(yaw))
        v[:, 0], v[:, 1] = c * sim.qvel[:, 0] + s * sim.qvel[:, 1], c * sim.qvel[:, 1] - s * sim.qvel[:, 0]
        return v

    def _get_rewards(self, sim: SimOut, action: np.ndarray, contact: np.ndarray) -> np.ndarray:
        """Unscaled reward terms, (n, len(REWARD_NAMES))."""
        c, L = self.cfg, self.L
        cmd = self.command
        sigma = c.tracking_sigma
        joints_qpos = sim.qpos[:, L.actuator_qpos_adr]
        joints_qvel = sim.qvel[:, L.actuator_dof_adr]

        # tracking_lin_vel (y has a 0.1 m/s dead band)
        err_x = np.square(cmd[:, 0] - sim.local_linvel[:, 0])
        err_y = np.clip(np.abs(sim.local_linvel[:, 1] - cmd[:, 1]) - 0.1, 0.0, None)
        tracking_lin_vel = np.exp(-(err_x + np.square(err_y)) / sigma)
        tracking_ang_vel = np.exp(-np.square(cmd[:, 2] - sim.gyro[:, 2]) / sigma)
        if c.track_filter > 0:
            now = np.concatenate([sim.local_linvel[:, :2], sim.gyro[:, 2:3]], axis=1)
            self.vel_mean += (c.ctrl_dt / c.track_filter) * (now - self.vel_mean)
            e = np.square(cmd[:, :3] - self.vel_mean)
            e_lin, e_yaw = e[:, 0] + e[:, 1], e[:, 2]
            tracking_lin_vel = 0.5 * np.exp(-e_lin / c.track_sigma[0]) + 0.5 * np.exp(-e_lin / c.track_sigma[1])
            tracking_ang_vel = 0.5 * np.exp(-e_yaw / c.track_sigma_yaw[0]) + 0.5 * np.exp(-e_yaw / c.track_sigma_yaw[1])
        self._action_now = action
        torques = np.sum(np.square(sim.actuator_force), axis=1)
        action_rate = np.sum(np.square(action - self.last_act), axis=1)
        alive = np.ones(self.n)
        if c.use_imitation_reward:
            imitation = _reward_imitation(
                self._own_frame(sim) if c.imitate_own_frame else sim.qvel[:, 0:6], joints_qpos, joints_qvel, contact, self.current_reference_motion, cmd
            )
        else:
            imitation = np.zeros(self.n)
        cmd_norm = np.linalg.norm(cmd[:, :3], axis=1)
        stand_still = (
            np.sum(np.abs(joints_qpos - self._stand_pose)[:, self._still], axis=1) + np.sum(np.abs(joints_qvel)[:, self._still], axis=1)
        ) * (cmd_norm < 0.01)

        zero = np.zeros(self.n)  # the servo terms exist in the GPU task logic only
        return np.nan_to_num(
            np.stack([tracking_lin_vel, tracking_ang_vel, torques, action_rate, alive, imitation, stand_still, zero, zero], axis=1)
        )


def _quat_mul(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            u[:, 0] * v[:, 0] - u[:, 1] * v[:, 1] - u[:, 2] * v[:, 2] - u[:, 3] * v[:, 3],
            u[:, 0] * v[:, 1] + u[:, 1] * v[:, 0] + u[:, 2] * v[:, 3] - u[:, 3] * v[:, 2],
            u[:, 0] * v[:, 2] - u[:, 1] * v[:, 3] + u[:, 2] * v[:, 0] + u[:, 3] * v[:, 1],
            u[:, 0] * v[:, 3] + u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1] + u[:, 3] * v[:, 0],
        ],
        axis=1,
    )


def _reward_imitation(base_qvel, joints_qpos, joints_qvel, contacts, ref, cmd) -> np.ndarray:
    """Upstream ``custom_rewards.reward_imitation`` (the BDX-paper reward).

    Reference frame layout: joint positions 0:16, joint velocities 16:32, foot
    contacts 32:34, base linear velocity 34:37, base angular velocity 37:40.
    The reference has 16 joints (it includes two antennas); the head, neck and
    antennas are dropped on both sides, leaving the ten leg joints.
    """
    cmd_norm = np.linalg.norm(cmd[:, :3], axis=1)
    ref_lin_vel = ref[:, 34:37]
    ref_ang_vel = ref[:, 37:40]
    ref_joint_pos = np.concatenate([ref[:, 0:5], ref[:, 11:16]], axis=1)
    ref_joint_vel = np.concatenate([ref[:, 16:21], ref[:, 27:32]], axis=1)
    ref_contacts = ref[:, 32:34] > 0.5
    joint_pos = np.concatenate([joints_qpos[:, :5], joints_qpos[:, 9:]], axis=1)
    joint_vel = np.concatenate([joints_qvel[:, :5], joints_qvel[:, 9:]], axis=1)
    lin_vel = base_qvel[:, 0:3]
    ang_vel = base_qvel[:, 3:6]

    lin_vel_xy = np.exp(-8.0 * np.sum(np.square(lin_vel[:, :2] - ref_lin_vel[:, :2]), axis=1))
    lin_vel_z = np.exp(-8.0 * np.square(lin_vel[:, 2] - ref_lin_vel[:, 2]))
    ang_vel_xy = np.exp(-2.0 * np.sum(np.square(ang_vel[:, :2] - ref_ang_vel[:, :2]), axis=1)) * 0.5
    ang_vel_z = np.exp(-2.0 * np.square(ang_vel[:, 2] - ref_ang_vel[:, 2])) * 0.5
    joint_pos_rew = -np.sum(np.square(joint_pos - ref_joint_pos), axis=1) * 15.0
    joint_vel_rew = -np.sum(np.square(joint_vel - ref_joint_vel), axis=1) * 1.0e-3
    contact_rew = np.sum(contacts == ref_contacts, axis=1) * 1.0

    reward = lin_vel_xy + lin_vel_z + ang_vel_xy + ang_vel_z + joint_pos_rew + joint_vel_rew + contact_rew
    return np.nan_to_num(reward * (cmd_norm > 0.01))


def companion_config(**overrides) -> EnvConfig:
    """Training conditions for a companion robot: the head is aimed directly by its command and moves
    often (a new head pose about once a second), walk commands change every 3 s, and a quarter of them
    are "stand still". Train it from a policy that already walks (``--init-from``): from scratch it
    settles for shuffling on the spot, which the tracking reward does not punish enough."""
    base = dict(head_follows_command=True, head_resample_prob=0.02, command_resample_steps=150, stand_prob=0.25)
    base.update(overrides)
    return EnvConfig(**base)
