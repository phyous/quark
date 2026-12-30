"""The duck environment with the task logic on the GPU as well as the physics.

``DuckEnv`` (env.py) runs the physics on the GPU and everything else in
numpy. ``GpuDuckEnv`` runs a whole control step in one Metal dispatch:
duck/task.h (action delay, pushes, observation noise, rewards, termination,
command resampling, episode limit, auto-reset) wrapped around the metal_mjx
physics core. The CPU only hands over actions and reads back observations.

The first reset (random initial states, first observations) still comes from
``DuckEnv.reset``; random numbers during stepping come from a per-environment
generator in the kernel, so the streams differ from numpy's but the
distributions are the same.
"""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from metal_mjx import model as M
from metal_mjx.gpu import GPU

from .env import HEAD_ACTUATORS, REWARD_NAMES, SOLE_HALF_LENGTH, ENCODER, DuckEnv, EnvConfig, touch_net

TASK = Path(__file__).with_name("task.h")
HEAD_POOL = 1 << 18  # head commands drawn and clamped ahead of time for EnvConfig.head_clearance (duck/task.h sample_head)

_LOAD = r"""
  Work w;
  for (int i = 0; i < NQ; i++) w.qpos[i] = qpos[env * NQ + i];
  for (int i = 0; i < NV; i++) { w.qvel[i] = qvel[env * NV + i]; w.warm[i] = warm[env * NV + i]; }
  real tk[T_NSTATE], act[NU], ob[T_NOBS_PRIV], ms[T_NMISC], s[NSENS];
  for (int i = 0; i < T_NSTATE; i++) tk[i] = task[env * T_NSTATE + i];
  for (int i = 0; i < NU; i++) act[i] = action[env * NU + i];
  for (int i = 0; i < NSENS; i++) s[i] = 0;
  uint rs = rng[env];
#ifdef SERVO
  w.srv_v = servo[env * T_NSERVO]; w.srv_soc0 = servo[env * T_NSERVO + 1]; w.srv_joules = servo[env * T_NSERVO + 2];
  w.srv_heat = servo[env * T_NSERVO + 3];
  for (int i = 0; i < NU; i++) { w.srv_temp[i] = servo[env * T_NSERVO + 4 + i]; w.srv_gear[i] = servo[env * T_NSERVO + 4 + NU + i]; }
#endif
#if NTC > 0
  task_step(w, params + env * NPARAM, ter, tenvs + env * TER_NROW, tk, rs, act, first + env * T_NFIRST, table, pool, servo0 + env * T_NSERVO, ob, ms, s);
#else
  task_step(w, params + env * NPARAM, params, params, tk, rs, act, first + env * T_NFIRST, table, pool, servo0 + env * T_NSERVO, ob, ms, s);
#endif
#ifdef SERVO
  servo[env * T_NSERVO] = w.srv_v; servo[env * T_NSERVO + 1] = w.srv_soc0; servo[env * T_NSERVO + 2] = w.srv_joules;
  servo[env * T_NSERVO + 3] = w.srv_heat;
  for (int i = 0; i < NU; i++) { servo[env * T_NSERVO + 4 + i] = w.srv_temp[i]; servo[env * T_NSERVO + 4 + NU + i] = w.srv_gear[i]; }
#endif
  for (int i = 0; i < NQ; i++) qpos[env * NQ + i] = w.qpos[i];
  for (int i = 0; i < NV; i++) { qvel[env * NV + i] = w.qvel[i]; warm[env * NV + i] = w.warm[i]; }
  for (int i = 0; i < T_NSTATE; i++) task[env * T_NSTATE + i] = tk[i];
  rng[env] = rs;
  for (int i = 0; i < T_NOBS_PRIV; i++) obs[env * T_NOBS_PRIV + i] = ob[i];
  for (int i = 0; i < T_NMISC; i++) misc[env * T_NMISC + i] = ms[i];
"""

_METAL = r"""
#include <metal_stdlib>
using namespace metal;
typedef float real;
#define CARR_I constant int
#define CARR_R constant float
#define DEVP device
%(PRELUDE)s
%(CORE)s
%(TASK)s
#define T_NFIRST (NQ + 2 * NV + T_NOBS_PRIV)

kernel void duck_step(device const float* params [[buffer(0)]],
                      device float* qpos [[buffer(1)]],
                      device float* qvel [[buffer(2)]],
                      device float* warm [[buffer(3)]],
                      device const float* action [[buffer(4)]],
                      device float* task [[buffer(5)]],
                      device uint* rng [[buffer(6)]],
                      device const float* first [[buffer(7)]],
                      device const float* table [[buffer(8)]],
                      device float* obs [[buffer(9)]],
                      device float* misc [[buffer(10)]],
                      device const float* pool [[buffer(11)]],
                      device float* servo [[buffer(12)]],
                      device const float* servo0 [[buffer(13)]],
#if NTC > 0
                      device const float* ter [[buffer(14)]],
                      device const float* tenvs [[buffer(15)]],
#endif
                      uint env [[thread_position_in_grid]]) {
%(LOAD)s
}
"""

_CPU = r"""
#include <cmath>
typedef float real;
typedef unsigned int uint;
#define CARR_I static const int
#define CARR_R static const real
#define DEVP
static inline uint min(uint a, uint b) { return a < b ? a : b; }
%(PRELUDE)s
%(CORE)s
%(TASK)s
#define T_NFIRST (NQ + 2 * NV + T_NOBS_PRIV)

extern "C" void duck_step(const float* params, float* qpos, float* qvel, float* warm, const float* action, float* task,
                          uint* rng, const float* first, const float* table, float* obs, float* misc, const float* pool,
                          float* servo, const float* servo0, const float* ter, const float* tenvs, int n) {
  for (int env = 0; env < n; env++) {
%(LOAD)s
  }
}
"""


def as_built(c: EnvConfig) -> bool:
    """Whether the kernel carries the state of a home-built robot (duck/env.py _build_robots)."""
    return bool(c.imu_tilt or c.imu_hold or c.switch_late or c.switch_wrong or any(c.switch_dead) or c.push_head or c.push_side or c.push_lean or c.past or c.touch_guess or c.servo_ramp or c.lag_ms or c.encoders or any(c.push_calm))


def _r(x: float) -> str:
    return f"((real)({float(x)!r}))"


def task_prelude(env: DuckEnv) -> str:
    """The T_* and S_* constants of duck/task.h for this environment's configuration."""
    c, L, prm = env.cfg, env.L, env.prm
    if prm is None or not c.use_imitation_reward:
        raise NotImplementedError("the GPU task requires the imitation reward (upstream's default)")
    s = L.sensor_slices
    f = c.head_range_factor
    built = as_built(c)
    ints = dict(
        T_BUILT=int(built), T_PAST=c.past, T_NCARD=env._card.shape[1] if c.robot_obs else 0, T_HEAT_BY_TORQUE=int(c.heat_by_torque),
        T_IMITATE_OWN=int(c.imitate_own_frame), T_ENCODERS=int(c.encoders), T_PUSH_CALM=int(any(c.push_calm)), T_LATE_AIM=int(bool(c.servo_ramp or c.lag_ms)), T_TOUCH_GUESS=int(c.touch_guess > 0), T_TOUCH_HIDDEN=len(touch_net()["b0"]) if c.touch_guess else 0,
        T_PUSH_SOMEWHERE=int(bool(c.push_head or c.push_side or c.push_lean)),
        T_HIST=max(c.action_max_delay, 1), T_DELAY_MIN=c.action_min_delay, T_DELAY_MAX=max(c.action_max_delay, c.action_min_delay),
        T_PUSH_ENABLE=int(c.push_enable), T_SPEED_LIMITS=int(c.use_motor_speed_limits), T_RESAMPLE_STEPS=c.command_resample_steps,
        T_EPISODE_LENGTH=c.episode_length, T_NB_STEPS=prm.nb_steps_in_period, T_REFDIM=prm.ndim,
        T_HEAD_FOLLOWS=int(c.head_follows_command), T_HEAD_A0=HEAD_ACTUATORS.start, T_HEAD_RESAMPLE=int(c.head_resample_prob > 0),
        T_STAND_RULE=int(c.stand_prob >= 0), T_CLEAN_RESET=int(c.clean_reset), T_HEAD_CLEARANCE=int(c.head_clearance),
        T_HEAD_POOL=HEAD_POOL, T_SERVO_OBS=int(c.servo_obs), T_CLEARANCE=int(c.scale_clearance != 0), T_HEAT=int(c.scale_heat != 0),
        T_TRACK_FILTERED=int(c.track_filter > 0), T_CMD_MIX=int(c.cmd_mix), T_CMD_HARD=int(c.cmd_hard), T_CMD_SECOND=int(c.cmd_second), T_CMD_FIRST=int(c.cmd_first), T_RANDOM_PHASE=int(c.random_phase), T_STEADY_LAG=int(c.steady_lag), T_BALANCE=int(c.balance_obs), T_ANSWER=int(c.scale_answer != 0), T_ANSWER_ASKED=int(c.answer_asked), T_STILL_BEAT=int(c.still_beat), T_STILL_LEGS=int(c.still_legs), T_TALL_START=int(c.tall_start > 0), T_PUSH_STRAIGHT=int(c.push_straight > 0), T_ROLL_LIMIT=int(c.roll_out > 0), T_TALL_SHOVE=int(c.tall_start > 0 and c.tall_shove),
        S_LFOOT_UP=s["left_foot_upvector"].start, S_RFOOT_UP=s["right_foot_upvector"].start,
        T_NX=len(prm.dxs), T_NY=len(prm.dys), T_NTH=len(prm.dthetas),
        S_GYRO=s["gyro"].start, S_ACC=s["accelerometer"].start, S_LINVEL=s["local_linvel"].start, S_UPVEC=s["upvector"].start,
        S_GANGVEL=s["global_angvel"].start, S_QUAT=s["orientation"].start, S_LFOOT_POS=s["left_foot_pos"].start,
        S_RFOOT_POS=s["right_foot_pos"].start, S_LFOOT_VEL=s["left_foot_global_linvel"].start,
        S_RFOOT_VEL=s["right_foot_global_linvel"].start, S_FRC=L.frc_slice.start,
        S_CONTACT_L=int(L.contact_adr[0]), S_CONTACT_R=int(L.contact_adr[1]),
    )
    reals = dict(
        T_PUSH_MAG0=c.push_magnitude_range[0], T_PUSH_MAG1=c.push_magnitude_range[1], T_MAX_MOTOR_VEL=c.max_motor_velocity,
        T_HEAD_RESAMPLE_P=c.head_resample_prob, T_STAND_PROB=max(c.stand_prob, 0.0),
        T_NOISE_LEVEL=c.noise_level, T_ENCODER=ENCODER, T_CTRL_DT=c.ctrl_dt, T_ACTION_SCALE=c.action_scale, T_NOISE_GYRO=c.noise_level * c.noise_gyro,
        T_NOISE_ACC=c.noise_level * c.noise_accelerometer, T_NOISE_JOINT_VEL=c.noise_level * c.noise_joint_vel,
        T_DOF_VEL_SCALE=c.dof_vel_scale, T_TRACKING_SIGMA=c.tracking_sigma,
        T_SCALE_LIN=c.scale_tracking_lin_vel, T_SCALE_ANG=c.scale_tracking_ang_vel, T_SCALE_TORQUE=c.scale_torques,
        T_SCALE_RATE=c.scale_action_rate, T_SCALE_ALIVE=c.scale_alive, T_SCALE_IMIT=c.scale_imitation, T_SCALE_STILL=c.scale_stand_still,
        T_LIN_VEL_X0=c.lin_vel_x[0], T_LIN_VEL_X1=c.lin_vel_x[1], T_LIN_VEL_Y0=c.lin_vel_y[0], T_LIN_VEL_Y1=c.lin_vel_y[1],
        T_ANG_VEL0=c.ang_vel_yaw[0], T_ANG_VEL1=c.ang_vel_yaw[1],
        T_NECK_PITCH0=c.neck_pitch_range[0] * f, T_NECK_PITCH1=c.neck_pitch_range[1] * f,
        T_HEAD_PITCH0=c.head_pitch_range[0] * f, T_HEAD_PITCH1=c.head_pitch_range[1] * f,
        T_HEAD_YAW0=c.head_yaw_range[0] * f, T_HEAD_YAW1=c.head_yaw_range[1] * f,
        T_HEAD_ROLL0=c.head_roll_range[0] * f, T_HEAD_ROLL1=c.head_roll_range[1] * f,
        T_DX0=prm.dx_range[0], T_DX1=prm.dx_range[1], T_DY0=prm.dy_range[0], T_DY1=prm.dy_range[1],
        T_DTH0=prm.dtheta_range[0], T_DTH1=prm.dtheta_range[1],
        T_SCALE_SERVO_HEAT=c.scale_servo_heat, T_SCALE_SERVO_HOT=c.scale_servo_hot, T_SERVO_HOT=c.servo_hot_from,
        T_SCALE_CLEARANCE=c.scale_clearance, T_CLEARANCE_TARGET=c.clearance_target, T_SOLE_HALF=SOLE_HALF_LENGTH,
        T_TRACK_RATE=c.ctrl_dt / c.track_filter if c.track_filter > 0 else 0.0, T_TRACK_S0=c.track_sigma[0], T_TRACK_S1=c.track_sigma[1],
        T_TRACK_W0=c.track_sigma_yaw[0], T_TRACK_W1=c.track_sigma_yaw[1], T_SCALE_IMPACT=c.scale_impact, T_SCALE_SHAKE=c.scale_shake,
        T_SCALE_SLIP=c.scale_slip, T_SCALE_POWER=c.scale_power, T_POWER_STANDING=c.power_standing, T_PUSH_STRAIGHT_P=c.push_straight, T_ROLL_OUT=float(np.radians(c.roll_out)), T_SCALE_JERK=c.scale_jerk, T_SCALE_ANSWER=c.scale_answer, T_REWARD_FLOOR=c.reward_floor,
        T_BALANCE_RATE=c.ctrl_dt / c.balance_tau, T_BALANCE_GAIN=c.balance_gain, T_NOISE_ODO=c.noise_level * c.noise_odometry,
        T_TOUCH_GAIN=touch_net()["gain"] if c.touch_guess else 0.0, T_SERVO_RAMP=c.servo_ramp or 1e6, T_IMU_HOLD=c.imu_hold, T_SWITCH_WRONG=c.switch_wrong, T_PUSH_HEAD=c.push_head, T_PUSH_LEAN=c.push_lean, T_PUSH_HEAD_SCALE=c.push_head_scale, T_PUSH_SIDE=c.push_side,
        T_LEAN_N0=c.lean_force[0], T_LEAN_N1=c.lean_force[1], T_PUSH_MASS=env.push_table()["mass"] if built else 0.0,
        T_FOOT_Z0=env._foot_z0 or 0.0, T_SCALE_HEAT=c.scale_heat, T_HEAT_TAU=c.heat_tau, T_HEAT_SUSTAINABLE=c.heat_sustainable,
    )
    out = [f"#define {k} {int(v)}" for k, v in ints.items()] + [f"#define {k} {_r(v)}" for k, v in reals.items()]

    def arr(kind, name, values, fmt):
        return f"{kind} {name}[{len(values)}] = {{{', '.join(fmt(v) for v in values)}}};"

    fr = lambda v: repr(float(v))
    out += [
        arr("CARR_R", "t_default", env.default_actuator, fr),
        arr("CARR_R", "t_stand", env._stand_pose, fr), arr("CARR_R", "t_damping", env._damping, fr),
        arr("CARR_R", "t_qpos_noise", c.noise_level * env._joint_noise, fr),
        arr("CARR_I", "t_backlash_adr", L.backlash_qpos_adr, lambda v: str(int(v))),
        arr("CARR_R", "t_dxs", prm.dxs, fr), arr("CARR_R", "t_dys", prm.dys, fr), arr("CARR_R", "t_dthetas", prm.dthetas, fr),
    ]
    if c.touch_guess:
        out += [arr("CARR_R", f"t_touch_{k}", touch_net()[k].reshape(-1), fr) for k in ("mean", "std", "w0", "b0", "w1", "b1")]
    if built:
        tab = env.push_table()
        out += [arr("CARR_R", "t_push_turn", tab["turn"].reshape(-1), fr), arr("CARR_R", "t_push_com", tab["com"], fr), arr("CARR_R", "t_push_head", tab["head"], fr)]
    return "\n".join(out) + "\n"


def _sources(env: DuckEnv, spec: M.ModelSpec, template: str) -> str:
    prelude = M.prelude(spec, {"NSUB": env.cfg.n_substeps}) + task_prelude(env)
    return template % dict(PRELUDE=prelude, CORE=M.core_source(spec), TASK=TASK.read_text(), LOAD=_LOAD)


class GpuDuckEnv(DuckEnv):
    """``DuckEnv`` with the whole control step (task logic and physics) in one Metal dispatch."""

    def __init__(self, task: str = "flat_terrain_backlash", num_envs: int = 8192, cfg: EnvConfig | None = None,
                 seed: int = 0, nthread: int | None = None, device: str = "metal", setup=None, specialize: bool = True,
                 patch: float = M.MJX_PATCH, model=None):
        """``setup(env)``: called once the per-environment models exist and before the kernel is built, to
        change them (duck/rugged.py draws its worlds there; it may also set ``env.servo_params``, one
        metal_mjx ServoParams per environment). ``specialize``: generate the step for this batch of
        environments (metal_mjx/gen.py Live) rather than one that takes any parameters. ``patch``: see
        metal_mjx.model.export. ``model``: a compiled variant of the task's model (duck/rugged.py: with lumps,
        ridges and rugs on its floor, which ``setup`` hands to the kernel as ``env.terrain``)."""
        self._ready = False
        self.terrain = None
        super().__init__(task, num_envs, cfg, seed, nthread, backend="cpu", model=model)  # numpy env: reset logic and randomized models
        self.servo_params = None
        if setup is not None:
            setup(self)
            super().reset()  # first states and observations of the changed models
        c = self.cfg
        if c.scale_clearance and self._foot_z0 is None:
            # the clearance reward measures a foot's height from where the soles stand; the numpy task takes that
            # from its first step, so take one such step here (native MuJoCo) and put everything back
            saved = {k: v.copy() for k, v in vars(self).items() if isinstance(v, np.ndarray)}
            rng_state = self.rng.bit_generator.state
            DuckEnv.step(self, np.zeros((num_envs, self.L.nu)))
            for k, v in saved.items():
                setattr(self, k, v)
            self.rng.bit_generator.state = rng_state
        ter = self.terrain  # what lies on the floor, if anything (set by ``setup``)
        base = M.export(self.model, terrain=ter)
        servos = self.servo_params or [M.ServoParams(**(c.servo or {}))] * num_envs
        params = np.stack([M.pack_params(base, m, sp) for m, sp in zip(self.models, servos)])
        spec = M.export(self.model, params if specialize else None, servo=c.servo_model, patch=patch, terrain=ter)
        self.spec = spec
        # the servo model's state at the start of each environment's episodes: its own state of charge, and its
        # own temperature for each winding
        srng = np.random.default_rng(seed + 7717)
        self.servo0 = np.stack([M.servo_initial_state(spec.nu, soc, srng.uniform(*c.servo_temp, spec.nu))
                                for soc in srng.uniform(*c.servo_soc, num_envs)])
        if c.servo_obs:
            cols = np.concatenate([(self.servo0[:, 4 : 4 + spec.nu] - 25.0) / 50.0, self.servo0[:, :1] / 7.4], axis=1)
            self.first_obs["privileged_state"][:, -(spec.nu + 1):] = cols
        n = num_envs
        self.n_state_obs = self.first_obs["state"].shape[1]
        self.n_priv_obs = self.first_obs["privileged_state"].shape[1]
        self.n_task = task_state(self).shape[1]
        self.n_first = spec.nq + 2 * spec.nv + self.n_priv_obs
        self.device = device
        table = self.prm.table.astype(np.float32).reshape(-1)
        shapes = [
            ("params", (n, spec.nlive), np.float32), ("qpos", (n, spec.nq), np.float32), ("qvel", (n, spec.nv), np.float32),
            ("warm", (n, spec.nv), np.float32), ("action", (n, spec.nu), np.float32), ("task", (n, self.n_task), np.float32),
            ("rng", (n,), np.uint32), ("first", (n, self.n_first), np.float32), ("table", table.shape, np.float32),
            ("obs", (n, self.n_priv_obs), np.float32), ("misc", (n, 3 + len(REWARD_NAMES)), np.float32),
            ("pool", (HEAD_POOL if c.head_clearance else 1, 4), np.float32),
            ("servo", (n, spec.nservo), np.float32), ("servo0", (n, spec.nservo), np.float32),
            # what lies on the floor: the shared data and a row per environment (metal_mjx/model.py Terrain)
            ("ter", (1,) if ter is None else ter.shared.shape, np.float32), ("tenv", (1,) if ter is None else ter.rows.shape, np.float32),
        ]
        if device == "metal":
            self.gpu = GPU()
            self._kernel = self.gpu.kernel(_sources(self, spec, _METAL), "duck_step", fast_math=False)
            self._bufs = [self.gpu.buffer(shape, dtype) for _, shape, dtype in shapes]
            arrays = [b.np for b in self._bufs]
        else:  # the same sources compiled for the CPU (tests)
            self._lib = _build_cpu(_sources(self, spec, _CPU))
            arrays = [np.zeros(shape, dtype) for _, shape, dtype in shapes]
        self.b = {name: a for (name, _, _), a in zip(shapes, arrays)}
        self.b["table"][:] = table
        if ter is not None:
            self.b["ter"][:], self.b["tenv"][:] = ter.shared, ter.rows
        if c.head_clearance:  # the numpy environment's own draw, taken from its own stream of random numbers
            self.b["pool"][:] = np.random.default_rng(seed + 4391).uniform(*self._head_range(), (HEAD_POOL, 4))
            from .clearance import clamp_head

            self.b["pool"][:] = clamp_head(self.b["pool"].astype(np.float64))
        self.b["params"][:] = spec.live_rows(params)
        self.b["rng"][:] = np.random.default_rng(seed + 977).integers(1, 2**32, n, dtype=np.uint32)
        self._ready = True
        self._upload()

    def _head_range(self) -> tuple[np.ndarray, np.ndarray]:
        c, f = self.cfg, self.cfg.head_range_factor
        r = np.array([c.neck_pitch_range, c.head_pitch_range, c.head_yaw_range, c.head_roll_range]) * f
        return r[:, 0], r[:, 1]

    # ------------------------------------------------------------- state

    def _upload(self) -> None:
        """Copy the numpy environment's state (after a reset, or set by a test) to the kernel's buffers."""
        b = self.b
        b["qpos"][:], b["qvel"][:], b["warm"][:] = self.qpos, self.qvel, self.warmstart
        b["task"][:] = task_state(self)
        b["servo"][:] = b["servo0"][:] = self.servo0
        b["first"][:] = np.concatenate(
            [self.first_qpos, self.first_qvel, self.first_warmstart, self.first_obs["privileged_state"]], axis=1
        )

    def reset(self) -> dict[str, np.ndarray]:
        obs = super().reset()
        if self._ready:
            if self.cfg.servo_obs:
                nu = self.spec.nu
                cols = np.concatenate([(self.servo0[:, 4 : 4 + nu] - 25.0) / 50.0, self.servo0[:, :1] / 7.4], axis=1)
                obs["privileged_state"][:, -(nu + 1):] = self.first_obs["privileged_state"][:, -(nu + 1):] = cols
            self._upload()
        return obs

    # -------------------------------------------------------------- step

    def step(self, action: np.ndarray):
        """One control step. The returned observations are views of the kernel's
        output buffer: use or copy them before the next call."""
        b = self.b
        b["action"][:] = action
        if self.device == "metal":
            self._kernel.run(self._bufs, self.n)
        else:
            p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
            self._lib.duck_step(*(p(b[k]) for k in ("params", "qpos", "qvel", "warm", "action", "task", "rng", "first", "table", "obs", "misc",
                                                    "pool", "servo", "servo0", "ter", "tenv")), ctypes.c_int(self.n))
        misc = b["misc"]
        obs = {"state": b["obs"][:, : self.n_state_obs], "privileged_state": b["obs"]}
        metrics = {name: misc[:, 3 + i] for i, name in enumerate(REWARD_NAMES)}
        return obs, misc[:, 0], misc[:, 1] > 0.5, misc[:, 2] > 0.5, metrics


def task_state(env: DuckEnv) -> np.ndarray:
    """The numpy environment's bookkeeping in the kernel's layout (the TK_* offsets of duck/task.h)."""
    cols = [
        env.command, env.last_act, env.last_last_act, env.last_last_last_act, env.motor_targets, env.feet_air_time,
        env.last_contact.astype(np.float64), env.swing_peak, env.push_step[:, None], env.push_interval_steps[:, None],
        env.imitation_i[:, None], env.cmd_step[:, None], env.ep_steps[:, None], env.prev_done[:, None].astype(np.float64),
        env.action_history.reshape(env.n, -1), env.heat, env.vel_mean, env.feet_vz, env.lag[:, None],
        *([env.balance] if env.cfg.balance_obs else []),
    ]
    if as_built(env.cfg):
        cols += [env.imu_turn.reshape(env.n, 9), env.dead, env.late[:, None], env.guesses[:, None], env.sooner[:, None], env.lag_part[:, None], env.aim, np.nan_to_num(env.read_last), env.calm[:, None], env.imu_last, env.seen, env.lean, env.memory.reshape(env.n, -1)]
    return np.concatenate([np.asarray(x, dtype=np.float64) for x in cols], axis=1)


def _build_cpu(src: str):
    key = hashlib.sha1(src.encode()).hexdigest()[:16]
    build = Path(tempfile.gettempdir()) / "metal_mjx_build"
    build.mkdir(exist_ok=True)
    cpp, lib = build / f"duck_{key}.cpp", build / f"duck_{key}.dylib"
    if not lib.exists():
        cpp.write_text(src)
        res = subprocess.run(["xcrun", "clang++", "-std=c++17", "-O2", "-shared", "-fPIC", "-o", str(lib), str(cpp)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"clang++ failed:\n{res.stderr[:4000]}")
    return ctypes.CDLL(str(lib))


def make_env(task: str, num_envs: int, cfg: EnvConfig | None = None, seed: int = 0, backend: str = "gpu",
             nthread: int | None = None) -> DuckEnv:
    """``gpu``: task logic and physics on the GPU. ``metal``: physics on the GPU, task logic in numpy.
    ``cpu``: native MuJoCo on CPU threads, task logic in numpy."""
    if backend == "gpu":
        return GpuDuckEnv(task, num_envs, cfg, seed=seed, nthread=nthread)
    return DuckEnv(task, num_envs, cfg, seed=seed, nthread=nthread, backend=backend)
