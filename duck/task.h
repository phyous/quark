// Copyright 2025 DeepMind Technologies Limited
// Copyright 2025 Antoine Pirrone - Steve Nguyen
// Copyright 2025 The Brax Authors.
//
// Upstream portions licensed under the Apache License, Version 2.0.
// See NOTICE.md and hardware/cad/upstream/LICENSE.
//
// Modified for Quark. The Open Duck joystick task and episode and reset logic
// from Brax and MuJoCo Playground run here as a Metal kernel.

// The Open Duck Mini v2 joystick task, as kernel code.
//
// One call is one control step of ONE environment: action delay and pushes,
// the physics substeps, observations with sensor noise, rewards, termination,
// command resampling, the episode limit and the auto-reset. It is the same
// logic as duck/env.py (the numpy version, itself a port of upstream
// joystick.py and the brax wrappers), statement for statement; env.py stays
// the reference and tests/test_gpu_env.py compares the two.
//
// Included after metal_mjx/core.h. gpu_env.py generates the T_* constants.

// persistent per-environment task state, a flat array of T_NSTATE floats
#define TK_COMMAND 0                       // 7
#define TK_LAST_ACT (TK_COMMAND + 7)       // NU
#define TK_LAST2 (TK_LAST_ACT + NU)        // NU
#define TK_LAST3 (TK_LAST2 + NU)           // NU
#define TK_TARGETS (TK_LAST3 + NU)         // NU
#define TK_AIR (TK_TARGETS + NU)           // 2
#define TK_LAST_CONTACT (TK_AIR + 2)       // 2
#define TK_SWING (TK_LAST_CONTACT + 2)     // 2
#define TK_PUSH_STEP (TK_SWING + 2)
#define TK_PUSH_INTERVAL (TK_PUSH_STEP + 1)
#define TK_IMIT (TK_PUSH_INTERVAL + 1)
#define TK_CMD_STEP (TK_IMIT + 1)
#define TK_EP_STEPS (TK_CMD_STEP + 1)
#define TK_PREV_DONE (TK_EP_STEPS + 1)
#define TK_HIST (TK_PREV_DONE + 1)         // T_HIST * NU, newest first
#define TK_HEAT (TK_HIST + T_HIST * NU)    // NU: running mean of winding torque squared (the heat penalty)
#define TK_VMEAN (TK_HEAT + NU)            // 3: running mean of forward, sideways and turning speed (T_TRACK_FILTER)
#define TK_FVZ (TK_VMEAN + 3)              // 2: each foot's vertical speed one step ago (the landing penalty)
#define TK_LAG (TK_FVZ + 2)                // this robot's control lag in control steps (T_STEADY_LAG)
#define TK_BALANCE (TK_LAG + 1)            // 6: up and velocity in the trunk's frame, as the robot works them out (T_BALANCE)
// the robot as built (duck/env.py _build_robots): the balance sensor's axes in the trunk's (9), each switch's fault (0, 1 never closes, 2 never
// opens), whether the switches are read a step late; then the last good sample of the balance sensor (6), the switches a step ago (2), a push
// that is under way: steps left, impulse a step (world), where it meets the trunk's frame (7); then the memory, newest first
#define TK_IMU_TURN (TK_BALANCE + 6 * T_BALANCE)
#define TK_DEAD (TK_IMU_TURN + 9)
#define TK_LATE (TK_DEAD + 2)
#define TK_GUESS (TK_LATE + 1)             // 2: no switches, touch is guessed from the servos' load; how much sooner it believes in "down"
#define TK_PART (TK_GUESS + 2)             // physics steps of a control step in which the servo still has its last order
#define TK_AIM (TK_PART + 1)               // NU: where each servo aims at this moment (T_SERVO_RAMP)
#define TK_READ (TK_AIM + NU)              // NU: the joints' angles as last read (T_ENCODERS)
#define TK_CALM (TK_READ + NU)             // 1: pushed as in the trial, 2: not at all (T_PUSH_CALM)
#define TK_IMU_LAST (TK_CALM + 1)
#define TK_SEEN (TK_IMU_LAST + 6)
#define TK_LEAN (TK_SEEN + 2)
#define TK_PAST (TK_LEAN + 7)
#define T_NFRAME (3 + 2 * NU + 2)
#define T_NSTATE (T_BUILT ? TK_PAST + T_PAST * T_NFRAME : TK_IMU_TURN)

#define T_NOBS_NOW (6 + 7 + 6 * NU + 4 + 6 * T_BALANCE)
#define T_NOBS_STATE (T_NOBS_NOW + T_PAST * T_NFRAME)
#define T_NOBS_PRIV (T_NOBS_STATE + T_NCARD + 15 + 2 * NU + 1 + NU + 2 + 6 + 2 + T_REFDIM + 1 + 2 + T_SERVO_OBS * (NU + 1))
#define T_NMISC 12                         // reward, done, truncation, 9 scaled reward terms
#define T_NSERVO (4 + 2 * NU)              // the servo model's state (metal_mjx/model.py servo_state_size)
#define T_PI K(3.14159265358979323846)
#ifdef __METAL_VERSION__
#define T_ATAN2(y, x) atan2(y, x)
#else
#define T_ATAN2(y, x) std::atan2(y, x)
#endif

// PCG (RXS-M-XS, 32-bit state): one independent stream per environment.
FN real rnd(TP uint& s) {
  s = s * 747796405u + 2891336453u;
  uint x = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  x = (x >> 22u) ^ x;
  return (real)(x >> 8u) * K(5.9604644775390625e-8);  // [0, 1)
}

FN real rnd_range(TP uint& s, real lo, real hi) { return lo + (hi - lo) * rnd(s); }

// A head command [neck pitch, head pitch, head yaw, head roll]: uniform over the command range, or
// (T_HEAD_CLEARANCE) one of T_HEAD_POOL poses drawn that way and pulled back to where the real head
// clears the trunk (duck/clearance.py clamp_head, done ahead of time: the search is far too branchy
// for a kernel, and a dispatch waits for its slowest threads).
FN void sample_head(TP uint& rs, DEVP const real* pool, TP real* cmd) {
#if T_HEAD_CLEARANCE
  uint i = min((uint)(rnd(rs) * K(T_HEAD_POOL)), (uint)(T_HEAD_POOL - 1));
  for (int k = 0; k < 4; k++) cmd[3 + k] = pool[i * 4 + k];
#else
  cmd[3] = rnd_range(rs, T_NECK_PITCH0, T_NECK_PITCH1);
  cmd[4] = rnd_range(rs, T_HEAD_PITCH0, T_HEAD_PITCH1);
  cmd[5] = rnd_range(rs, T_HEAD_YAW0, T_HEAD_YAW1);
  cmd[6] = rnd_range(rs, T_HEAD_ROLL0, T_HEAD_ROLL1);
#endif
}

FN void sample_command(TP uint& rs, DEVP const real* pool, TP real* cmd) {
  cmd[0] = rnd_range(rs, T_LIN_VEL_X0, T_LIN_VEL_X1);
  cmd[1] = rnd_range(rs, T_LIN_VEL_Y0, T_LIN_VEL_Y1);
  cmd[2] = rnd_range(rs, T_ANG_VEL0, T_ANG_VEL1);
  sample_head(rs, pool, cmd);
#if T_CMD_FIRST  // what the first set of legs is for
  {
    real u = rnd(rs), v = rnd(rs), r = rnd(rs), t = cmd[2] / T_ANG_VEL1;
    cmd[1] = K(0);
    if (u < K(0.7)) { cmd[0] = v < K(0.3333333) ? K(0.04) + K(0.11) * r : K(0.15) + (T_LIN_VEL_X1 - K(0.15)) * R_SQRT(r); cmd[2] = t * R_ABS(t); }
    else { cmd[0] = K(0); cmd[2] = v < K(0.7) ? K(0.2) + K(1.2) * r : K(-0.2) - K(0.35) * r; }
  }
#elif T_CMD_SECOND  // what a second set of legs is for (duck/env.py sample_command)
  {
    real u = rnd(rs), v = rnd(rs), y = cmd[1] / T_LIN_VEL_Y1, t = cmd[2] / T_ANG_VEL1;
    real side = (y < K(0) ? K(-1) : K(1)) * (K(0.04) + (T_LIN_VEL_Y1 - K(0.04)) * R_ABS(y)), spin = (t < K(0) ? K(-1) : K(1)) * (K(1) + (T_ANG_VEL1 - K(1)) * R_ABS(t));
    if (u < K(0.3)) { cmd[0] = T_LIN_VEL_X0 + (K(-0.04) - T_LIN_VEL_X0) * v; cmd[1] = K(0); cmd[2] = K(0); }
    else if (u < K(0.6)) { cmd[0] = K(0); cmd[1] = side; cmd[2] = K(0); }
    else if (u < K(0.8)) { cmd[0] = K(-0.05) + K(0.25) * v; cmd[1] = side; cmd[2] *= K(0.4); }
    else { cmd[0] = K(0); cmd[1] = K(0); cmd[2] = spin; }
  }
#elif T_CMD_MIX  // walk commands as a home asks for them (duck/env.py sample_command)
  {
    real u = rnd(rs), v = rnd(rs);
    if (u < (T_CMD_HARD ? K(0.30) : K(0.4))) { cmd[0] = K(0.04) + (T_LIN_VEL_X1 - K(0.04)) * v; cmd[1] = K(0); cmd[2] *= K(0.4); }
    else if (u < (T_CMD_HARD ? K(0.50) : K(0.6))) {
      real turn = cmd[2] / T_ANG_VEL1;
      cmd[0] = K(0); cmd[1] = K(0);
      cmd[2] = (turn < K(0) ? K(-1) : K(1)) * (K(0.2) + (T_ANG_VEL1 - K(0.2)) * (T_CMD_HARD ? R_ABS(turn) : turn * turn));
    }
    else if (T_CMD_HARD && u >= K(0.60) && u < K(0.72)) {  // straight to the side
      real way = cmd[1] / T_LIN_VEL_Y1;
      cmd[0] = K(0); cmd[2] = K(0); cmd[1] = (way < K(0) ? K(-1) : K(1)) * (K(0.04) + (T_LIN_VEL_Y1 - K(0.04)) * R_ABS(way));
    }
    else if (u < (T_CMD_HARD ? K(0.60) : K(0.7))) { cmd[0] = T_LIN_VEL_X0 + (K(-0.04) - T_LIN_VEL_X0) * v; cmd[2] = K(0); }
  }
#endif
#if T_STAND_RULE
  if (rnd(rs) < T_STAND_PROB)  // stand still; the head keeps its command
    for (int i = 0; i < 3; i++) cmd[i] = K(0);
#else
  if (rnd(rs) < K(0.1))  // 10% chance of an all-zero command
    for (int i = 0; i < 7; i++) cmd[i] = K(0);
#endif
}

FN int nearest(real x, real lo, real hi, int n, int which) {
  x = R_MIN(R_MAX(x, lo), hi);
  int best = 0;
  real bd = K(1e30);
  for (int i = 0; i < n; i++) {
    real g = which == 0 ? t_dxs[i] : (which == 1 ? t_dys[i] : t_dthetas[i]);
    real d = R_ABS(g - x);
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}

FN real finite_or_zero(real x) { return x == x ? x : K(0); }

// obs: T_NOBS_PRIV floats (the policy's observation is its first T_NOBS_STATE).
// first: this environment's first state and observation [qpos, qvel, warm, obs].
// table: reference motions, [gait x][gait y][gait yaw][phase][T_REFDIM].
// pool: reachable head commands (see sample_head).
// servo0: the servo model's state at the start of this environment's episodes (used when SERVO is defined).
// ter, tenv: what lies on the floor (metal_mjx/model.py Terrain; any valid pointers on a flat floor).
FN void task_step(TP Work& w, PARP par, PARP ter, PARP tenv, TP real* tk, TP uint& rs, TP const real* action, DEVP const real* first,
                  DEVP const real* table, DEVP const real* pool, DEVP const real* servo0, TP real* obs, TP real* misc,
                  TP real* sens) {
  // brax AutoResetWrapper: clear the step count of an episode that ended
  if (tk[TK_PREV_DONE] > K(0.5)) tk[TK_EP_STEPS] = K(0);

  // ---- before the physics (upstream Joystick.step)
  // gait phase and the reference motion of the gait nearest to the command
  int im = ((int)tk[TK_IMIT] + 1) % T_NB_STEPS;
  tk[TK_IMIT] = K(im);
  real phase[2], ref[T_REFDIM];
  real ang = K(im) / K(T_NB_STEPS) * K(2) * T_PI;
  phase[0] = R_COS(ang); phase[1] = R_SIN(ang);
  {
    int ix = nearest(tk[TK_COMMAND], T_DX0, T_DX1, T_NX, 0);
    int iy = nearest(tk[TK_COMMAND + 1], T_DY0, T_DY1, T_NY, 1);
    int ith = nearest(tk[TK_COMMAND + 2], T_DTH0, T_DTH1, T_NTH, 2);
    int base = (((ix * T_NY + iy) * T_NTH + ith) * T_NB_STEPS + im) * T_REFDIM;
    for (int k = 0; k < T_REFDIM; k++) ref[k] = table[base + k];
  }

  // action delay: newest action first in the history
  for (int j = T_HIST - 1; j >= 1; j--)
    for (int a = 0; a < NU; a++) tk[TK_HIST + j * NU + a] = tk[TK_HIST + (j - 1) * NU + a];
  for (int a = 0; a < NU; a++) tk[TK_HIST + a] = action[a];
  int delay = T_DELAY_MIN;
#if T_STEADY_LAG
  delay = (int)tk[TK_LAG];
#elif T_DELAY_MAX > T_DELAY_MIN
  delay = T_DELAY_MIN + (int)(rnd(rs) * K(T_DELAY_MAX - T_DELAY_MIN));
  if (delay > T_DELAY_MAX - 1) delay = T_DELAY_MAX - 1;
#endif

  // random push on the base's planar velocity
  real theta = rnd(rs) * K(2) * T_PI;
#if T_PUSH_STRAIGHT  // more of them from straight ahead or behind (EnvConfig.push_straight)
  {
    real qw = w.qpos[3], qx = w.qpos[4], qy = w.qpos[5], qz = w.qpos[6];
    real along = T_ATAN2(K(2) * (qw * qz + qx * qy), K(1) - K(2) * (qy * qy + qz * qz)) + (rnd(rs) < K(0.5) ? T_PI : K(0)) + rnd_range(rs, K(-0.26), K(0.26));
    if (rnd(rs) < T_PUSH_STRAIGHT_P) theta = along;
  }
#endif
  real magnitude = rnd_range(rs, T_PUSH_MAG0, T_PUSH_MAG1);
#if T_PUSH_CALM  // some robots are pushed no harder than in Quark's trial
  int hard = tk[TK_CALM] < K(0.5);
  if (!hard) magnitude = K(0.3) + K(0.3) * (magnitude - T_PUSH_MAG0) / R_MAX(T_PUSH_MAG1 - T_PUSH_MAG0, K(1e-9));
#else
  int hard = 1;
#endif
  int interval = (int)tk[TK_PUSH_INTERVAL];
  int push = T_PUSH_ENABLE && (((int)tk[TK_PUSH_STEP] + 1) % interval == 0);
#if T_PUSH_SOMEWHERE  // duck/env.py _pushed_somewhere: at the head, off the middle, or lasting
  {
    TP real* ln = tk + TK_LEAN;
    if (push) {
      int at_head = (rnd(rs) < T_PUSH_HEAD) && hard, lasts = (rnd(rs) < T_PUSH_LEAN) && hard;
      real steps = (real)(25 + (int)(K(75) * rnd(rs)));
      real newton = rnd_range(rs, T_LEAN_N0, T_LEAN_N1) * (at_head ? K(1) : K(2));
      real size = lasts ? newton * T_CTRL_DT : magnitude * T_PUSH_MASS * (at_head ? T_PUSH_HEAD_SCALE : K(1));
      ln[0] = lasts ? steps : K(1); ln[1] = R_COS(theta) * size; ln[2] = R_SIN(theta) * size; ln[3] = K(0);
      for (int k = 0; k < 3; k++) {
        real u = K(2) * rnd(rs) - K(1);
        ln[4 + k] = at_head ? t_push_head[k] + K(0.03) * u : t_push_com[k] + (hard ? T_PUSH_SIDE : K(0)) * u;
      }
    }
    if (ln[0] > K(0)) {
      real qw = w.qpos[3], qx = w.qpos[4], qy = w.qpos[5], qz = w.qpos[6], R[9], f[6], dv[6];
      R[0] = K(1) - K(2) * (qy * qy + qz * qz); R[1] = K(2) * (qx * qy - qw * qz); R[2] = K(2) * (qx * qz + qw * qy);
      R[3] = K(2) * (qx * qy + qw * qz); R[4] = K(1) - K(2) * (qx * qx + qz * qz); R[5] = K(2) * (qy * qz - qw * qx);
      R[6] = K(2) * (qx * qz - qw * qy); R[7] = K(2) * (qy * qz + qw * qx); R[8] = K(1) - K(2) * (qx * qx + qy * qy);
      for (int k = 0; k < 3; k++) f[k] = R[k] * ln[1] + R[3 + k] * ln[2] + R[6 + k] * ln[3];
      f[3] = ln[5] * f[2] - ln[6] * f[1]; f[4] = ln[6] * f[0] - ln[4] * f[2]; f[5] = ln[4] * f[1] - ln[5] * f[0];
      for (int i = 0; i < 6; i++) { dv[i] = K(0); for (int k = 0; k < 6; k++) dv[i] += t_push_turn[i * 6 + k] * f[k]; }
      for (int k = 0; k < 3; k++) { w.qvel[k] += R[k * 3] * dv[0] + R[k * 3 + 1] * dv[1] + R[k * 3 + 2] * dv[2]; w.qvel[3 + k] += dv[3 + k]; }
      ln[0] -= K(1);
    }
  }
#else
  if (push) { w.qvel[0] += R_COS(theta) * magnitude; w.qvel[1] += R_SIN(theta) * magnitude; }
#endif

  real lim = T_MAX_MOTOR_VEL * T_CTRL_DT, order[NU];  // order: what the servos were told before
  for (int a = 0; a < NU; a++) order[a] = tk[TK_TARGETS + a];
  for (int a = 0; a < NU; a++) {
    real target = t_default[a] + tk[TK_HIST + delay * NU + a] * T_ACTION_SCALE;
#if T_ROLL_LIMIT
    if (a == 1) target = R_MIN(target, T_ROLL_OUT);
    if (a == 10) target = R_MAX(target, -T_ROLL_OUT);
#endif
#if T_SPEED_LIMITS
    target = R_MIN(R_MAX(target, tk[TK_TARGETS + a] - lim), tk[TK_TARGETS + a] + lim);
#endif
#if T_HEAD_FOLLOWS
    if (a >= T_HEAD_A0 && a < T_HEAD_A0 + 4) {  // the head servos follow the command, not the policy
      real want = t_default[a] + tk[TK_COMMAND + 3 + a - T_HEAD_A0];
      target = R_MIN(R_MAX(want, tk[TK_TARGETS + a] - lim), tk[TK_TARGETS + a] + lim);
    }
#endif
    tk[TK_TARGETS + a] = target;
    w.ctrl[a] = target;
  }

  // ---- physics
#ifdef SERVO
  w.srv_heat = K(0);  // winding heat of this control step, J
#endif
  for (int i = 0; i < NSUB; i++) {
#if T_LATE_AIM  // the order reaches the servo part of a step late, and its aim moves there no faster than its firmware lets it
    for (int a = 0; a < NU; a++) {
      real to = i >= (int)tk[TK_PART] ? tk[TK_TARGETS + a] : order[a];
      tk[TK_AIM + a] += R_MIN(R_MAX(to - tk[TK_AIM + a], -T_SERVO_RAMP * opt_timestep), T_SERVO_RAMP * opt_timestep);
    }
    for (int a = 0; a < NU; a++) w.ctrl[a] = tk[TK_AIM + a];
#endif
    physics_step(w, par, ter, tenv, sens, i == NSUB - 1);
  }

  // ---- after the physics
  real contact[2];
  contact[0] = sens[S_CONTACT_L] > K(0) ? K(1) : K(0);
  contact[1] = sens[S_CONTACT_R] > K(0) ? K(1) : K(0);
  tk[TK_AIR] += T_CTRL_DT; tk[TK_AIR + 1] += T_CTRL_DT;
  tk[TK_SWING] = R_MAX(tk[TK_SWING], sens[S_LFOOT_POS + 2]);
  tk[TK_SWING + 1] = R_MAX(tk[TK_SWING + 1], sens[S_RFOOT_POS + 2]);

  real jang[NU], jvel[NU], jq[NU];
  for (int a = 0; a < NU; a++) {
    jq[a] = w.qpos[act_qposadr[a]];
    jang[a] = jq[a] + (t_backlash_adr[a] >= 0 ? w.qpos[t_backlash_adr[a] >= 0 ? t_backlash_adr[a] : 0] : K(0));
    jvel[a] = w.qvel[act_dofadr[a]];
  }

  // observation (noise: gyro 3, accelerometer 3, joint angles NU, joint velocities NU)
  int o = 0;
  for (int k = 0; k < 3; k++) obs[o++] = sens[S_GYRO + k] + (K(2) * rnd(rs) - K(1)) * T_NOISE_GYRO;
  for (int k = 0; k < 3; k++) obs[o++] = sens[S_ACC + k] + (K(2) * rnd(rs) - K(1)) * T_NOISE_ACC;
  real felt[2]; felt[0] = contact[0]; felt[1] = contact[1];  // what the foot switches say
#if T_BUILT
  {
    TP const real* C = tk + TK_IMU_TURN;
    for (int s3 = 0; s3 < 6; s3 += 3) {  // the balance sensor sits askew
      real v0 = obs[s3], v1 = obs[s3 + 1], v2 = obs[s3 + 2];
      for (int k = 0; k < 3; k++) obs[s3 + k] = C[k] * v0 + C[3 + k] * v1 + C[6 + k] * v2;
    }
    if (T_IMU_HOLD > K(0) && rnd(rs) < T_IMU_HOLD) for (int k = 0; k < 6; k++) obs[k] = tk[TK_IMU_LAST + k];
    for (int k = 0; k < 6; k++) tk[TK_IMU_LAST + k] = obs[k];
    for (int f = 0; f < 2; f++) {
      if (tk[TK_LATE] > K(0.5)) felt[f] = tk[TK_SEEN + f];
      if (T_SWITCH_WRONG > K(0) && rnd(rs) < T_SWITCH_WRONG) felt[f] = K(1) - felt[f];
      if (tk[TK_DEAD + f] > K(1.5)) felt[f] = K(1); else if (tk[TK_DEAD + f] > K(0.5)) felt[f] = K(0);
      if (!(T_TOUCH_GUESS && tk[TK_GUESS] > K(0.5))) tk[TK_SEEN + f] = contact[f];
    }
#if T_TOUCH_GUESS  // duck/env.py guess_touch: the network the robot itself runs
    if (tk[TK_GUESS] > K(0.5)) {
      for (int f = 0; f < 2; f++) {
        real x[46]; int e = 0;
        for (int j = 0; j < 2; j++) {
          int right = j == 0 ? f : 1 - f, s0 = right ? NU - 5 : 0;
          for (int i = 0; i < 5; i++) {
            real m1 = right && i < 3 ? K(-1) : K(1);
            real want = tk[TK_TARGETS + s0 + i];
            x[e + i] = R_MIN(R_MAX(T_TOUCH_GAIN * (want - jq[s0 + i]), K(-1)), K(1)) * m1 * K(5);
            x[e + 5 + i] = jang[s0 + i] * m1; x[e + 10 + i] = jvel[s0 + i] * m1 * K(0.1);
            x[e + 15 + i] = (want - jang[s0 + i]) * m1 * K(5);
          }
          e += 20;
        }
        for (int k = 0; k < 3; k++) {
          real way = f ? (k == 1 ? K(-1) : K(1)) : K(1);
          x[40 + k] = obs[k] * (f ? -way : K(1)) * K(0.3); x[43 + k] = obs[3 + k] * way * K(0.1);
        }
        real odds = t_touch_b1[0];
        for (int h = 0; h < T_TOUCH_HIDDEN; h++) {
          real a = t_touch_b0[h];
          for (int i = 0; i < 46; i++) a += (x[i] - t_touch_mean[i]) / t_touch_std[i] * t_touch_w0[i * T_TOUCH_HIDDEN + h];
          odds += tanh(a) * t_touch_w1[h];
        }
        real down = odds + tk[TK_GUESS + 1] > K(0) ? K(1) : K(0);
        felt[f] = tk[TK_LATE] > K(0.5) ? tk[TK_SEEN + f] : down;
        tk[TK_SEEN + f] = down;
        if (T_SWITCH_WRONG > K(0) && rnd(rs) < T_SWITCH_WRONG) felt[f] = K(1) - felt[f];
      }
    }
#endif
  }
#endif
  for (int k = 0; k < 7; k++) obs[o++] = tk[TK_COMMAND + k];
  real told[NU], turns[NU];  // the joints' angles and speeds as they are read
  for (int a = 0; a < NU; a++) { told[a] = jang[a]; turns[a] = jvel[a]; }
#if T_ENCODERS  // 12 bits a turn, up to a millisecond old; a speed is the difference of two readings (duck/env.py)
  for (int a = 0; a < NU; a++) {
    told[a] = floor((jang[a] - jvel[a] * K(0.001) * T_NOISE_LEVEL * rnd(rs)) / T_ENCODER + K(0.5)) * T_ENCODER;
    turns[a] = (told[a] - tk[TK_READ + a]) / T_CTRL_DT;
    tk[TK_READ + a] = told[a];
  }
#endif
  for (int a = 0; a < NU; a++) obs[o++] = told[a] + (K(2) * rnd(rs) - K(1)) * t_qpos_noise[a] - t_default[a];
  for (int a = 0; a < NU; a++) obs[o++] = (turns[a] + (K(2) * rnd(rs) - K(1)) * T_NOISE_JOINT_VEL) * T_DOF_VEL_SCALE;
  for (int a = 0; a < NU; a++) obs[o++] = tk[TK_LAST_ACT + a];
  for (int a = 0; a < NU; a++) obs[o++] = tk[TK_LAST2 + a];
  for (int a = 0; a < NU; a++) obs[o++] = tk[TK_LAST3 + a];
  for (int a = 0; a < NU; a++) obs[o++] = tk[TK_TARGETS + a];
  obs[o++] = felt[0]; obs[o++] = felt[1];
#if T_STILL_BEAT  // no beat while it is asked to stand still
  {
    real go = tk[TK_COMMAND] * tk[TK_COMMAND] + tk[TK_COMMAND + 1] * tk[TK_COMMAND + 1] + tk[TK_COMMAND + 2] * tk[TK_COMMAND + 2] > K(1e-4) ? K(1) : K(0);
    obs[o++] = go * phase[0]; obs[o++] = go * phase[1];
  }
#else
  obs[o++] = phase[0]; obs[o++] = phase[1];
#endif
#if T_BALANCE  // duck/env.py _sense_balance; obs[0..5] are the noisy gyro and accelerometer
  {
    TP real* b = tk + TK_BALANCE;
    real g0 = obs[0], g1 = obs[1], g2 = obs[2], a0 = obs[3], a1 = obs[4], a2 = obs[5];
    real u0 = b[0] + T_CTRL_DT * (b[1] * g2 - b[2] * g1);
    real u1 = b[1] + T_CTRL_DT * (b[2] * g0 - b[0] * g2);
    real u2 = b[2] + T_CTRL_DT * (b[0] * g1 - b[1] * g0);
    real an = R_SQRT(a0 * a0 + a1 * a1 + a2 * a2);
    real k = T_BALANCE_RATE * R_MIN(R_MAX(K(1) - R_ABS(an - K(9.81)) / K(3), K(0)), K(1));
    an = R_MAX(an, K(1e-3));
    u0 += k * (a0 / an - u0); u1 += k * (a1 / an - u1); u2 += k * (a2 / an - u2);
    real un = R_SQRT(u0 * u0 + u1 * u1 + u2 * u2);
    b[0] = u0 / un; b[1] = u1 / un; b[2] = u2 / un;
    real nd = felt[0] + felt[1], nz[3], f[3];
    for (int i = 0; i < 3; i++) nz[i] = (K(2) * rnd(rs) - K(1)) * T_NOISE_ODO;
    if (nd > K(0)) {
      for (int i = 0; i < 3; i++) f[i] = (sens[S_LFOOT_VEL + i] * felt[0] + sens[S_RFOOT_VEL + i] * felt[1]) / nd;
      real qw = sens[S_QUAT], qx = sens[S_QUAT + 1], qy = sens[S_QUAT + 2], qz = sens[S_QUAT + 3];
      real t0 = K(2) * (qy * f[2] - qz * f[1]), t1 = K(2) * (qz * f[0] - qx * f[2]), t2 = K(2) * (qx * f[1] - qy * f[0]);
      real r0 = f[0] - qw * t0 + (qy * t2 - qz * t1), r1 = f[1] - qw * t1 + (qz * t0 - qx * t2), r2 = f[2] - qw * t2 + (qx * t1 - qy * t0);
      b[3] += T_BALANCE_GAIN * (sens[S_LINVEL] - r0 + nz[0] - b[3]);
      b[4] += T_BALANCE_GAIN * (sens[S_LINVEL + 1] - r1 + nz[1] - b[4]);
      b[5] += T_BALANCE_GAIN * (sens[S_LINVEL + 2] - r2 + nz[2] - b[5]);
    } else {
      b[3] *= K(0.98); b[4] *= K(0.98); b[5] *= K(0.98);
    }
    for (int i = 3; i < 6; i++) b[i] = R_MIN(R_MAX(b[i], K(-2)), K(2));
    for (int i = 0; i < 6; i++) obs[o++] = b[i];
  }
#endif
#if T_PAST > 0  // the memory: gyro, joint angles, motor targets and switches of the last steps, newest first
  {
    TP real* p = tk + TK_PAST;
    for (int i = 0; i < T_PAST * T_NFRAME; i++) obs[o++] = p[i];
    for (int i = T_PAST * T_NFRAME - 1; i >= T_NFRAME; i--) p[i] = p[i - T_NFRAME];
    for (int k = 0; k < 3; k++) p[k] = obs[k];
    for (int a = 0; a < NU; a++) { p[3 + a] = obs[13 + a]; p[3 + NU + a] = obs[13 + 5 * NU + a]; }
    p[3 + 2 * NU] = felt[0]; p[4 + 2 * NU] = felt[1];
  }
#endif
  // privileged part
#if T_NCARD > 0  // how this robot was built (duck/env.py robot_card): it does not change, so it is that of the first observation
  for (int k = 0; k < T_NCARD; k++) obs[o++] = first[NQ + 2 * NV + T_NOBS_STATE + k];
#endif
  for (int k = 0; k < 3; k++) obs[o++] = sens[S_GYRO + k];
  for (int k = 0; k < 3; k++) obs[o++] = sens[S_ACC + k];
  {  // gravity in the imu frame: R(quat)' [0, 0, -1]
    real qw = sens[S_QUAT], qx = sens[S_QUAT + 1], qy = sens[S_QUAT + 2], qz = sens[S_QUAT + 3];
    obs[o++] = -K(2) * (qx * qz - qw * qy);
    obs[o++] = -K(2) * (qy * qz + qw * qx);
    obs[o++] = -(K(1) - K(2) * (qx * qx + qy * qy));
  }
  for (int k = 0; k < 3; k++) obs[o++] = sens[S_LINVEL + k];
  for (int k = 0; k < 3; k++) obs[o++] = sens[S_GANGVEL + k];
  for (int a = 0; a < NU; a++) obs[o++] = jang[a] - t_default[a];
  for (int a = 0; a < NU; a++) obs[o++] = jvel[a];
  obs[o++] = w.qpos[2];
  for (int a = 0; a < NU; a++) obs[o++] = sens[S_FRC + a];
  obs[o++] = contact[0]; obs[o++] = contact[1];
  for (int k = 0; k < 3; k++) obs[o++] = sens[S_LFOOT_VEL + k];
  for (int k = 0; k < 3; k++) obs[o++] = sens[S_RFOOT_VEL + k];
  obs[o++] = tk[TK_AIR]; obs[o++] = tk[TK_AIR + 1];
  for (int k = 0; k < T_REFDIM; k++) obs[o++] = ref[k];
  obs[o++] = tk[TK_IMIT];
  obs[o++] = phase[0]; obs[o++] = phase[1];
#if T_SERVO_OBS
  for (int a = 0; a < NU; a++) obs[o++] = (w.srv_temp[a] - K(25)) / K(50);
  obs[o++] = w.srv_v / K(7.4);
#endif

  // termination: fell over, or the state blew up
  int done = sens[S_UPVEC + 2] < K(0);
  for (int i = 0; i < NQ; i++) done = done || !(w.qpos[i] == w.qpos[i]);
  for (int i = 0; i < NV; i++) done = done || !(w.qvel[i] == w.qvel[i]);

  // rewards (unscaled terms, then scaled; the command is the one before any resample)
  TP real* cmd = tk + TK_COMMAND;
  real cmd_norm = R_SQRT(cmd[0] * cmd[0] + cmd[1] * cmd[1] + cmd[2] * cmd[2]);
  real ex = (cmd[0] - sens[S_LINVEL]) * (cmd[0] - sens[S_LINVEL]);
  real ey = R_MAX(R_ABS(sens[S_LINVEL + 1] - cmd[1]) - K(0.1), K(0));
  real r_lin = exp(-(ex + ey * ey) / T_TRACKING_SIGMA);
  real ez = cmd[2] - sens[S_GYRO + 2];
  real r_ang = exp(-(ez * ez) / T_TRACKING_SIGMA);
#if T_TRACK_FILTERED
  {  // speed and turning judged by their running means, no dead band: half the mark for being close, half for nearing
    tk[TK_VMEAN] += T_TRACK_RATE * (sens[S_LINVEL] - tk[TK_VMEAN]);
    tk[TK_VMEAN + 1] += T_TRACK_RATE * (sens[S_LINVEL + 1] - tk[TK_VMEAN + 1]);
    tk[TK_VMEAN + 2] += T_TRACK_RATE * (sens[S_GYRO + 2] - tk[TK_VMEAN + 2]);
    real dx = cmd[0] - tk[TK_VMEAN], dy = cmd[1] - tk[TK_VMEAN + 1], dw = cmd[2] - tk[TK_VMEAN + 2];
    real el = dx * dx + dy * dy, ew = dw * dw;
    r_lin = K(0.5) * exp(-el / T_TRACK_S0) + K(0.5) * exp(-el / T_TRACK_S1);
    r_ang = K(0.5) * exp(-ew / T_TRACK_W0) + K(0.5) * exp(-ew / T_TRACK_W1);
  }
#endif
  real r_torque = K(0), r_rate = K(0), still = K(0);
  for (int a = 0; a < NU; a++) {
    r_torque += sens[S_FRC + a] * sens[S_FRC + a];
    real da = action[a] - tk[TK_LAST_ACT + a];
    r_rate += da * da;
    if (!T_STILL_LEGS || a < 5 || a >= NU - 5) still += R_ABS(jq[a] - t_stand[a]) + R_ABS(jvel[a]);  // t_stand: the default pose, or a taller one (stand_crouch)
  }
  real r_still = cmd_norm < K(0.01) ? still : K(0);
  real r_imit = K(0);
  {
    // reference frame: joint positions 0:16, joint velocities 16:32, foot contacts 32:34,
    // base linear velocity 34:37, base angular velocity 37:40; legs are joints 0:5 and 11:16
    real gx = w.qvel[0], gy = w.qvel[1];
#if T_IMITATE_OWN  // ahead and left of the robot, not the room's x and y (EnvConfig.imitate_own_frame)
    {
      real qw = w.qpos[3], qx = w.qpos[4], qy = w.qpos[5], qz = w.qpos[6];
      real yaw = T_ATAN2(K(2) * (qw * qz + qx * qy), K(1) - K(2) * (qy * qy + qz * qz)), cy = R_COS(yaw), sy = R_SIN(yaw);
      gx = cy * w.qvel[0] + sy * w.qvel[1]; gy = cy * w.qvel[1] - sy * w.qvel[0];
    }
#endif
    real lx = gx - ref[34], ly = gy - ref[35], lz = w.qvel[2] - ref[36];
    real ax = w.qvel[3] - ref[37], ay = w.qvel[4] - ref[38], az = w.qvel[5] - ref[39];
    real jp = K(0), jv = K(0);
    for (int i = 0; i < 5; i++) {
      real d0 = jq[i] - ref[i], d1 = jq[NU - 5 + i] - ref[11 + i];
      jp += d0 * d0 + d1 * d1;
      real v0 = jvel[i] - ref[16 + i], v1 = jvel[NU - 5 + i] - ref[27 + i];
      jv += v0 * v0 + v1 * v1;
    }
    real cmatch = ((contact[0] > K(0.5)) == (ref[32] > K(0.5)) ? K(1) : K(0)) + ((contact[1] > K(0.5)) == (ref[33] > K(0.5)) ? K(1) : K(0));
    r_imit = exp(-K(8) * (lx * lx + ly * ly)) + exp(-K(8) * lz * lz) + K(0.5) * exp(-K(2) * (ax * ax + ay * ay)) +
             K(0.5) * exp(-K(2) * az * az) - K(15) * jp - K(1e-3) * jv + cmatch;
    if (!(cmd_norm > K(0.01))) r_imit = K(0);
  }
  misc[3] = finite_or_zero(r_lin) * T_SCALE_LIN;
  misc[4] = finite_or_zero(r_ang) * T_SCALE_ANG;
  misc[5] = finite_or_zero(r_torque) * T_SCALE_TORQUE;
  misc[6] = finite_or_zero(r_rate) * T_SCALE_RATE;
  misc[7] = T_SCALE_ALIVE;
  misc[8] = finite_or_zero(r_imit) * T_SCALE_IMIT;
  misc[9] = finite_or_zero(r_still) * T_SCALE_STILL;
  // the servos: watts of winding heat over this control step, kelvin above the warning temperature
  real r_heat = K(0), r_hot = K(0);
#ifdef SERVO
  r_heat = w.srv_heat / T_CTRL_DT;
  for (int a = 0; a < NU; a++) r_hot += R_MAX(w.srv_temp[a] - T_SERVO_HOT, K(0));
#endif
  misc[10] = finite_or_zero(r_heat) * T_SCALE_SERVO_HEAT;
  misc[11] = finite_or_zero(r_hot) * T_SCALE_SERVO_HOT;
  // terms upstream's task does not have (duck/env.py _home_rewards), each off unless its scale is set
  real r_home = K(0);
  for (int f = 0; f < 2; f++) {
    int sv = f == 0 ? S_LFOOT_VEL : S_RFOOT_VEL;
    real vx = sens[sv], vy = sens[sv + 1];
    if (contact[f] > K(0.5)) {
      real was = R_MIN(tk[TK_FVZ + f], K(0));
      if (tk[TK_LAST_CONTACT + f] < K(0.5)) r_home += T_SCALE_IMPACT * R_MIN(was * was, K(0.5));
      r_home += T_SCALE_SLIP * R_MIN(vx * vx + vy * vy, K(1));
    }
    tk[TK_FVZ + f] = sens[sv + 2];
  }
  r_home += T_SCALE_SHAKE * R_MIN(sens[S_GYRO] * sens[S_GYRO] + sens[S_GYRO + 1] * sens[S_GYRO + 1], K(10));
  {
    real power = K(0), jerk = K(0);
    for (int a = 0; a < NU; a++) {
      if (a < 5 || a >= NU - 5) {
        real wind = sens[S_FRC + a] - t_damping[a] * jvel[a];
        power += wind * wind;
      }
      real dd = action[a] - K(2) * tk[TK_LAST_ACT + a] + tk[TK_LAST2 + a];
      jerk += dd * dd;
    }
    r_home += T_SCALE_POWER * (cmd_norm < K(0.01) ? T_POWER_STANDING : K(1)) * power + T_SCALE_JERK * jerk;
  }
#if T_ANSWER  // the share of what was asked that is delivered (running means, so needs T_TRACK_FILTERED)
  {
    real ask = cmd[0] * cmd[0] + cmd[1] * cmd[1], turn = cmd[2] * cmd[2], walk = K(1), spin = K(1);
#if T_ANSWER_ASKED  // how far off it is, as a share of what was asked
    if (ask > K(1e-4)) {
      real dx = tk[TK_VMEAN] - cmd[0], dy = tk[TK_VMEAN + 1] - cmd[1];
      walk = R_MAX(K(1) - R_SQRT((dx * dx + dy * dy) / ask), K(-1));
    }
    if (turn > K(2.5e-3)) spin = R_MAX(K(1) - R_ABS(tk[TK_VMEAN + 2] - cmd[2]) / R_SQRT(turn), K(-1));
#else
    if (ask > K(1e-4)) walk = R_MIN(R_MAX((tk[TK_VMEAN] * cmd[0] + tk[TK_VMEAN + 1] * cmd[1]) / ask, K(-1)), K(1));
    if (turn > K(2.5e-3)) spin = R_MIN(R_MAX(tk[TK_VMEAN + 2] * cmd[2] / turn, K(-1)), K(1));
#endif
#if T_ANSWER_ASKED
    if (ask > K(1e-4) && !(turn > K(2.5e-3))) spin = walk;
    if (turn > K(2.5e-3) && !(ask > K(1e-4))) walk = spin;
#endif
    r_home += T_SCALE_ANSWER * K(0.5) * (walk + spin);
  }
#endif
#if T_CLEARANCE
  if (cmd_norm > K(0.01)) {  // while the reference gait has a foot in the air: how far the lowest point of its sole is up
    real lift = K(0);
    for (int f = 0; f < 2; f++) {
      // (the feet's "upvector" sensors are the foot's forward axis: its height is the sine of the sole's pitch)
      real tilt = R_ABS(sens[(f == 0 ? S_LFOOT_UP : S_RFOOT_UP) + 2]);
      real low = sens[(f == 0 ? S_LFOOT_POS : S_RFOOT_POS) + 2] - T_FOOT_Z0 - T_SOLE_HALF * tilt;
      if (ref[32 + f] < K(0.5)) lift += R_MIN(R_MAX(low / T_CLEARANCE_TARGET, K(0)), K(1));
    }
    r_home += T_SCALE_CLEARANCE * lift;
  }
#endif
#if T_HEAT
  {
    real hottest = K(-1e30);
#if defined(SERVO) && !T_HEAT_BY_TORQUE
    // with the servo model in the step the windings have temperatures: the hottest leg servo's rise above 25 C
    // as a share of the rise to its 70 C cut-out, instead of the running mean of torque squared
    for (int a = 0; a < NU; a++)
      if (a < 5 || a >= NU - 5) hottest = R_MAX(hottest, (w.srv_temp[a] - K(25)) / K(45));
    r_home += T_SCALE_HEAT * hottest;
#else
    for (int a = 0; a < NU; a++) {
      real winding = sens[S_FRC + a] - t_damping[a] * jvel[a];  // what the motor itself makes
      tk[TK_HEAT + a] += (T_CTRL_DT / T_HEAT_TAU) * (winding * winding - tk[TK_HEAT + a]);
      if (a < 5 || a >= NU - 5) hottest = R_MAX(hottest, tk[TK_HEAT + a]);
    }
    r_home += T_SCALE_HEAT * hottest / (T_HEAT_SUSTAINABLE * T_HEAT_SUSTAINABLE);
#endif
  }
#endif
  real total = (misc[3] + misc[4] + misc[5] + misc[6] + misc[7] + misc[8] + misc[9] + misc[10] + misc[11] + finite_or_zero(r_home)) * T_CTRL_DT;
  misc[0] = R_MIN(R_MAX(total, T_REWARD_FLOOR * T_CTRL_DT), K(10000));

  // bookkeeping
  tk[TK_CMD_STEP] += K(1);
  tk[TK_PUSH_STEP] += K(1);
  for (int a = 0; a < NU; a++) {
    tk[TK_LAST3 + a] = tk[TK_LAST2 + a];
    tk[TK_LAST2 + a] = tk[TK_LAST_ACT + a];
    tk[TK_LAST_ACT + a] = action[a];
  }
  int resample = tk[TK_CMD_STEP] > K(T_RESAMPLE_STEPS);
  if (resample) sample_command(rs, pool, cmd);
#if T_HEAD_RESAMPLE
  if (rnd(rs) < T_HEAD_RESAMPLE_P) sample_head(rs, pool, cmd);  // a new head pose, independent of the walk command
#endif
  if (done || resample) tk[TK_CMD_STEP] = K(0);
  for (int f = 0; f < 2; f++) {
    if (contact[f] > K(0.5)) { tk[TK_AIR + f] = K(0); tk[TK_SWING + f] = K(0); }
    tk[TK_LAST_CONTACT + f] = contact[f];
  }

  // brax EpisodeWrapper
  tk[TK_EP_STEPS] += K(1);
  int timeout = tk[TK_EP_STEPS] >= K(T_EPISODE_LENGTH);
  int truncation = timeout && !done;
  done = done || timeout;

  // mujoco_playground BraxAutoResetWrapper: back to this environment's first state and observation
  if (done) {
    for (int i = 0; i < NQ; i++) w.qpos[i] = first[i];
    for (int i = 0; i < NV; i++) { w.qvel[i] = first[NQ + i]; w.warm[i] = first[NQ + NV + i]; }
    for (int i = 0; i < T_NOBS_PRIV; i++) obs[i] = first[NQ + 2 * NV + i];
#if T_RANDOM_PHASE  // back to the point of the stride this environment's first observation shows
    tk[TK_IMIT] = first[NQ + 2 * NV + T_NOBS_PRIV - T_SERVO_OBS * (NU + 1) - 3];
#endif
    for (int i = 0; i < 3; i++) tk[TK_VMEAN + i] = K(0);
    tk[TK_FVZ] = K(0); tk[TK_FVZ + 1] = K(0);
#if T_TALL_SHOVE  // one that begins standing tall (its knee well short of the crouch) is pushed within half a second
    if (first[act_qposadr[3]] < K(0.5) * (t_default[3] + t_stand[3]) && !(T_PUSH_CALM && tk[T_BUILT ? TK_CALM : 0] > K(0.5))) tk[TK_PUSH_STEP] = tk[TK_PUSH_INTERVAL] - K(3 + (int)(rnd(rs) * K(22)));
#endif
#if T_BALANCE
    for (int i = 0; i < 6; i++) tk[TK_BALANCE + i] = first[NQ + 2 * NV + T_NOBS_NOW - 6 + i];
#endif
#if T_BUILT
    {
      DEVP const real* fo = first + NQ + 2 * NV;  // the first observation
      for (int k = 0; k < 6; k++) tk[TK_IMU_LAST + k] = fo[k];
      for (int f = 0; f < 2; f++) tk[TK_SEEN + f] = fo[T_NOBS_STATE + T_NCARD + 15 + 2 * NU + 1 + NU + f];
      tk[TK_LEAN] = K(0);
      for (int a = 0; a < NU; a++) tk[TK_READ + a] = fo[13 + a] + t_default[a];
      for (int a = 0; a < NU; a++) tk[TK_AIM + a] = T_TALL_START ? first[act_qposadr[a]] : t_default[a];
      for (int i = 0; i < T_PAST * T_NFRAME; i++) tk[TK_PAST + i] = fo[T_NOBS_NOW + i];
    }
#endif
#ifdef SERVO
    // the battery and the windings as they were when this environment's episodes began; no load on the gears
    w.srv_v = servo0[0]; w.srv_soc0 = servo0[1]; w.srv_joules = servo0[2]; w.srv_heat = servo0[3];
    for (int a = 0; a < NU; a++) { w.srv_temp[a] = servo0[4 + a]; w.srv_gear[a] = servo0[4 + NU + a]; }
#endif
#if T_CLEAN_RESET
    // EnvConfig.clean_reset: the task's memory starts afresh too, as for a robot that is picked up and
    // restarted: no previous actions, motors aimed at the default pose, no delayed actions, feet timers at zero
    for (int a = 0; a < NU; a++) {
      tk[TK_LAST_ACT + a] = K(0); tk[TK_LAST2 + a] = K(0); tk[TK_LAST3 + a] = K(0);
      tk[TK_TARGETS + a] = T_TALL_START ? first[act_qposadr[a]] : t_default[a];
    }
    for (int i = 0; i < T_HIST * NU; i++) tk[TK_HIST + i] = K(0);
    for (int f = 0; f < 2; f++) { tk[TK_AIR + f] = K(0); tk[TK_LAST_CONTACT + f] = K(0); tk[TK_SWING + f] = K(0); }
#endif
  }
  tk[TK_PREV_DONE] = done ? K(1) : K(0);
  misc[1] = done ? K(1) : K(0);
  misc[2] = truncation ? K(1) : K(0);
}
