// Copyright 2025 DeepMind Technologies Limited
// Copyright 2025 Antoine Pirrone - Steve Nguyen
//
// Upstream portions licensed under the Apache License, Version 2.0.
// See NOTICE.md and hardware/cad/upstream/LICENSE.
//
// Modified for Quark. Open Duck Playground's joystick observations and
// action handling run in JavaScript through the Quark task port.

// Quark's body in the browser: the Open Duck Mini in MuJoCo (WebAssembly), kept upright at 50 Hz by the
// walking policy of the selected generation. A port of duck/env.py (the observation, the
// action handling, the gait phase) and of quark/body.py (the head driven from the command
// under a speed and acceleration limit, head poses held clear of the trunk, the gaze table), with
// nothing random in it: the nominal robot, no sensor noise, and no control lag but the steady one of robot.json "servo".
//
// Everything that belongs to a generation (sizes, limits, the gait's period, what the policy sees) comes
// from robot.json; nothing here is a constant of one policy.

import { Riser, feelUp } from "./getup.js";
import { Kicker } from "./kick.js";
import { Legs } from "./legs.js";
import { Pace } from "./pace.js";
import { Keeper } from "./steer.js";
import { Rest } from "./rest.js";
import { Touch } from "./touch.js";

const WALL = { soft: 0.08, grip: 0.4 }; // how walls and furniture meet a robot that falls against them: time constant (s), friction

const NOD = { share: 0.5, fades: 0.4 }; // rad/s of the trunk for each rad/s at which its program lately sent the quickest head joint; s in which that dies away
const HEAD0 = 5; // actuators 5..8: neck pitch, head pitch, head yaw, head roll

function unpackInt16(b64) {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Int16Array(u.buffer);
}

export class Body {
  /**
   * @param {object} o
   * @param {any} o.mujoco   the loaded @mujoco/mujoco module
   * @param {object} o.info  robot.json (its xml has {{FLOOR}}, {{PLACE}}, {{BALL}} markers)
   * @param {(obs: Float32Array) => Float32Array} o.policy
   * @param {(obs: Float32Array) => Float32Array} [o.getup]   the getting-up policy, for a robot that has one; it may come later (learnToGetUp)
   */
  constructor({ mujoco, info, policy, getup }) {
    this.mj = mujoco;
    this.info = info;
    this.xml = info.xml;
    this.neck = new Neck(info);
    this.policy = policy;
    this.legs = info.legs ? new Legs(info.legs, policy) : null; // where one network does not do everything well
    this.nu = info.nu;
    this.dt = info.ctrl_dt;
    this.model = null;
    this.data = null;
    this.t = 0;
    this.falls = 0;
    this.downUntil = -1;
    this.downSeconds = 1.6; // a fallen robot lies there this long before it is stood up again
    this.edge = null; // where the floor ends, and what the legs may do there (optional house callback)
    this.softness = () => 0; // of what lies on the floor at (x, y), a rug: its contact time constant (s), 0 for the bare floor
    this.bumps = true; // a fallen robot is stopped by walls and furniture
    this.lift = () => 0; // height of the floor under (x, y): a rug's thickness
    this.clearSpot = (x, y) => [x, y]; // nearest spot with nothing under the feet
    const nu = this.nu;
    this.command = new Float64Array(7);
    this.lastAct = new Float64Array(nu);
    this.lastLastAct = new Float64Array(nu);
    this.lastLastLastAct = new Float64Array(nu);
    this.motorTargets = Float64Array.from(info.home_ctrl);
    this.aim = Float64Array.from(info.home_ctrl); // where each servo aims at this moment, and what it was last told: from generation 20 its aim does not jump (_physics)
    this.order = Float64Array.from(info.home_ctrl);
    this.lag = info.servo ? info.servo.lag : 0; // control steps from feeling to the servos' obeying
    this.queue = Array.from({ length: this.lag }, () => new Float64Array(nu)); // the actions still on their way, the newest first
    this.touch = info.touch ? new Touch(info.touch) : null; // no switches in its soles: it guesses which foot is down
    this.contact = [0, 0];
    this.headVel = new Float64Array(4);
    this.phaseI = 0;
    this.phase = [0, 0];
    this.balance = [0, 0, 1, 0, 0, 0]; // which way is up and how fast the trunk is moving, in its own frame
    const size = info.obs.reduce((n, [, k]) => n + k, 0);
    if (size !== info.obs_size) throw new Error("robot.json's list of what the policy sees does not add up");
    this.obs = new Float32Array(size);
    // what sits between the mind and the legs, for legs that have it: a speed keeper before the policy, standing at ease after it
    const at = this.at = seenAt(info);
    this.pace = info.pace ? new (info.decider && info.decider.steer > 0.5 ? Keeper : Pace)(info.pace, info.cmd_lo, info.cmd_hi, this.dt, [at.balance + 3, at.balance + 4, at.gyro + 2]) : null;
    this.rest = info.rest ? new Rest(info.rest, info.home_ctrl, info.action_scale, this.dt, at) : null;
    this.riser = null;
    if (getup) this.learnToGetUp(getup);
    this.finger = null; // somebody pokes it
    this.kicker = info.swings ? new Kicker(info.swings, this.dt) : null; // from generation 19: a real kick; while its phase is not "" it has the body, and what step() is told is ignored
    this.helps = 0; // times it did not get up by itself
    this.asked = [0, 0, 0]; // ahead, sideways, turning, as asked (this.command holds what the legs are told)
    this.action = new Float64Array(nu);
    this.hasBall = false;
  }

  /** From now on it gets up by itself when it has fallen. */
  learnToGetUp(run) {
    if (this.info.getup) this.riser = new Riser(this.info.getup, run, this.info.home_ctrl, this.dt);
  }

  /** From now on its whole body takes part in what it means to say, and it can dance. Optional choreography is injected by the full Playground. */
  learnTheShow(show, Show) {
    const { info, model: m } = this, was = this.rest;
    if (!was) return;
    const top = Array.from(m.actuator_ctrlrange);
    this.rest = new Show(info.rest, info.home_ctrl, info.action_scale, this.dt, this.at, {
      show, neck: this.neck, waits: this.lag,
      // its servos let themselves be told no knee beyond 90 degrees: only while a piece runs, a little further
      knees: (deep) => [3, 12].forEach((k) => (m.actuator_ctrlrange[2 * k + 1] = deep ? Math.max((100 * Math.PI) / 180, top[2 * k + 1]) : top[2 * k + 1])),
    });
    for (const k of ["calm", "t", "on", "start", "sole", "settled", "lean", "quick", "wait", "told", "off", "err"]) this.rest[k] = was[k]; // (it may be standing at ease just now)
  }

  /** Compile the scene for a place. `place`: { grip, soft, floorXml, worldXml, ball: bool } */
  load(place) {
    const { mj, info } = this;
    if (this.data) this.data.delete();
    if (this.model) this.model.delete();
    // boxes round the trunk, the head and the thighs that meet the floor and nothing else, so that a fallen robot lies
    // on it; upright they touch nothing, using the same collision rules as in the evaluations
    let xml = this.xml.replace(/(<geom name="floor"[^>]*conaffinity=)"0"/, '$1"4"');
    for (const [name, at, half] of info.hull || []) {
      xml = xml.replace(new RegExp(`<body name="${name}"[^>]*>`), (tag) => `${tag}<geom type="box" pos="${at.join(" ")}" size="${half.join(" ")}" contype="4" conaffinity="0" mass="0"/>`);
    }
    xml = xml
      .replace("{{FLOOR}}", `friction="${place.grip}" solref="${place.soft} 1"`)
      .replace("{{PLACE}}", place.floorXml || "")
      .replace("{{BALL}}", place.worldXml || "");
    const m = (this.model = mj.MjModel.from_xml_string(xml));
    this.data = new mj.MjData(m);
    this.hasBall = m.nq > info.nq;
    if (m.nu !== info.nu || m.nq < info.nq || m.nsensordata !== info.nsensordata) throw new Error("the model does not match robot.json");
    // Constants MuJoCo derives from mass when it compiles a model. The examinations write the parts-list
    // masses into a model that is already compiled, so theirs are still the CAD robot's; the contact and
    // joint-limit solver reads two of them on every step. Carried over so this is the same physics.
    for (const [name, values] of Object.entries(info.stale)) {
      const view = m[name];
      if (!view) continue;
      for (let i = 0; i < values.length; i++) view[i] = values[i];
    }
    // a ball that rolls straight: the simulator's own rolling resistance bends its way and is off; what it loses, _physics takes
    if (this.hasBall && info.straight_ball) m.geom_condim[mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM.value, "ball")] = 3;
    this.t = 0;
    this.falls = 0;
    this.downUntil = -1;
    // the pieces round its parts: what it lies on, and rolls over, when it has fallen
    this.pieces = info.getup ? info.getup.pieces.map((name) => mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM.value, name)) : [];
    this.soft = place.soft;
    this.solid = []; // walls and furniture
    for (let g = 0; g < m.ngeom; g++) if (m.geom_contype[g] & 10) this.solid.push([g, m.geom_priority[g], m.geom_solref[2 * g], m.geom_friction[3 * g]]);
    this._bumping = null;
    this._onFloor(false);
  }

  /** Going over, and on the floor, its shell meets walls and furniture as well (on its feet it finds its way past them). */
  _onFloor(yes) {
    if (yes === this._bumping) return;
    this._bumping = yes;
    const m = this.model, meets = yes && this.bumps ? 11 : 1; // 1: the floor and the ball, 2: walls and furniture, 8: table tops and seats
    for (const g of this.pieces) {
      m.geom_conaffinity[g] = meets;
      m.body_conaffinity[m.geom_bodyid[g]] = meets; // MuJoCo passes over whole bodies by these
    }
    // Its shell may be some centimetres inside a wall when this begins. As stiff as the floor, a wall would then throw it across
    // the room; these push it out slowly. (At other times the ball's own numbers count, whose priority is the higher one.)
    for (const [g, priority, soft, grip] of this.solid) {
      m.geom_priority[g] = meets === 11 ? 3 : priority;
      m.geom_solref[2 * g] = meets === 11 ? WALL.soft : soft;
      m.geom_friction[3 * g] = meets === 11 ? WALL.grip : grip;
    }
  }

  // ---------------------------------------------------------------- pose

  yaw() {
    const q = this.data.qpos;
    const w = q[3], x = q[4], y = q[5], z = q[6];
    return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
  }

  /** Stand the duck at (x, y) facing yaw, at rest, with the controller's memory cleared. */
  place(x, y, yaw) {
    const { mj, model: m, data: d, info } = this;
    [x, y] = this.clearSpot(x, y);
    // a ball keeps its place and its motion
    const ball = this.hasBall ? [Array.from(d.qpos.subarray(info.nq, info.nq + 7)), Array.from(d.qvel.subarray(info.nv, info.nv + 6))] : null;
    const fresh = this.t === 0 && ball && ball[0].every((v) => v === 0);
    this.finger = null;
    mj.mj_resetData(m, d);
    const q = d.qpos;
    for (let i = 0; i < info.nq; i++) q[i] = info.home_qpos[i];
    q[0] = x;
    q[1] = y;
    q[2] += this.lift(x, y);
    q[3] = Math.cos(yaw / 2);
    q[4] = 0;
    q[5] = 0;
    q[6] = Math.sin(yaw / 2);
    if (ball && !fresh) {
      for (let i = 0; i < 7; i++) q[info.nq + i] = ball[0][i];
      for (let i = 0; i < 6; i++) d.qvel[info.nv + i] = ball[1][i];
    }
    this.lastAct.fill(0);
    this.lastLastAct.fill(0);
    this.lastLastLastAct.fill(0);
    this.motorTargets.set(info.home_ctrl);
    this._still();
    this.headVel.fill(0);
    this.phaseI = 0;
    this.phase = [0, 0];
    this.balance = [0, 0, 1, 0, 0, 0];
    if (this.legs) this.legs.reset();
    if (this.pace) this.pace.reset();
    if (this.rest) this.rest.reset();
    if (this.riser) this.riser.reset();
    if (this.kicker && this.kicker.phase) this.kicker.stop(this, "called off");
    this._onFloor(false);
    for (let i = 0; i < this.nu; i++) d.ctrl[i] = this.motorTargets[i];
    if (info.soles) {
      // from generation 20: set down with its soles on the floor (the standing pose has them a little inside), and a look at itself before the first step
      q[2] += info.soles;
      this.command.fill(0);
      this._physics(info.home_ctrl);
    } else {
      mj.mj_forward(m, d); // sensors for the first observation; its acceleration warm-starts the first step
      for (let i = 0; i < m.nv; i++) d.qacc_warmstart[i] = d.qacc[i];
      this._feel(info.home_ctrl);
    }
    this._observe();
  }

  /** The fourteen joint angles in actuator order (gear slack included), as they are sent to watchers. */
  joints() {
    const q = this.data.qpos, I = this.info, out = [];
    for (let i = 0; i < this.nu; i++) out.push(q[I.actuator_qpos_adr[i]] + (I.backlash_qpos_adr[i] >= 0 ? q[I.backlash_qpos_adr[i]] : 0));
    return out;
  }

  gazeCommand(dir, yaw) {
    return this.neck.gazeCommand(dir, yaw);
  }

  /** What the body reports upward (quark/body.py BodyState). */
  state(fell = false) {
    const d = this.data, info = this.info;
    const q = d.qpos;
    const s = info.head_site;
    const R = d.site_xmat;
    return {
      t: this.t,
      pos: [q[0], q[1], q[2]],
      yaw: this.yaw(),
      vel: [d.qvel[0], d.qvel[1]],
      up: 1 - 2 * (q[4] * q[4] + q[5] * q[5]),
      fell,
      down: this.t < this.downUntil,
      headPos: [d.site_xpos[3 * s], d.site_xpos[3 * s + 1], d.site_xpos[3 * s + 2]],
      headDir: [R[9 * s], R[9 * s + 3], R[9 * s + 6]], // the site's x axis in the world
    };
  }

  // ---------------------------------------------------------------- observation (duck/env.py _get_obs, noise off)

  _observe() {
    const { info, data: d, obs, nu } = this;
    const sd = d.sensordata, q = d.qpos, v = d.qvel;
    let o = 0;
    const list = (x) => {
      for (let i = 0; i < x.length; i++) obs[o++] = x[i];
    };
    for (const [name, n] of info.obs) {
      const from = o;
      switch (name) {
        case "gyro": case "accelerometer": case "upvector": {
          const a = info.sensors[name][0];
          for (let i = 0; i < 3; i++) obs[o++] = sd[a + i];
          break;
        }
        case "command": list(this.command); break;
        case "joint_pos":
          for (let i = 0; i < nu; i++) {
            const b = info.backlash_qpos_adr[i];
            obs[o++] = q[info.actuator_qpos_adr[i]] + (b >= 0 ? q[b] : 0) - info.home_ctrl[i];
          }
          break;
        case "joint_vel": for (let i = 0; i < nu; i++) obs[o++] = v[info.actuator_dof_adr[i]] * info.dof_vel_scale; break;
        case "last_act": list(this.lastAct); break;
        case "last_last_act": list(this.lastLastAct); break;
        case "last_last_last_act": list(this.lastLastLastAct); break;
        case "motor_targets": list(this.motorTargets); break;
        case "contact": list(this.contact); break;
        case "phase": {
          // for some legs the beat stops while they are asked to stand (still_beat)
          const c = this.command, on = !info.still_beat || Math.hypot(c[0], c[1], c[2]) > 0.01;
          list(on ? this.phase : [0, 0]);
          break;
        }
        case "balance": list(this._senseBalance()); break;
        default: throw new Error(`the policy wants to see "${name}", which this page does not know`);
      }
      if (o - from !== n) throw new Error(`"${name}" should be ${n} numbers and is ${o - from}`);
    }
  }

  /**
   * Which way is up and how fast the trunk is moving, in its own frame, as the robot can work them out from what it
   * measures itself (duck/env.py _sense_balance, without its noise): the gyro turns "up" and the accelerometer pulls it
   * back; a foot on the floor stands still, so the trunk moves the way that foot seems to move backwards.
   */
  _senseBalance() {
    const { info, dt } = this, sd = this.data.sensordata, B = this.balance, { tau, gain } = info.balance;
    const read = (name, k = 3) => {
      const a = info.sensors[name][0], out = [];
      for (let i = 0; i < k; i++) out.push(sd[a + i]);
      return out;
    };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const gyro = read("gyro"), acc = read("accelerometer");
    let up = B.slice(0, 3), v = B.slice(3);
    const turned = cross(up, gyro);
    up = up.map((x, i) => x + dt * turned[i]);
    const g = Math.hypot(...acc), trust = Math.min(1, Math.max(0, 1 - Math.abs(g - 9.81) / 3));
    up = up.map((x, i) => x + (dt / tau) * trust * (acc[i] / Math.max(g, 1e-3) - x));
    const n = Math.hypot(...up);
    up = up.map((x) => x / n);
    const [w, ...q] = read("orientation", 4), down = this.contact, feet = down[0] + down[1];
    if (feet > 0) {
      const l = read("left_foot_global_linvel"), r = read("right_foot_global_linvel"), foot = l.map((x, i) => (x * down[0] + r[i] * down[1]) / feet);
      const t = cross(q, foot).map((x) => 2 * x), qt = cross(q, t), body = read("local_linvel");
      v = v.map((x, i) => x + gain * (body[i] - (foot[i] - w * t[i] + qt[i]) - x));
    } else v = v.map((x) => 0.98 * x);
    this.balance = [...up, ...v.map((x) => Math.min(2, Math.max(-2, x)))];
    return this.balance;
  }

  // ---------------------------------------------------------------- the servos and the physics

  /** Nothing is on its way to the servos any more, and they aim at the standing pose (duck/env.py clean_bookkeeping). */
  _still() {
    this.aim.set(this.info.home_ctrl);
    this.order.set(this.info.home_ctrl);
    for (const a of this.queue) a.fill(0);
  }

  /** 20 ms of physics with the servos told to go to `ctrl` (duck/env.py and quark/body.py _physics). */
  _physics(ctrl) {
    const { info, data: d, model: m, mj, nu, aim, order } = this, S = info.servo;
    if (this.finger) this._press();
    if (S && S.gears) this._gears(S.gears);
    if (S && (S.ramp || S.part)) {
      // the aim of a real servo moves to where it is told at its own speed
      const far = S.ramp ? S.ramp * info.sim_dt : Infinity;
      for (let k = 0; k < info.substeps; k++) {
        const to = k >= S.part ? ctrl : order, u = d.ctrl;
        for (let i = 0; i < nu; i++) u[i] = aim[i] += Math.min(far, Math.max(-far, to[i] - aim[i]));
        mj.mj_step(m, d);
      }
      order.set(ctrl);
    } else {
      const u = d.ctrl;
      for (let i = 0; i < nu; i++) u[i] = ctrl[i];
      for (let k = 0; k < info.substeps; k++) mj.mj_step(m, d);
    }
    this._feel(ctrl);
    if (info.straight_ball && this.hasBall) {
      // what a rolling ball loses of its speed, the same whichever way it goes (the simulator's own rolling resistance is off: load)
      const v = d.qvel.subarray(info.nv, info.nv + 6), fast = Math.hypot(v[0], v[1]);
      if (fast > 1e-6 && d.qpos[info.nq + 2] < 0.053) for (let i = 0, k = Math.max(0, 1 - (info.straight_ball * this.dt) / fast); i < 6; i++) v[i] *= k;
    }
  }

  /** The friction in the servos' gears: its constant part, a share of the load that went through them at the last step, and more near standstill. */
  _gears(g) {
    const { info, data: d, model: m } = this, n = m.nv, own = new Float64Array(n);
    const type = d.efc_type, id = d.efc_id, force = d.efc_force, held = d.qfrc_constraint, bias = d.qfrc_bias, act = d.qfrc_actuator, v = d.qvel, loss = m.dof_frictionloss;
    for (let i = d.ne, e = Math.min(d.nefc, d.ne + d.nf); i < e; i++) if (type[i] === 1) own[id[i]] += force[i]; // (1: mjCNSTR_FRICTION_DOF)
    for (let i = 0; i < this.nu; i++) {
      const a = info.actuator_dof_adr[i], load = Math.min(g.most, Math.abs(held[a] - bias[a] - own[a] - act[a]));
      loss[a] = g.of[i] * (g.base + Math.exp(-(Math.abs(v[a] / g.speed) ** g.power)) * g.stribeck) + g.share * load;
    }
  }

  /** Which feet are down, as the robot knows it: from the switches in its soles, or guessed from the load of its legs' servos. */
  _feel(ctrl) {
    const { info, data: d } = this, sd = d.sensordata, t = this.touch;
    if (!t) return void (this.contact = info.contact_adr.map((a) => (sd[a] > 0 ? 1 : 0)));
    const q = d.qpos, three = (name) => sd.subarray(info.sensors[name][0], info.sensors[name][0] + 3);
    // (from generation 21 on the servos' load is that of the aim they can take: its legs send the knees to 95 degrees in the crouch, the motor's range ends at 90, and out of the 95 came a push that nobody made)
    if (t.net.own_head) {
      const R = this.model.actuator_ctrlrange;
      ctrl = Array.from(info.actuator_qpos_adr, (_, i) => Math.min(R[2 * i + 1], Math.max(R[2 * i], ctrl[i])));
    }
    const load = info.actuator_qpos_adr.map((a, i) => Math.min(1, Math.max(-1, (t.net.gain * (ctrl[i] - q[a])) / t.net.full)));
    const gyro = three("gyro"), acc = three("accelerometer");
    this.contact = t.read(load, this.joints(), info.actuator_dof_adr.map((a) => d.qvel[a]), ctrl, gyro, acc);
    // at ease, its legs nearly straight, friction holds the servos and their load says nothing about the floor: it stands on both feet until
    // something stirs it (while it straightens up nothing counts as that)
    const at = this.rest && this.rest.on && t.net.stir ? this.rest.t : 0;
    // its own head stirs it too: whenever it looked somewhere else it bent its knees and lifted a foot. That turns the trunk, but shakes it by
    // less than a hand does: so while it has sent its head somewhere, and for a moment after, more turning is allowed, and no more shaking.
    // (As it was sent, not as it moves: a hand that turns its head is a hand.)
    this.nod = Math.max((this.nod || 0) * (1 - this.dt / NOD.fades), ...this.headVel.map(Math.abs));
    if (at < t.net.settled || !at) this.stirred = false;
    else if (Math.hypot(...gyro) > t.net.stir[0] + NOD.share * this.nod || Math.abs(Math.hypot(...acc) - 9.81) > t.net.stir[1]) this.stirred = true;
    if (at > 0) this.contact = this.stirred ? [0, 0] : [1, 1];
  }

  // ---------------------------------------------------------------- one control step (20 ms)

  /** Advance one control step following `command` (7 numbers, clipped to what the policy knows). */
  step(command) {
    if (this.riser && this.riser.phase) return this._rise();
    if (this.kicker && this.kicker.phase) {
      if (this.kicker.phase !== "swing") command = this.kicker.command(this);
      if (this.edge && this.kicker.phase && this.kicker.phase !== "swing") {
        const q = this.data.qpos, [x, y] = this.ball().pos, a = this.yaw(), dx = x - q[0], dy = y - q[1];
        command = this.edge.kick(command, [Math.cos(a) * dx + Math.sin(a) * dy, -Math.sin(a) * dx + Math.cos(a) * dy], q[0], q[1], a);
        if (!command) (this.kicker.stop(this, "too near an edge"), (command = [0, 0, 0, 0, 0, 0, 0]));
      }
      if (this.kicker.phase === "swing") return this._swing();
    }
    const { info, data: d, model: m, mj, nu } = this;
    const cmd = this.command;
    const down = this.t < this.downUntil;
    for (let i = 0; i < 7; i++) cmd[i] = down ? 0 : Math.min(info.cmd_hi[i], Math.max(info.cmd_lo[i], command[i]));
    this.neck.clampHead(cmd, 3);
    // what the legs are told, so that they do what is asked (this.command is from here on what they are told)
    this.asked = [cmd[0], cmd[1], cmd[2]];
    if (this.pace && !down) this.pace.adjust(this.asked, this.obs).forEach((v, k) => (cmd[k] = v));
    const before = [d.qpos[0], d.qpos[1], this.yaw()];

    if (down) {
      // lying where it fell: the servos hold their last targets and nothing it is asked to do happens
      this._physics(this.motorTargets);
      this.t += this.dt;
      if (this.t >= this.downUntil) {
        this.place(...this._fellAt);
        this.downUntil = -1;
      }
      return this.state(false);
    }

    // the policy sees the observation made at the end of the last step
    const out = this.legs ? this.legs.run(this.obs, this.asked) : this.policy(this.obs);
    const action = this.action;
    for (let i = 0; i < nu; i++) action[i] = out[i];
    if (this.rest) this.rest.adjust(action, this.obs, this.asked);

    // -- _pre_physics
    const nb = info.gait_steps;
    this.phaseI = (this.phaseI + 1) % nb;
    const ang = (this.phaseI / nb) * 2 * Math.PI;
    this.phase = [Math.cos(ang), Math.sin(ang)];
    const late = this._late(action), lim = info.max_motor_velocity * this.dt;
    const targets = this.motorTargets; // updated in place: the old values are read before they are written
    for (let i = 0; i < nu; i++) {
      if (i >= HEAD0 && i < HEAD0 + 4) continue;
      const want = info.home_ctrl[i] + late[i] * info.action_scale;
      targets[i] = Math.min(targets[i] + lim, Math.max(targets[i] - lim, want));
    }
    // the head servos take their targets from the command, under a speed and acceleration limit (quark/body.py _Env)
    const dt = this.dt, acc = info.head_accel, vmax = info.head_speed;
    for (let j = 0; j < 4; j++) {
      const i = HEAD0 + j;
      const err = info.home_ctrl[i] + cmd[3 + j] - targets[i];
      let v = Math.sign(err) * Math.min(vmax, Math.sqrt(2 * acc * Math.abs(err)));
      v = Math.min(this.headVel[j] + acc * dt, Math.max(this.headVel[j] - acc * dt, v));
      const stepBy = Math.abs(err) < Math.abs(v) * dt ? err : v * dt;
      this.headVel[j] = stepBy / dt;
      targets[i] += stepBy;
    }

    if (info.roll_out) {
      // the hips roll outwards no further than this: beyond it the thigh meets the body
      targets[1] = Math.min(targets[1], info.roll_out);
      targets[10] = Math.max(targets[10], -info.roll_out);
    }

    // -- physics: ten 2 ms steps with the targets held
    this._physics(targets);

    // -- _post_physics
    this._observe();
    const up = info.sensors.upvector[0];
    let fell = d.sensordata[up + 2] < 0;
    for (let i = 0; i < info.nq && !fell; i++) if (Number.isNaN(d.qpos[i])) fell = true;
    this.lastLastLastAct.set(this.lastLastAct);
    this.lastLastAct.set(this.lastAct);
    this.lastAct.set(action);
    this.t += this.dt;

    const upright = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2);
    if (this.pieces.length) this._onFloor(upright < 0.92); // (it never leans like that, 23 degrees, unless it is going over)
    if (this.kicker && this.kicker.phase && (fell || (this.riser && upright < info.getup.fallen_up))) this.kicker.stop(this, "fell");
    if (this.riser && !Number.isNaN(d.qpos[0]) && (fell || upright < info.getup.fallen_up)) {
      this.falls += 1;
      this.riser.fall(Array.from(info.actuator_qpos_adr, (a) => d.qpos[a]));
      this._onFloor(true);
      return this.state(true);
    }
    if (fell) {
      this.falls += 1;
      if (this.downSeconds > 0 && !Number.isNaN(d.qpos[0])) {
        this._fellAt = before;
        this.downUntil = this.t + this.downSeconds;
      } else {
        this.place(...before);
      }
    }
    return this.state(fell);
  }

  /** What the policy asks for now is done a step or so later (robot.json "servo" lag): the action whose turn it is. */
  _late(action) {
    if (!this.lag) return action;
    const due = this.queue.pop(), now = (this._due = this._due || new Float64Array(this.nu));
    now.set(due);
    due.set(action);
    this.queue.unshift(due);
    return now;
  }

  /** The same for the targets of a swing or of getting up, whose `queue` is their own: they begin with where the servos are told to be. */
  _lately(who) {
    if (!this.lag) return who.target;
    if (!who.queue) who.queue = Array.from({ length: this.lag }, () => Array.from(who.target));
    who.queue.unshift(Array.from(who.target));
    return who.queue.pop();
  }

  /** The gyro as the walking policy sees it. */
  feltGyro() {
    const [a, b] = this.info.sensors.gyro;
    return Array.from(this.data.sensordata.subarray(a, b));
  }

  /** One step of 20 ms of a kick's swing, in place of the walking policy's. */
  _swing() {
    const { info, data: d, model: m, mj, kicker: k } = this, sd = d.sensordata;
    k.target = k.targets();
    this.command.fill(0);
    this.asked = [0, 0, 0];
    this._physics(this._lately(k));
    this.t += this.dt;
    k.t += this.dt;
    k.i += 1;
    k.gyro = this.feltGyro();
    k.up = feelUp(k.up, k.gyro, Array.from(sd.subarray(info.sensors.accelerometer[0], info.sensors.accelerometer[0] + 3)), this.dt, info.swings.tau);
    const upright = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2);
    this._onFloor(upright < 0.92);
    if (upright < 0.5 || Number.isNaN(d.qpos[0])) {
      // over it goes: down, and up again by itself
      k.stop(this, "fell");
      this.falls += 1;
      if (this.riser) this.riser.fall(this.joints());
      return this.state(true);
    }
    if (k.i >= k.steps) {
      // back to the walking policy, from this pose and with a clean memory
      k.stop(this, "kicked");
      this._remember(k.target, k.up);
      this.command.set(info.swings.look, 3);
      this._observe();
    }
    return this.state(false);
  }

  /** The walking policy goes on from a pose it did not bring about: with a clean memory. */
  _remember(target, up) {
    this.lastAct.fill(0);
    this.lastLastAct.fill(0);
    this.lastLastLastAct.fill(0);
    this._still();
    this.motorTargets.set(target);
    this.headVel.fill(0);
    this.balance = [...up, 0, 0, 0];
    if (this.pace) this.pace.reset();
    if (this.rest) this.rest.reset();
  }

  /** One step of 20 ms on the floor: lying, or getting up. */
  _rise() {
    const { info, data: d, model: m, mj, riser: r } = this, sd = d.sensordata;
    this.command.fill(0);
    this.asked = [0, 0, 0];
    // the shell meets what it lies on as softly as the sole does
    const soft = this.softness(d.qpos[0], d.qpos[1]) || this.soft;
    for (const g of this.pieces) m.geom_solref[2 * g] = soft;
    this._physics(this._lately(r));
    this.t += this.dt;
    const three = (name) => Array.from(sd.subarray(info.sensors[name][0], info.sensors[name][0] + 3));
    const said = r.think({
      gyro: three("gyro"), acc: three("accelerometer"), angle: this.joints(), speed: Array.from(info.actuator_dof_adr, (a) => d.qvel[a]), contact: this.contact,
    });
    const s = this.state(false);
    if (said === "help" || Number.isNaN(d.qpos[0])) {
      this.helps += 1;
      s.help = true; // somebody has to stand it up
    } else if (said === "handed") {
      // on its feet: the walking policy goes on from this pose, with a clean memory
      const { target, up } = r;
      r.reset();
      this._onFloor(false);
      this._remember(target, up);
      this._observe();
      s.handed = true;
    }
    s.down = !s.handed;
    return s;
  }

  /** Laid on the floor (or let go above it) in a given state, its servos holding where its joints are: for the tests. */
  lay(qpos) {
    const d = this.data;
    for (let i = 0; i < this.info.nq; i++) d.qpos[i] = qpos[i];
    d.qvel.fill(0);
    d.qacc_warmstart.fill(0);
    this.riser.fall(Array.from(this.info.actuator_qpos_adr, (a) => qpos[a]));
    this._onFloor(true);
  }

  /** A push: the trunk is given this much extra velocity (m/s, world frame). */
  shove(vx, vy) {
    this.data.qvel[0] += vx;
    this.data.qvel[1] += vy;
  }

  /** A finger's push: a force on its trunk that swells and is gone. `at`: where it touches it, in the world; `way`: the direction, a unit vector over the floor; `much`: N s. */
  press(at, way, much, secs) {
    const b = this.mj.mj_name2id(this.model, this.mj.mjtObj.mjOBJ_BODY.value, "trunk_assembly"), c = this.data.xipos.subarray(3 * b, 3 * b + 3);
    this.finger = { b, arm: [at[0] - c[0], at[1] - c[1], at[2] - c[2]], way, much, secs, t: 0 };
  }

  /** Nobody touches it any more. */
  letGo() {
    if (this.finger) this.data.xfrc_applied.fill(0);
    this.finger = null;
  }

  _press() {
    const g = this.finger, x = this.data.xfrc_applied, k = 6 * g.b, part = (t) => 0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, t / g.secs));
    const f = (g.much * (part(g.t + this.dt) - part(g.t))) / this.dt, [fx, fy] = [f * g.way[0], f * g.way[1]], [ax, ay, az] = g.arm;
    [fx, fy, 0, -az * fy, az * fx, ax * fy - ay * fx].forEach((v, i) => (x[k + i] = v));
    if (g.t >= g.secs) this.finger = null; // (this step has put the noughts back)
    g.t += this.dt;
  }

  // ---------------------------------------------------------------- the ball

  ball() {
    if (!this.hasBall) return null;
    const q = this.data.qpos, v = this.data.qvel, a = this.info.nq, b = this.info.nv;
    return { pos: [q[a], q[a + 1], q[a + 2]], quat: [q[a + 3], q[a + 4], q[a + 5], q[a + 6]], vel: [v[b], v[b + 1], v[b + 2]] };
  }

  setBall(pos, vel = [0, 0, 0]) {
    if (!this.hasBall) return;
    const q = this.data.qpos, v = this.data.qvel, a = this.info.nq, b = this.info.nv;
    q[a] = pos[0]; q[a + 1] = pos[1]; q[a + 2] = pos[2];
    q[a + 3] = 1; q[a + 4] = 0; q[a + 5] = 0; q[a + 6] = 0;
    v[b] = vel[0]; v[b + 1] = vel[1]; v[b + 2] = vel[2];
    v[b + 3] = 0; v[b + 4] = 0; v[b + 5] = 0;
  }
}

/** Where each block of what the policy sees begins (robot.json "obs"). */
export function seenAt(info) {
  const from = {};
  info.obs.reduce((n, [name, k]) => ((from[name] = n), n + k), 0);
  return { gyro: from.gyro, joints: from.joint_pos, targets: from.motor_targets, contact: from.contact, balance: from.balance };
}

/** What the neck can do: where the face can be pointed, and which poses keep the head off the trunk. Needs no physics. */
/** That table out of p/gap.bin: differences, low bytes first and then the high ones. */
export function gapFrom(bytes, H) {
  const n = bytes.length / 2, step = H.pitch[2] * H.yaw[2] * H.roll[2], t = new Int16Array(n);
  for (let i = 0; i < n; i++) t[i] = (bytes[i] | (bytes[n + i] << 8)) + (i >= step ? t[i - step] : 0);
  return t;
}

export class Neck {
  constructor(info) {
    this.info = info;
  }

  /** The neck's pose for the grid's point nearest to a direction from the trunk: rad to its left, rad up (quark/show/push.py face). */
  nearest(az, el) {
    const G = this.info.gaze, at = ([a, b, n], v) => Math.min(n - 1, Math.max(0, Math.ceil(((v - a) / (b - a)) * (n - 1) - 0.5))), k = 3 * (at(G.az, az) * G.el[2] + at(G.el, el));
    return G.table.slice(k, k + 3);
  }

  /** How near the head comes to the body, for a grid of poses (robot.json head_gap; on the page it comes by itself, a little later: gapFrom). */
  get gap() {
    const t = this.info.head_gap.table;
    if (typeof t === "string") this.info.head_gap.table = unpackInt16(t);
    return this.info.head_gap.table;
  }

  /** Head joint offsets (neck pitch, head pitch, head yaw) that point the face along a world direction,
   *  as far as the neck allows (quark/body.py gaze_command, the reachable-pose table). */
  gazeCommand(dir, yaw) {
    const G = this.info.gaze;
    const n = Math.hypot(dir[0], dir[1], dir[2]) + 1e-9;
    const x = dir[0] / n, y = dir[1] / n, z = dir[2] / n;
    const c = Math.cos(-yaw), s = Math.sin(-yaw);
    const lx = c * x - s * y, ly = s * x + c * y;
    const [a0, a1, na] = G.az, [e0, e1, ne] = G.el;
    const az = Math.min(a1, Math.max(a0, Math.atan2(ly, lx)));
    const el = Math.min(e1, Math.max(e0, Math.asin(Math.min(1, Math.max(-1, z)))));
    const fi = ((az - a0) / (a1 - a0)) * (na - 1), fj = ((el - e0) / (e1 - e0)) * (ne - 1);
    const i = Math.min(Math.floor(fi), na - 2), j = Math.min(Math.floor(fj), ne - 2);
    const a = fi - i, b = fj - j;
    const T = G.table;
    const out = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const at = (ii, jj) => T[(ii * ne + jj) * 3 + k];
      out[k] = (1 - a) * (1 - b) * at(i, j) + a * (1 - b) * at(i + 1, j) + (1 - a) * b * at(i, j + 1) + a * b * at(i + 1, j + 1);
    }
    return out;
  }

  /** Head-to-trunk distance (m) for a head command, interpolated on the table of duck/clearance.py. */
  headGap(n, p, y, r) {
    const H = this.info.head_gap, T = this.gap;
    if (!T) return this._gapAtLeast(n, p);
    const axes = [H.neck, H.pitch, H.yaw, H.roll], c = [n, p, y, r];
    const idx = [0, 0, 0, 0], frac = [0, 0, 0, 0];
    for (let a = 0; a < 4; a++) {
      const [lo, hi, cnt] = axes[a];
      const f = ((Math.min(hi, Math.max(lo, c[a])) - lo) / (hi - lo)) * (cnt - 1);
      idx[a] = Math.min(Math.floor(f), cnt - 2);
      frac[a] = f - idx[a];
    }
    const s1 = axes[3][2], s2 = s1 * axes[2][2], s3 = s2 * axes[1][2];
    let out = 0;
    for (let corner = 0; corner < 16; corner++) {
      let w = 1, at = 0;
      const d0 = corner & 1, d1 = (corner >> 1) & 1, d2 = (corner >> 2) & 1, d3 = (corner >> 3) & 1;
      w *= d0 ? frac[0] : 1 - frac[0];
      w *= d1 ? frac[1] : 1 - frac[1];
      w *= d2 ? frac[2] : 1 - frac[2];
      w *= d3 ? frac[3] : 1 - frac[3];
      if (w === 0) continue;
      at = (idx[0] + d0) * s3 + (idx[1] + d1) * s2 + (idx[2] + d2) * s1 + (idx[3] + d3);
      out += w * T[at];
    }
    return out * H.unit;
  }

  /** The same till the table is here: the least it can be for this pose of neck and nod, however the head is turned and tilted (parts.mjs). */
  _gapAtLeast(n, p) {
    const H = this.info.head_gap, T = (this.low ||= unpackInt16(H.low)), [n0, n1, a] = H.neck, [p0, p1, b] = H.pitch;
    const f = ((Math.min(n1, Math.max(n0, n)) - n0) / (n1 - n0)) * (a - 1), g = ((Math.min(p1, Math.max(p0, p)) - p0) / (p1 - p0)) * (b - 1), i = Math.min(Math.floor(f), a - 2), j = Math.min(Math.floor(g), b - 2), u = f - i, v = g - j;
    return ((1 - u) * ((1 - v) * T[i * b + j] + v * T[i * b + j + 1]) + u * ((1 - v) * T[(i + 1) * b + j] + v * T[(i + 1) * b + j + 1])) * H.unit;
  }

  /** Pull a head command (in place, at cmd[o..o+3]) back to a pose the real head can reach: the sideways look is
   *  kept, the tilt is given up first, then the two pitches are scaled towards level (duck/clearance.py clamp_head). */
  clampHead(cmd, o = 0) {
    if (!this.gap && !this.info.head_gap.low) return;
    const margin = this.info.head_gap.margin;
    const n = cmd[o], p = cmd[o + 1], y = cmd[o + 2], r = cmd[o + 3];
    if (this.headGap(n, p, y, r) >= margin) return;
    for (let k = 0; k <= 20; k++) {
      const s = 1 - k / 20;
      for (const rr of [1, 0.5, 0]) {
        if (this.headGap(n * s, p * s, y, r * rr) >= margin) {
          cmd[o] = n * s;
          cmd[o + 1] = p * s;
          cmd[o + 3] = r * rr;
          return;
        }
      }
    }
    cmd[o] = 0;
    cmd[o + 1] = 0;
    cmd[o + 3] = 0;
  }
}
