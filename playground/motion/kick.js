// Kicking a simulated ball: walk up to it, stop, look down at it, swing, stand. quark/kick.py, for the nominal robot. A swing is a
// table, not a network: where the leg servos go, a line every tenth of a second, and eight gains that answer leaning over (robot.json
// "swings", from the kick table listed in robot.json). It sends the ball the way the robot faces if the ball lies within a centimetre or two of
// its place in front of the foot. Bringing it there is the work, and is done with the walking legs:
//
//   walk    to a point a third of a metre behind the ball, round it if need be
//   creep   up to it, facing the way it is to go, sideways as much as is needed
//   look    stand still for a moment and look again; not in its place: creep once more
//   swing   and stand; then the walking policy goes on, with a clean memory (body.js)
//
// The robot has to find the ball in its camera's picture, late and a centimetre out; here its place is simply known.

import { Keeper, Steer } from "./steer.js";

const wrap = (a) => a - 2 * Math.PI * Math.round(a / (2 * Math.PI)), clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

const WALK = {
  behind: 0.32, // m: where it lines up, behind the ball
  clear: 0.27, // m: how far its middle keeps from the ball on the way round
  fast: 0.26, creep: 0.12, // m/s
  nearK: 1.6, sideK: 2.0, side: 0.1, // per second; m/s
  ahead: [-0.012, 0.03], across: 0.01, turned: 0.05, // m, m, rad: near enough to stop
  slack: 1.4, // and near enough to swing, in these
  still: 0.5, // s of standing before the second look counts
  least: [0.04, 0.05, 0.35], // m/s, m/s, rad/s: what the legs still answer
  drift: [0.1, 0.1], // s: how much further it goes once told to stop, in seconds of what it was doing
  patience: 25, // s: then it gives up
  square: false, // does it wait five centimetres short of its place until it is turned the right way too, and not only beside it? (the legs of generation 21: one that still turns with the ball at its toes walks into it)
};
const KNOTS = 11, KNOT = 5; // lines of a swing, steps between them
const LEGS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13], AIMED = [0, 1, 5, 6], MIRROR = [-1, -1, -1, 1, 1];
const SLOWS = 0.31; // m/s^2: how a rolling ball loses its speed

const mix = (a, b, q) => (Array.isArray(a) ? a.map((v, i) => mix(v, b[i], q)) : (1 - q) * a + q * b);

export class Kicker {
  /** @param table robot.json "swings": { swings, look, rest, fast, left_top, lo, hi, home, inside: m, how much nearer to its middle than the swing's place it brings the ball }   @param dt s a step */
  constructor(table, dt) {
    Object.assign(this, { table, dt, swings: [...table.swings].sort((a, b) => a.speed - b.speed), leftTop: table.left_top || 9 });
    this.way_ = { ...WALK, ...(table.walk || {}) }; // (the way to the ball belongs to the legs too: robot.json "swings" walk)
    this.phase = "";
    this.wanted = Infinity; // whoever asked writes the time here at every step (body.t): when that stops, so does the walk up to the ball
    this.how = ""; // how the last one went: kicked, gave up, fell, called off
  }

  /** How fast a ball must leave to roll `far` metres (over boards). */
  static speedFor(far) {
    return Math.sqrt(2 * SLOWS * Math.max(far, 0));
  }

  get slowest() {
    return this.swings[0].speed;
  }

  get fastest() {
    return this.swings[this.swings.length - 1].speed;
  }

  /** The swing for a speed: a mixture of the two in the table that lie either side of it. */
  blend(speed) {
    const S = this.swings, v = clamp(speed, S[0].speed, S[S.length - 1].speed), i = S.findIndex((s) => s.speed >= v), b = S[i], a = S[Math.max(i - 1, 0)], q = b === a ? 0 : (v - a.speed) / (b.speed - a.speed);
    return Object.fromEntries(["knots", "gain", "aim", "place"].map((k) => [k, mix(a[k], b[k], q)]));
  }

  /** Kick the ball the way `way` (rad, in the world) at `speed` (m/s). `foot`: 1 left, -1 right, 0 whichever is nearer. */
  ask(body, way, speed, foot = 0) {
    if (!body.hasBall || (body.riser && body.riser.phase)) return void (this.how = "down");
    Object.assign(this, { way, foot, speed: foot > 0 ? Math.min(speed, this.leftTop) : speed, phase: "walk", how: "", wanted: Infinity, t: 0, stood: 0, looks: 0, asked: [0, 0, 0], lined: false });
    this.pick = this.blend(this.speed);
    this.steer = new Steer();
    this.kept = body.pace;
    if (body.pace) {
      const { o, lo, hi, dt, at } = body.pace;
      body.pace = Object.assign(new Keeper(o, lo, hi, dt, at), { steer: this.steer });
    }
  }

  stop(body, how) {
    this.phase = "";
    this.how = how;
    body.pace = this.kept;
    if (body.pace) body.pace.reset();
  }

  // ---------------------------------------------------------------- walking up to it

  /** Once a step while walking up: what to ask of the legs and the head (7 numbers). May end in "swing", or in nothing. */
  command(body) {
    const c = this.way_, q = body.data.qpos, ball = body.ball().pos, yaw = body.yaw(), dx = ball[0] - q[0], dy = ball[1] - q[1];
    this.t += this.dt;
    if (body.t - this.wanted > 0.3) {
      // nobody wants it any more
      this.stop(body, "called off");
      return [0, 0, 0, 0, 0, 0, 0];
    }
    const p = [Math.cos(yaw) * dx + Math.sin(yaw) * dy, -Math.sin(yaw) * dx + Math.cos(yaw) * dy], psi = wrap(this.way - yaw), co = Math.cos(psi), si = Math.sin(psi);
    const b = [co * p[0] + si * p[1], -si * p[0] + co * p[1]], r = [-b[0], -b[1]]; // the ball from here, along the asked way and to the left of it; and here from the ball
    if (!this.foot) this.foot = r[1] >= 0 || this.speed > this.leftTop ? -1 : 1; // standing to the left of its line it kicks with the right foot
    const x0 = this.pick.place[0], y0 = this.foot * (this.pick.place[1] - (this.table.inside || 0)), ex = b[0] - x0, ey = b[1] - y0;
    this.steer.feel(yaw, this.dt, this.asked[2]);
    let go = [0, 0, 0];
    if (this.phase === "walk" && r[0] > -0.55 && r[0] < -x0 && Math.abs(ey) < (this.lined ? 0.28 : 0.16) && Math.abs(psi) < (this.lined ? 0.25 : 0.6)) this.phase = "creep";
    if (this.phase === "walk") {
      const to = this._round(r, [-c.behind, -y0]), step = [to[0] - r[0], to[1] - r[1]], d = Math.hypot(...step);
      if ((to[0] === -c.behind && d < 0.1) || this.lined) {
        // there: turn the way it is to go
        this.lined = d < 0.25;
        go = [0, 0, this.steer.ask(this.way, 1.6, false)];
      } else {
        const head = this.way + Math.atan2(step[1], step[0]), off = wrap(head - yaw), hard = Math.abs(off) > 0.7;
        go = [hard ? 0 : Math.min(c.fast, 0.1 + 0.8 * d) * Math.max(0.3, Math.cos(off)), 0, this.steer.ask(head, hard ? 1.6 : 1, !hard)];
      }
    } else if (this.phase === "creep") {
      go = this._creep(ex, ey, psi);
      const sx = ex - this.asked[0] * c.drift[0], sy = ey - this.asked[1] * c.drift[1];
      if (sx > c.ahead[0] && sx < c.ahead[1] && Math.abs(sy) < c.across && Math.abs(psi) < c.turned) {
        this.phase = "look";
        this.stood = 0;
        go = [0, 0, 0];
      } else if (b[0] < 0 || Math.abs(ey) > 0.32 || b[0] > 0.8) {
        // it got past it, or the ball rolled away
        this.phase = "walk";
        this.lined = false;
      }
    } else {
      this.stood += this.dt;
      if (this.stood >= c.still) {
        this.looks += 1;
        const k = c.slack * (1 + 0.25 * Math.max(this.looks - 2, 0));
        if (ex > c.ahead[0] * k && ex < c.ahead[1] * k && Math.abs(ey) < c.across * k && Math.abs(psi) < c.turned * k) this._begin(body, [ex, b[1] - this.foot * this.pick.place[1], psi]); // (what is out is reckoned from the swing's own place)
        else this.phase = "creep";
      }
    }
    if (this.t > c.patience && this.phase !== "swing") this.stop(body, "gave up");
    this.asked = go.map((v, i) => clamp(v, body.info.cmd_lo[i], body.info.cmd_hi[i]));
    return [...this.asked, ...this._gaze(body, p, yaw)];
  }

  /** Towards its place. What is out by more than it may be is asked for firmly enough that the legs do it: told to go at 1 cm/s they stand still. */
  _creep(ex, ey, psi) {
    const c = this.way_, least = (v, out, m) => (out ? (v < 0 ? -1 : 1) * Math.max(Math.abs(v), m) : v);
    let along = Math.min(c.nearK * ex, c.creep);
    if (Math.abs(ey) > 1.5 * c.across || (c.square && Math.abs(psi) > 1.5 * c.turned)) along = Math.min(along, c.nearK * (ex - 0.05)); // first beside its place, then into it
    along = along > 0 ? least(along, !(ex > c.ahead[0] && ex < c.ahead[1]), c.least[0]) : Math.max(along, -0.03); // (these legs fall when they step backwards and sideways at once)
    const across = least(clamp(c.sideK * ey, -c.side, c.side), Math.abs(ey) > c.across, c.least[1]), turn = least(this.steer.ask(this.way, 1), Math.abs(psi) > c.turned, c.least[2]), co = Math.cos(psi), si = Math.sin(psi);
    return [co * along - si * across, si * along + co * across, turn];
  }

  /** The next point on the way from `r` to `q` (both from the ball) that keeps clear of it. */
  _round(r, q) {
    const s = [q[0] - r[0], q[1] - r[1]], k = clamp(-(r[0] * s[0] + r[1] * s[1]) / Math.max(s[0] * s[0] + s[1] * s[1], 1e-9), 0, 1);
    if (Math.hypot(r[0] + k * s[0], r[1] + k * s[1]) > this.way_.clear * 0.97) return q;
    const turn = wrap(Math.atan2(q[1], q[0]) - Math.atan2(r[1], r[0])), a = Math.atan2(r[1], r[0]) + (turn < 0 ? -1 : 1) * Math.min(Math.abs(turn), 0.6);
    return [(this.way_.clear + 0.06) * Math.cos(a), (this.way_.clear + 0.06) * Math.sin(a)];
  }

  /** The points it will walk through from `xy` to the ball at `ball` to kick it `way`: for whoever has to know whether there is room. */
  route(xy, ball, way, foot = 0) {
    const c = Math.cos(way), s = Math.sin(way), d = [xy[0] - ball[0], xy[1] - ball[1]], out = [];
    let r = [c * d[0] + s * d[1], -s * d[0] + c * d[1]];
    const f = foot || (r[1] >= 0 ? -1 : 1), q = [-this.way_.behind, -f * this.swings[0].place[1]];
    for (let k = 0; k < 12; k++) {
      const to = this._round(r, q);
      for (const u of [0.33, 0.67, 1]) out.push([r[0] + u * (to[0] - r[0]), r[1] + u * (to[1] - r[1])]);
      r = to;
      if (r === q) break;
    }
    return [...out, [-0.105, q[1]]].map((p) => [ball[0] + c * p[0] - s * p[1], ball[1] + s * p[0] + c * p[1]]);
  }

  /** Eyes on the ball; close to it the head goes down as far as it goes. */
  _gaze(body, p, yaw) {
    if (this.phase !== "walk" && p[0] < 0.42) return [this.table.look[0], this.table.look[1], 0, 0];
    const y = yaw + Math.atan2(p[1], p[0]), far = Math.max(Math.hypot(...p), 0.05), h = body.data.site_xpos[3 * body.info.head_site + 2] - 0.045;
    return [...body.gazeCommand([Math.cos(y) * far, Math.sin(y) * far, -h], yaw), 0];
  }

  // ---------------------------------------------------------------- the swing

  _begin(body, off) {
    const zero = new Array(10).fill(0), s = this.pick;
    Object.assign(this, { knots: [zero, ...s.knots, zero], gain: s.gain, aim: s.aim, steps: (KNOTS + 1) * KNOT + 10, phase: "swing", i: 0, target: Array.from(body.motorTargets), queue: null, up: body.balance.slice(0, 3), gyro: body.feltGyro() });
    this.thought = [off[0], off[1] * -this.foot, off[2] * -this.foot]; // as the right foot has it
    this.up0 = [...this.up];
    this.off = off;
  }

  /** Where the fourteen servos are to go at this step of the swing, from the table and what the robot feels (`up`, `gyro`). */
  targets() {
    const { table: T, gain: g, up, up0, gyro } = this, m = this.foot > 0, flip = m ? -1 : 1, step = this.i + 1; // (the table is the right foot's; the left's is its mirror image)
    // where the table has the legs: straight lines from knot to knot
    const u = clamp(step / KNOT, 0, this.knots.length - 1), i = Math.min(Math.floor(u), this.knots.length - 2), legs = this.knots[i].map((v, k) => T.rest[k] + v * (1 - (u - i)) + this.knots[i + 1][k] * (u - i));
    // its sense of balance: ankles and hips against the lean
    const lean = [-(up[0] - up0[0]), -flip * (up[1] - up0[1])], spin = [gyro[1], -flip * gyro[0]];
    const ankle = g[0] * lean[0] + g[1] * spin[0], hip = g[2] * lean[0] + g[3] * spin[0], rl = g[4] * lean[1] + g[5] * spin[1], rr = g[6] * lean[1] + g[7] * spin[1];
    [0, rl, hip, 0, ankle, 0, rr, -hip, 0, ankle].forEach((v, k) => (legs[k] += v));
    // and what the hips add for the ball lying a little off its place
    const now = Math.min(step / 6, 1) * clamp((KNOTS * KNOT - step) / 15, 0, 1);
    AIMED.forEach((k, j) => (legs[k] += now * this.aim[j].reduce((s, v, n) => s + v * this.thought[n], 0)));
    const own = m ? [...MIRROR.map((v, k) => v * legs[5 + k]), ...MIRROR.map((v, k) => v * legs[k])] : legs, want = [...T.home];
    LEGS.forEach((j, k) => (want[j] += own[k]));
    T.look.forEach((v, k) => (want[5 + k] += v));
    const fast = T.fast * this.dt; // rad a step: how fast a servo's target may move
    return want.map((v, j) => clamp(clamp(v, this.target[j] - fast, this.target[j] + fast), T.lo[j], T.hi[j]));
  }
}
