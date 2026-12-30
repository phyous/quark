// Standing at ease: quark/rest.py, line for line. Asked to stand, with both feet down and the trunk quiet, the targets of the
// legs glide from the walking crouch to a nearly straight stance; asked to move, or pushed, the policy has them back at once.
// Only on level ground: with a foot across a rug's edge the straight stance would tip over. A sole that lies askew keeps it in
// the crouch; one that begins to turn as it rises hands back at once, and it does not try again until it has been asked to
// move; and a lean that creeps away from where it settled hands back too. Where two straight legs push against each other on
// the floor, both give way a little. It sits after the policy, reads only what the policy sees, and changes only the ten legs. Its numbers come with the robot (robot.json "rest").

const LEGS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13], MIRROR = [-1, -1, -1, 1, 1]; // a right leg's angle, written as a left leg's
const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v)), DEG = 180 / Math.PI;

export class Rest {
  /** @param o { easy[5], calm, glide, give, most[5], alert[2], lean, level, tip, creep, guessed: are its feet's touches a guess (touch.js)? }   @param at where the blocks of what the policy sees begin   @param home the pose actions are counted from */
  constructor(o, home, scale, dt, at) {
    Object.assign(this, { o, home, scale, dt, at });
    this.easy = [...o.easy, ...o.easy.map((v, i) => v * MIRROR[i])];
    this.reset();
  }

  /** The robot has been placed. */
  reset() {
    this.calm = this.t = 0;
    this.on = false;
    this.start = null;
    this.sole = this.settled = null; // how each sole lies and how the trunk leans (degrees, smoothed); the lean it settled at
    this.lean = 0;
    this.quick = [0, 0]; // the soles again, smoothed less
    this.wait = false; // it tried here and began to tip
    this.told = 0; // the share of the last half second in which some foot was said to be down
    this.off = [new Float64Array(5), new Float64Array(5)]; // what each leg has given up (left; right as a left leg)
    this.err = [new Float64Array(5), new Float64Array(5)]; // and its error, smoothed
  }

  /** `action` (14, changed in place) from the policy; `obs` what it saw; `asked` ahead, sideways, turning, before any speed keeper. */
  adjust(action, obs, asked) {
    const { o, at, dt, home } = this, len = (...v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
    // while it straightens up it moves itself; once there it hardly moves at all, so a shove shows within a step or two
    const [tilt, drift, spin] = !this.on ? [18, 0.12, 0.7] : this.t < o.glide + 0.4 ? [25, 0.25, 1.3] : [o.lean, ...o.alert];
    const l = obs[at.contact] > 0, r = obs[at.contact + 1] > 0;
    this.told += (dt / 0.5) * ((l || r ? 1 : 0) - this.told);
    // (a guess of which feet are down flickers as it stands in its crouch, friction carrying part of the weight: some foot, a third of the time, is enough to begin)
    let quiet = !asked.some((v) => Math.abs(v) > 1e-3) && (this.on ? l || r : o.guessed ? this.told > 0.33 : l && r) && obs[at.balance + 2] > Math.cos(tilt / DEG)
      && len(obs[at.balance + 3], obs[at.balance + 4]) < drift && len(obs[at.gyro], obs[at.gyro + 1], obs[at.gyro + 2]) < spin;
    const q = (i) => obs[at.joints + i] + home[i], lean = DEG * Math.atan2(obs[at.balance], obs[at.balance + 2]), k = dt / 0.25;
    const sole = [lean + DEG * (q(2) + q(3) + q(4)), lean + DEG * (q(12) + q(13) - q(11))]; // 0: level
    this.lean = this.sole ? this.lean + k * (lean - this.lean) : lean;
    this.sole = this.sole ? this.sole.map((v, i) => v + k * (sole[i] - v)) : sole;
    this.quick = this.quick.map((v, i) => v + (dt / 0.08) * (sole[i] - v));
    if (asked.some((v) => Math.abs(v) > 1e-3)) this.wait = false;
    if (this.on && (Math.max(...this.quick.map(Math.abs)) > o.tip || Math.abs(lean) > 25)) this.wait = true;
    quiet = quiet && !this.wait && Math.max(...this.sole.map(Math.abs)) < (this.on ? o.level + 2 : o.level);
    if (this.on && this.t > o.glide + 0.8) {
      if (this.settled === null) this.settled = this.lean;
      quiet = quiet && Math.abs(this.lean - this.settled) < o.creep;
    }
    this.calm = quiet ? this.calm + dt : 0;
    if (!quiet) {
      this.on = false;
      return action;
    }
    if (!this.on) {
      if (this.calm < o.calm) return action;
      this.off.forEach((v) => v.fill(0));
      this.err.forEach((v) => v.fill(0));
      this.settled = null;
      this.quick = [...this.sole];
      this.t = 0;
      this.on = true;
      this.start = LEGS.map((i) => obs[at.targets + i]); // where the motors are aimed now
    }
    this.t += dt;
    const f = 0.5 - 0.5 * Math.cos(Math.PI * Math.min(this.t / o.glide, 1)), { off, err } = this;
    LEGS.forEach((i, k) => {
      // where the motor is aimed, less where the joint is
      const side = k < 5 ? 0 : 1, j = k % 5, e = (obs[at.targets + i] - (obs[at.joints + i] + home[i])) * (side ? MIRROR[j] : 1);
      err[side][j] += (dt / 0.4) * (e - err[side][j]);
    });
    if (f >= 1) {
      for (let j = 1; j < 5; j++) {
        // one leg against the other; for the hips' roll, both pressing out, or both in
        const give = j === 1 ? [0.5 * (err[0][1] + err[1][1]), 0.5 * (err[0][1] + err[1][1])] : [0.5 * (err[0][j] - err[1][j]), -0.5 * (err[0][j] - err[1][j])];
        for (const s of [0, 1]) off[s][j] = clip(off[s][j] - o.give * dt * give[s], -o.most[j], o.most[j]);
      }
    }
    LEGS.forEach((i, k) => {
      const pose = this.start[k] + f * (this.easy[k] - this.start[k]) + (k < 5 ? off[0][k] : off[1][k - 5] * MIRROR[k - 5]);
      action[i] = clip((pose - home[i]) / this.scale, -1, 1);
    });
    return action;
  }
}
