// Getting up by itself: quark/body.py's _Riser with duck/getup.py's controller, for the nominal robot. Once the trunk
// leans past sixty degrees the walking policy is switched off and the servos hold; it lies still for half a second; then a
// second policy rolls it over, plants its beak and climbs to its feet; when it has stood in the walking pose for half a
// second the walking policy goes on. It works only from what the robot measures. Its numbers: robot.json "getup".

const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v)), len = (v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));

/** Which way is up, in the trunk's frame: the gyro turns it, the accelerometer pulls it back while it reads about one g. */
export function feelUp(up, gyro, acc, dt, tau) {
  const [x, y, z] = up, [a, b, c] = gyro;
  const turned = [x + dt * (y * c - z * b), y + dt * (z * a - x * c), z + dt * (x * b - y * a)];
  const g = len(acc), trust = clip(1 - Math.abs(g - 9.81) / 3, 0, 1), u = turned.map((v, i) => v + (dt / tau) * trust * (acc[i] / Math.max(g, 1e-3) - v)), n = len(u);
  return u.map((v) => v / n);
}

/** What the policy is told: up 3, gyro 3, accelerometer 3 (in g), joint angles and targets from the standing pose, joint speeds (a twentieth), feet down 2, the last three actions. */
export function observation(o, home) {
  return Float32Array.from([...o.up, ...o.gyro, ...o.acc.map((v) => v / 9.81), ...o.angle.map((v, i) => v - home[i]), ...o.target.map((v, i) => v - home[i]), ...o.speed.map((v) => 0.05 * v), ...o.contact, ...o.acts.flat()]);
}

/** New servo targets: the action is a speed, on top of a pull towards the standing pose, and no target gets far ahead of its joint. */
export function moveTargets(target, action, angle, home, c, dt) {
  return target.map((t, i) => {
    const v = clip(clip(action[i], -1, 1) + c.pull * (home[i] - t), -1, 1);
    return clip(clip(t + v * (c.rate * dt), angle[i] - c.lead, angle[i] + c.lead), c.lo[i], c.hi[i]);
  });
}

export class Riser {
  /** @param c robot.json "getup"   @param run its policy: (Float32Array) => Float32Array */
  constructor(c, run, home, dt) {
    Object.assign(this, { c, run, home, dt });
    this.reset();
  }

  /** On its feet, whoever put it there. */
  reset() {
    this.phase = ""; // "down": lying; "up": getting up
    this.since = this.quiet = this.stood = 0;
    this.up = [0, 0, 1];
    this.acts = [new Array(14).fill(0), new Array(14).fill(0), new Array(14).fill(0)];
  }

  /** It has just gone over, or been laid down: the servos hold where the joints are. */
  fall(angles) {
    this.reset();
    this.phase = "down";
    this.target = angles.map((v, i) => clip(v, this.c.lo[i], this.c.hi[i]));
    this.queue = null; // (body.js _lately)
  }

  /** One step of 20 ms, after the physics: `m` { gyro, acc, angle, speed, contact } as measured. Returns "", "handed" (it is up) or "help". */
  think(m) {
    const { c, dt, home } = this;
    this.since += dt;
    Object.assign(this, m);
    this.up = feelUp(this.up, m.gyro, m.acc, dt, c.tau);
    if (this.phase === "down") {
      const calm = len(m.gyro) < 0.5 && Math.abs(len(m.acc) - 9.81) < 1;
      this.quiet = calm ? this.quiet + dt : 0;
      if (this.quiet >= c.still || this.since > 4) {
        const g = len(m.acc);
        this.phase = "up";
        this.lay = this.since;
        this.since = this.stood = 0;
        this.up = m.acc.map((v) => v / g);
        this.acts = this.acts.map((a) => a.map(() => 0));
      }
    }
    if (this.phase === "up") {
      const action = Array.from(this.run(observation(this, home)));
      this.target = moveTargets(this.target, action, m.angle, home, c, dt);
      this.acts = [action, this.acts[0], this.acts[1]];
      const both = m.contact[0] && m.contact[1]; // (upright, the joints as in standing and quiet is standing, whatever the feet say; without both it takes twice as long to believe)
      const ready = this.up[2] > 0.97 && (both || c.one_switch) && Math.max(...m.angle.map((v, i) => Math.abs(v - home[i]))) < 0.35 && len(m.gyro) < 0.8;
      this.stood = ready ? this.stood + (both ? 1 : 0.5) : 0;
      if (this.stood >= 25) return "handed";
      if (this.since >= c.limit) return "help";
    }
    return "";
  }
}
