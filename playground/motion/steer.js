// Turning towards somewhere and staying turned: quark/steer.py, line for line. The legs answer a request to turn a quarter of a
// second late, and then make a quarter more of it than was asked. So this remembers what it asked for in that time and counts it
// as made: turn = gain * (wanted - heading - turn still to come). Nothing after it may hold the request back or add to it: the
// limit on how fast the request changes lets it through (ACCEL), and the speed keeper passes on as it is what this has asked for.

import { Pace } from "./pace.js";

export const GAIN = 1.8; // rad/s for each radian off
export const LATE = 0.24; // s: what was asked in this time is still to come
export const LEGS = 1.27; // how much of a turn the legs make of one that was asked
export const ACCEL = 30; // rad/s^2
export const LEAST = 0.3; // rad/s: from a stand the legs do not start for less (0.15: every other time not at all)
export const HOLD = 0.6; // s
export const NEAR = 0.08; // rad: standing, this is near enough
export const HALF = 2.55; // rad: with more than this to go it keeps to the side it has begun with. (Half a turn left and half a turn right are the same heading: with every sway of its body the shorter way was the other one, and it stood there and trod)

const wrap = (a) => {
  const t = 2 * Math.PI, m = (a + Math.PI) % t;
  return (m < 0 ? m + t : m) - Math.PI;
};

export class Steer {
  /** @param half with more than this to go it keeps to its side   @param least LEAST for other legs (robot.json "turn_least"): generation 20's hardly turn for
   *  0.3 from a stand. With it, a small turn that is owed while the body hardly turns is asked for until it is made, HOLD at the most. */
  constructor(half = HALF, least = null) {
    this.half = half;
    this.least = least || LEAST;
    this.holds = !!least;
    this.accel = ACCEL;
    this.reset();
  }

  reset() {
    this.at = 0; // the heading
    this.spoke = false; // it has asked for a turn in this step
    this.side = 0; // the side to which it is making a big turn
    this.hold = 0; // the side to which it is making a small turn from a stand, times the seconds left for it
    this.dt = 0.02;
    this.seen = []; // the headings of the last LATE seconds
    this.asked = []; // the turns asked for in the last LATE seconds, rad each, newest last
  }

  /** Once a step, whether it is turning or not. `asked`: the turning rate that was asked of the legs in the last step. */
  feel(heading, dt, asked = 0) {
    this.at = heading;
    if (!this.spoke) this.side = 0;
    this.spoke = false;
    this.dt = dt;
    this.seen.push(heading);
    this.seen.splice(0, Math.max(0, this.seen.length - Math.round(LATE / dt)));
    this.asked.push(asked * dt);
    this.asked.splice(0, Math.max(0, this.asked.length - Math.round(LATE / dt)));
  }

  /** The turning rate to ask for (rad/s, left positive). `walking`: is it stepping anyway? If not, it asks for enough or for nothing. */
  ask(wanted, top = 1.6, walking = true) {
    this.spoke = true;
    let due = 0;
    for (const a of this.asked) due += a;
    const off = wrap(wanted - this.at);
    let err = wrap(off - LEGS * due);
    if (Math.abs(off) < this.half) this.side = 0;
    else if (!this.side) this.side = Math.sign(off);
    else if (Math.sign(off) !== this.side && err * this.side < 0) err += 2 * Math.PI * this.side;
    const wz = Math.max(-top, Math.min(top, GAIN * err));
    if (this.hold) {
      const side = Math.sign(this.hold);
      this.hold = walking || off * side < NEAR || Math.abs(this.hold) <= this.dt ? 0 : this.hold - side * this.dt;
      if (this.hold && Math.abs(wz) < this.least) return side * this.least;
    }
    if (walking || Math.abs(wz) >= this.least) return wz;
    if (this.holds && Math.abs(off) >= NEAR && Math.abs(wrap(this.at - this.seen[0])) < 0.04) {
      this.hold = Math.sign(off) * HOLD;
      return Math.sign(off) * this.least;
    }
    return Math.abs(err) < NEAR ? 0 : Math.sign(err) * this.least;
  }

  step(heading, wanted, dt, top = 1.6, asked = 0) {
    this.feel(heading, dt, asked);
    return this.ask(wanted, top);
  }
}

/** The speed keeper, which leaves a turn to the steering when that has asked for it. */
export class Keeper extends Pace {
  adjust(asked, obs) {
    const out = super.adjust(asked, obs), s = this.steer;
    if (s && s.spoke) {
      this.more[2] = 0;
      out[2] = Math.max(this.lo[2], Math.min(this.hi[2], asked[2]));
    }
    return out;
  }
}
