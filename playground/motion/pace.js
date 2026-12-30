// Keeping to the speed that was asked: quark/pace.py, line for line. Between what is asked and what the legs are told sits
// a cruise control: it compares what was asked with what the legs' own senses say (the turning rate, and the speed ahead
// and sideways, out of what the policy sees) and asks for more, or less, until the two agree. Its numbers come with the
// robot (robot.json "pace"); legs that were not made for it have none, and are told what is asked.

const sign = (v) => (v > 0 ? 1 : v < 0 ? -1 : 0);
const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export class Pace {
  /** @param o { tau, gain[3], kick[3], soft, small[3] }   @param at where in what the policy sees: speed ahead, sideways, turning rate */
  constructor(o, lo, hi, dt, at) {
    Object.assign(this, { o, lo: lo.slice(0, 3), hi: hi.slice(0, 3), dt, at });
    this.reset();
  }

  /** The robot has been placed. */
  reset() {
    this.more = [0, 0, 0];
    this.felt = [0, 0, 0];
    this.before = [0, 0, 0];
  }

  /** What to tell the legs, for `asked` (ahead, sideways, turning; within the limits) and what the policy last saw. */
  adjust(asked, obs) {
    const { tau, gain, kick, soft, small } = this.o, { more, felt, before, lo, hi, dt } = this;
    for (let k = 0; k < 3; k++) felt[k] += (dt / tau) * (obs[this.at[k]] - felt[k]);
    const go = asked.map((v, k) => Math.abs(v) > small[k]);
    if (!go.some(Boolean)) {
      this.more = [0, 0, 0];
      this.before = [0, 0, 0];
      return [0, 0, 0];
    }
    const standing = !before.some((v, k) => Math.abs(v) > small[k]);
    let main = 0; // the most of what is asked for, by the push it takes to start
    for (let k = 1; k < 3; k++) if (Math.abs(asked[k]) / kick[k] > Math.abs(asked[main]) / kick[main]) main = k;
    for (let k = 0; k < 3; k++) {
      if (!go[k]) {
        // not asked for: correct a drift, but never by much
        more[k] = clip(more[k] - 0.5 * gain[k] * felt[k] * dt, -0.25 * kick[k], 0.25 * kick[k]);
        continue;
      }
      if (before[k] * asked[k] <= 0) more[k] = standing && k === main ? sign(asked[k]) * Math.max(0, Math.min(kick[k], soft * Math.abs(asked[k])) - Math.abs(asked[k])) : 0; // a new direction
      more[k] += gain[k] * (asked[k] - felt[k]) * dt;
      more[k] = clip(more[k], lo[k] - asked[k], hi[k] - asked[k]);
    }
    this.before = [...asked];
    return asked.map((v, k) => {
      const out = clip(v + more[k], lo[k], hi[k]);
      return go[k] && out * v <= 0 ? 0.2 * v : out; // more or less of it, never the opposite
    });
  }
}
