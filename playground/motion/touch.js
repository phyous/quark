// Which foot is on the floor, for a robot without switches in its soles: worked out from how hard each leg's servos push. A port of
// the 24-unit network fitted on emulated servos. Its numbers: robot.json "touch".

const LEG = [[0, 1, 2, 3, 4], [9, 10, 11, 12, 13]], MIRROR = [-1, -1, -1, 1, 1]; // (a right leg's joint, written as a left leg's)

export class Touch {
  constructor(net) {
    // (its weights are single-precision numbers, written as short as they can be)
    const single = (v) => (Array.isArray(v) ? v.map(single) : Math.fround(v));
    this.net = { ...net, ...Object.fromEntries(["mean", "std", "w0", "b0", "w1", "b1"].map((k) => [k, single(net[k])])) };
    this.hidden = net.b0.length;
  }

  /** `load`: what each servo asks for, as a share of full voltage; `angle`, `speed`: its joint; `aimed`: where it was told to go. Returns [left, right], 0 or 1. */
  read(load, angle, speed, aimed, gyro, acc) {
    const { net } = this, x = [];
    return [0, 1].map((k) => {
      let n = 0;
      for (const j of [k, 1 - k]) {
        const s = LEG[j], f = (i) => (j ? MIRROR[i] : 1);
        for (let i = 0; i < 5; i++) x[n++] = load[s[i]] * f(i) * 5;
        for (let i = 0; i < 5; i++) x[n++] = angle[s[i]] * f(i);
        for (let i = 0; i < 5; i++) x[n++] = speed[s[i]] * f(i) * 0.1;
        for (let i = 0; i < 5; i++) x[n++] = (aimed[s[i]] - angle[s[i]]) * f(i) * 5;
      }
      for (let i = 0; i < 3; i++) x[n++] = gyro[i] * (k && i !== 1 ? -1 : 1) * 0.3;
      for (let i = 0; i < 3; i++) x[n++] = acc[i] * (k && i === 1 ? -1 : 1) * 0.1;
      let odds = net.b1[0];
      for (let h = 0; h < this.hidden; h++) {
        let a = net.b0[h];
        for (let i = 0; i < n; i++) a += ((x[i] - net.mean[i]) / net.std[i]) * net.w0[i][h];
        odds += Math.tanh(a) * net.w1[h][0];
      }
      return odds > 0 ? 1 : 0;
    });
  }
}
