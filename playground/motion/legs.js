// Which legs do what, where one network does not do everything well (generation 20): quark/body.py's Legs, line for line. A network that turns
// better to one side is asked only for that side: what is to go the other way is shown to it in a mirror, and what it does is mirrored back.
// Steps back and aside (but not a little to the side while it walks ahead), and quick turns on the spot, may be another network's, which may have a better side of its own. All of them see the same and mean the same by an action, so a change is no jerk; it comes only when
// another kind of thing is asked, with both feet down, or after a third of a second whatever the feet do. Its numbers: robot.json "legs".

export class Legs {
  /** @param o robot.json "legs"   @param run the first network: (Float32Array) => Float32Array */
  constructor(o, run) {
    this.o = o;
    this.nets = [run, null]; // the second comes a little later (learn); until then the first does it all
    this.seen = new Float32Array(o.obs[0].length);
    this.out = new Float32Array(o.act[0].length);
    this.reset();
  }

  learn(run) {
    this.nets[1] = run;
  }

  reset() {
    this.now = [0, false]; // which network, and whether it sees a mirror
    this.due = 0;
    this.since = 999; // steps since the network changed
  }

  wanted([ahead, left, turn]) {
    const o = this.o, has = (kind) => this.nets[1] && o.for.includes(kind);
    const spins = has("spin") && Math.abs(ahead) < 0.06 && Math.abs(turn) > (this.now[0] === 0 ? o.spin : 0.85 * o.spin);
    if ((has("aside") && Math.abs(left) > o.aside && ahead < (o.going || Infinity)) || (has("back") && ahead < -o.back) || spins) return [1, !!o.second_aside && Math.abs(left) > o.aside && Math.sign(left) !== o.second_aside];
    const good = o.sides.turn || 0;
    if (good && Math.abs(turn) > (ahead > 0.06 ? o.steer : o.turn)) return [0, Math.sign(turn) !== good];
    return [0, this.now[1]]; // (nothing with a side to it: as it is)
  }

  run(obs, ask) {
    const o = this.o, want = this.wanted(ask);
    if (want[0] === this.now[0] && want[1] === this.now[1]) this.due = 0;
    else {
      this.due += 1;
      if ((obs[o.feet] && obs[o.feet + 1]) || this.due >= o.wait) {
        if (want[0] !== this.now[0]) this.since = 0;
        this.now = want;
        this.due = 0;
      }
    }
    this.since += 1;
    const [k, mirrored] = this.now, x = this.seen, { command: c } = o;
    // (when the second takes over it may first have to step on the spot for a moment)
    const calm = k === 1 && this.since <= o.settle;
    if (!mirrored) {
      if (!calm) return this.nets[k](obs);
      x.set(obs);
      x.fill(0, c, c + 3);
      return this.nets[k](x);
    }
    const [at, sign] = o.obs, [to, way] = o.act;
    for (let i = 0; i < x.length; i++) x[i] = obs[at[i]] * sign[i];
    if (calm) for (let i = 0; i < x.length; i++) if (at[i] >= c && at[i] < c + 3) x[i] = 0;
    const y = this.nets[k](x);
    for (let i = 0; i < this.out.length; i++) this.out[i] = y[to[i]] * way[i];
    return this.out;
  }
}
