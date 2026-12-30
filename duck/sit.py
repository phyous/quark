"""Sitting down: from standing or a slow walk to lying so that nothing moves when the power goes.

    KICK_ROBOT=slim uv run --extra train python -m duck.sit search --walker runs/x/ckpt.pt --out work/sit/a.json
    KICK_ROBOT=slim uv run --extra train python -m duck.sit check work/sit/a.json --walker runs/x/ckpt.pt

What it is for: a battery that runs down, a motor too hot, or somebody who says so. Letting go in the crouch drops the trunk by 65 mm: with both soles flat
and the weight over them, the lowest crouch there is still has that much air under the belly (every pose of the legs' three pitch joints was tried). But the
getting-up policy leaves the floor without a jerk, and always the same way: feet flat, and the tip of the beak on the floor as a third leg, with about
12 N on it. Played backwards that is a way down: crouch, set the beak down softly, then the belly. The search starts from there (``--rise``).

Like a kick (duck/kick.py) it is a table and not a network: where the legs' and the head's servos go, a line every quarter of a second, the lean the
trunk should have at that moment, and eight gains that answer another lean. It is searched on worn robots on many floors, from the states in which the
walker leaves them, and judged by how hard the trunk and the head meet the floor and by whether anything moves once the servos let go.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import getup as U
from . import kick as K

STEP, FAST = K.STEP, K.FAST
KNOTS, KNOT = 12, 12  # lines of the table, steps between them: 2.9 s
HOLD, OFF = 15, 60  # steps of keeping still at the end, and of being without power
# a line: hips' roll outwards, hips' pitch, knees, ankles, neck and head (rad; both legs alike), and the trunk's lean forwards
BIG = np.array([0.2, 0.6, 0.6, 0.6, 0.5, 0.5, 0.6])
GAINS = np.array([0.5, 0.05, 0.5, 0.05, 0.5, 0.05, 0.5, 0.05])  # lean and its speed to hip, knee, ankle; and sideways lean to the hips' roll
D = KNOTS * len(BIG) + len(GAINS)
SIDES = np.array([1.0, 1.0, 1.0, 1.0]), np.array([-1.0, -1.0, 1.0, 1.0])  # a right leg's roll, pitch, knee, ankle against a left one's


def unpack(x: np.ndarray):
    n = len(x)
    k = x[:, : KNOTS * len(BIG)].reshape(n, KNOTS, -1) * BIG
    return np.concatenate([np.zeros((n, 1, len(BIG))), k], axis=1), x[:, KNOTS * len(BIG) :] * GAINS


class Room(K.Field):
    """Robots as the walker leaves them: half have stopped a moment ago, half still walk at up to 0.1 m/s."""

    def __init__(self, n: int, seed: int, nthread: int, walker: str):
        import torch

        from .env import DuckEnv, EnvConfig

        super().__init__(n, seed, nthread, nsub=10)
        e = K.walker_config(walker)
        e.update(push_enable=False, command_resample_steps=10**9, head_resample_prob=0.0, tall_start=0.0, tall_shove=False, steady_lag=True, action_min_delay=0, action_max_delay=4,
                 sim_dt=STEP / self.nsub, random_phase=True, episode_length=10**9, servo_model=False, lag_ms=(), lag_share=(), past=0, robot_obs=False, touch_guess=0.0, switch_late=0.0,
                 switch_dead=(0.0, 0.0), push_head=0.0, push_lean=0.0, push_side=0.0)
        env = DuckEnv("touch", self.n, EnvConfig(**e), seed=seed, nthread=nthread, backend="cpu", model=self.base)
        env.models[:] = self.models
        obs = env.reset()["state"]
        env.qpos[:], env.qvel[:], env.warmstart[:] = self.qpos, self.qvel, self.warm
        act = K.walker_net(torch.load(walker, map_location="cpu", weights_only=False)["agent"])
        rng = np.random.default_rng(seed + 3)
        walks, stop = rng.random(n) < 0.5, rng.integers(20, 75, n)
        env.command[:] = 0.0
        env.command[:, :3] = rng.uniform([-0.05, -0.05, -0.4], [0.10, 0.05, 0.4], (n, 3))
        env.command[:, 3:7] = rng.uniform(-0.3, 0.3, (n, 4))
        for t in range(150):
            env.command[(t >= 150 - stop) & ~walks, :3] = 0.0
            obs = env.step(act(obs))[0]["state"]
        self.qpos, self.qvel, self.warm, self.target = env.qpos.copy(), env.qvel.copy(), env.warmstart.copy(), env.motor_targets.copy()
        self.ok = U.up_in_trunk(self.qpos[:, 3:7])[:, 2] > np.cos(np.radians(15))
        env.close()
        self.away()


def play(f: Room, whose: np.ndarray, x: np.ndarray, same: int = 1, film: list | None = None) -> dict:
    """The tables x (n, D), each by robot whose[i]. ``same``: how many times over the same robots stand in ``whose`` (they meet the same sensor noise)."""
    n = len(x)
    knots, gain = unpack(x)
    s = Room.__new__(Room)
    s.__dict__.update({k: v for k, v in f.__dict__.items() if k not in ("qpos", "qvel", "warm", "sens")})
    s.n, s.models = n, [f.models[i] for i in whose]
    s.qpos, s.qvel, s.warm, lag = f.qpos[whose].copy(), f.qvel[whose].copy(), f.warm[whose].copy(), f.lag[whose]
    from0 = f.target[whose].copy()
    cur, queue, at = from0.copy(), np.repeat(from0[:, None], 4, axis=1), np.arange(n)
    rng = np.random.default_rng(int(whose[0]) + 1)
    err = np.tile(rng.normal(0, 0.015, (n // same, 2)), (same, 1))
    lean, spin = np.zeros((n, 2)), np.zeros((n, 2))
    trunk, head, heat = np.zeros(n), np.zeros(n), np.zeros((n, 14))
    L = s.L
    for t in range(KNOTS * KNOT + HOLD + OFF):
        if t < KNOTS * KNOT + HOLD:
            g = min(t / KNOT, KNOTS - 1e-6)
            i = int(g)
            p = knots[:, i] * (1 - (g - i)) + knots[:, i + 1] * (g - i)
            e, w, r, v = lean[:, 0] - p[:, 6], spin[:, 0], lean[:, 1], spin[:, 1]
            sag = np.stack([p[:, 1] + gain[:, 0] * e + gain[:, 1] * w, p[:, 2] + gain[:, 2] * e + gain[:, 3] * w, p[:, 3] + gain[:, 4] * e + gain[:, 5] * w], axis=1)
            tip = gain[:, 6] * r + gain[:, 7] * v
            want = np.zeros((n, 14))
            want[:, 1:5] = np.concatenate([(p[:, 0] + tip)[:, None], sag], axis=1) * SIDES[0]
            want[:, 10:14] = np.concatenate([(p[:, 0] - tip)[:, None], sag], axis=1) * SIDES[1]
            want[:, 5:7] = p[:, 4:6]
            want[:, K.LEGS] += K.REST
            want += s.home
            mix = min(t / 20.0, 1.0)  # (from wherever its last step had them)
            want = from0 * (1 - mix) + want * mix
            cur = np.clip(np.clip(want, cur - FAST, cur + FAST), s.lo, s.hi)
            queue = np.concatenate([cur[:, None], queue[:, :-1]], axis=1)
            s.run(queue[at, lag])
            force = s.sens[:, L.frc_slice]
            heat += np.square(force)
        else:  # no power: a servo's target is wherever its joint is
            if t == KNOTS * KNOT + HOLD:
                rest = s.qpos.copy()
            s.run(s.qpos[:, L.actuator_qpos_adr])
        if film is not None:
            film.append(s.qpos.copy())
        trunk, head = np.maximum(trunk, s.most("touch_trunk_floor")), np.maximum(head, s.most("touch_head_floor"))
        up, gyro = U.up_in_trunk(s.qpos[:, 3:7]), s.sens[:, s.sl["gyro"]]
        lean = np.stack([np.arctan2(-up[:, 0], up[:, 2]), np.arctan2(-up[:, 1], up[:, 2])], axis=1) + err
        spin = np.stack([gyro[:, 1], -gyro[:, 0]], axis=1) + np.tile(rng.uniform(-0.1, 0.1, (n // same, 2)), (same, 1))
    q = L.actuator_qpos_adr
    moved = np.maximum(np.linalg.norm(s.qpos[:, :3] - rest[:, :3], axis=1), 0.08 * np.abs(s.qpos[:, q] - rest[:, q]).max(axis=1))  # m: a joint at the end of a shin
    lying = (s.qpos[:, 2] < 0.12) & (trunk > 0.5)
    side = np.degrees(np.arccos(np.clip(up[:, 2], -1, 1)))
    peak = np.maximum(trunk, head)
    hot = np.sqrt(heat[:, K.LEGS].max(axis=1) / (KNOTS * KNOT + HOLD))
    mark = (-peak / 10 - 2.0 * (peak > 25) - 3.0 * (peak > 60) - 0.03 * np.maximum(head - 15, 0) - 1.5 * (head > 35) - 5.0 * np.minimum(moved / 0.03, 1.0) - 6.0 * ~lying - 4.0 * (side > 70) - 0.5 * hot)
    return dict(mark=mark, trunk=trunk, head=head, moved=moved, lying=lying, side=side, hot=hot)


def summary(g: dict) -> dict:
    p = np.maximum(g["trunk"], g["head"])
    return dict(peak=np.round(np.percentile(p, [50, 95, 100]), 0).tolist(), under25=round(float((p < 25).mean()), 3), head=round(float((g["head"] > 0.5).mean()), 3),
                still=round(float((g["moved"] < 0.01).mean()), 3), lying=round(float(g["lying"].mean()), 3), lean=round(float(np.median(g["side"]))), hot=round(float(np.median(g["hot"])), 2),
                mark=round(float(g["mark"].mean()), 2))


def from_rise(path: str, which: int = 0, log=print) -> list[float]:
    """The table that plays a recorded rise from the belly backwards (states of the recovery policy, step by step)."""
    z = np.load(path)
    Q, way, done = z["Q"], z["way"], z["done"]
    from . import model as M

    U.register()
    L = M.make_layout(M.load_model(U.TOUCH))
    home, q = L.home_qpos[L.actuator_qpos_adr], L.actuator_qpos_adr
    rows = []
    for i in np.flatnonzero((way == 0) & (done > 0)):
        a = Q[: done[i] + 1, i][::-1]
        j = a[:, q] - home
        left, right = j[:, 0:5], j[:, 9:14] * np.array([-1, -1, -1, 1, 1])
        up = U.up_in_trunk(a[:, 3:7])
        lean, side = np.arctan2(-up[:, 0], up[:, 2]), np.abs(np.arctan2(-up[:, 1], up[:, 2]))
        lopsided = np.degrees(np.abs(left - right).mean() + side.mean() + np.abs(j[:, 7:9]).mean())
        rows.append((lopsided, i, a, 0.5 * (left + right), j[:, 5:7], lean))
    rows.sort(key=lambda r: r[0])
    lopsided, i, a, legs, head, lean = rows[which]
    at = np.linspace(0, len(a) - 1, KNOTS + 1)[1:]
    pick = lambda v: np.stack([np.interp(at, np.arange(len(v)), v[:, c]) for c in range(v.shape[1])], axis=1)
    legs, head, lean = pick(legs[:, 1:]), pick(head), np.interp(at, np.arange(len(lean)), lean)
    k = np.concatenate([legs - K.REST[1:5], head, lean[:, None]], axis=1) / BIG
    log(f"rise {i}, {lopsided:.0f} degrees lopsided, {len(a) * STEP:.1f} s, at the end lying {np.degrees(lean[-1]):.0f} degrees nose down")
    return np.concatenate([k.reshape(-1), np.zeros(len(GAINS))]).tolist()


def search(walker: str, seed: int, nthread: int, iters: int, budget: int, stages, init=None, wide: float = 1.0, log=print) -> dict:
    f = Room(256, seed, nthread, walker)
    good = np.flatnonzero(f.ok)
    log(f"{len(good)} of {f.n} upright")
    rng = np.random.default_rng(seed + 9)
    mu = np.zeros(D) if init is None else np.array(init, dtype=np.float64)
    if init is None:  # down into the crouch, leaning forwards
        k = mu[: KNOTS * len(BIG)].reshape(KNOTS, -1)
        s = np.linspace(0, 1, KNOTS)[:, None]
        k[:] = s * np.array([0.0, -0.5, 1.0, -0.6, -0.4, -0.4, 0.6])
    sd = np.full(D, 0.45) * wide
    for it in range(iters):
        k = stages[min(it * len(stages) // iters, len(stages) - 1)]
        pop = budget // k
        x = np.clip(mu + sd * rng.standard_normal((pop, D)), -2.0, 2.0)
        x[0] = mu
        who = rng.choice(good, k, replace=False)
        g = play(f, np.tile(who, pop), np.repeat(x, k, axis=0), same=pop)
        m = g["mark"].reshape(pop, k)
        m = m.mean(axis=1) + 0.3 * m.min(axis=1)
        o = np.argsort(-m)[: max(pop // 10, 10)]
        mu, sd = 0.3 * mu + 0.7 * x[o].mean(axis=0), 0.3 * sd + 0.7 * x[o].std(axis=0) + 0.01
        if it % 5 == 4:
            log(f"   it {it + 1} on {k}: best {m[o[0]]:.1f} middle {np.median(m):.1f} spread {sd.mean():.2f} | the middle one: {summary({q: v[:k] for q, v in g.items()})}")
    return dict(x=mu.tolist(), seed=seed, held_back=check(mu, walker, seed + 7000, nthread, log=log))


def check(x, walker: str, seed: int, nthread: int, n: int = 512, log=print) -> dict:
    f = Room(n, seed, nthread, walker)
    who = np.flatnonzero(f.ok)
    r = summary(play(f, who, np.tile(np.asarray(x)[None], (len(who), 1))))
    log(f"on {len(who)} others: {r}")
    return r


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["search", "check"])
    p.add_argument("table", nargs="?")
    p.add_argument("--walker", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--budget", type=int, default=1200)
    p.add_argument("--stages", type=int, nargs="+", default=[4, 12, 24])
    p.add_argument("--start", default="")
    p.add_argument("--rise", default="", help="recorded rises: begin from one from the belly, played backwards")
    p.add_argument("--which", type=int, default=0)
    p.add_argument("--wide", type=float, default=1.0)
    a = p.parse_args()
    say = lambda t: print(t, flush=True)
    if a.cmd == "check":
        check(json.loads(Path(a.table).read_text())["x"], a.walker, a.seed + 7000, a.threads, log=say)
        return
    r = search(a.walker, a.seed, a.threads, a.iters, a.budget, a.stages, json.loads(Path(a.start).read_text())["x"] if a.start else from_rise(a.rise, a.which, say) if a.rise else None, a.wide, say)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r))


if __name__ == "__main__":
    main()
