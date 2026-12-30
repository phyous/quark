"""One set of legs against another, on thousands of home-built robots at once: metres walked for each fall, and how well they do what is asked.

    uv run --extra train python -m duck.walk_test runs/a/ckpt_000100007936.pt runs/b/ckpt_000100007936.pt

Every policy walks the same robots on the same floors (duck/rugged.py "built_test", "built_ideal"): a minute each, walking and turning as a home asks
for it, bumped into every 15 to 25 s. In three minutes of the GPU they walk further than Quark's quark/built.py does in an hour. It is for choosing
between experiments; what is published is measured there, in Quark's own body and living room.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from .ppo import PPO, PPOConfig
from .rugged import change_worlds


def load(ckpt: str, device: str = "mps"):
    """(the policy's mean action, the settings of the task it was trained in)"""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)["agent"]
    conf = json.loads((Path(ckpt).parent / "config.json").read_text())
    n, p = ck["stats_state"]["mean"].shape[0], {f.name for f in dataclasses.fields(PPOConfig)}
    a = PPO(n, ck["stats_priv"]["mean"].shape[0], 14, PPOConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in conf["ppo"].items() if k in p}), device=device)
    a.policy.load_state_dict(ck["policy"])
    a.stats_state.load_state_dict(ck["stats_state"])
    return a, conf["env"]


OF_THE_LEGS = ("tell_robot", "action_scale", "balance_obs", "balance_tau", "balance_gain", "past", "still_beat", "roll_out", "gait", "stand_pose")


class Legs:
    """What a robot's legs do for (observations, what they are told). ``mirror``: right turns on the spot, and bends to the right sharper than 0.9 rad/s, are shown
    to them in a mirror, as generation 20's are (quark/body.py Legs)."""

    def __init__(self, ckpt: str, mirror: bool = False, device: str = "mps"):
        from .mirror import action_mirror, obs_mirror

        self.net, self.env = load(ckpt, device)
        self.device, self.mirror, self.obs, self.act = device, mirror, obs_mirror(107), action_mirror()
        self.now = None

    def __call__(self, obs: np.ndarray, told: np.ndarray) -> np.ndarray:
        obs = np.array(obs, dtype=np.float32)
        if self.mirror:
            turn, ahead = told[:, 2], told[:, 0]
            sided = np.abs(turn) > np.where(ahead > 0.06, 0.9, 0.15)
            self.now = np.zeros(len(obs), bool) if self.now is None else self.now
            change = sided & ((turn < 0) != self.now) & (obs[:, 97] * obs[:, 98] > 0.5)  # with both feet down
            self.now = self.now ^ change
            (o, so), (a, sa) = self.obs, self.act
            obs = np.where(self.now[:, None], obs[:, o] * so, obs).astype(np.float32)
        out = self.net.act_deterministic(torch.from_numpy(obs).to(self.device)).cpu().numpy()
        return np.where(self.now[:, None], out[:, a] * sa, out) if self.mirror else out


class Errands:
    """What a robot is told on its way through a room (quark/trials.py ``_towards``): ahead at full speed, steering, for 3 to 9 seconds; then a turn on
    the spot. (The training's own mix of asks has much standing, turning and stepping back in it, and legs that do well there need not do well here: of
    generation 20's candidates one fell half as often as another in the mix's test and twice as often in the room, 2026-12-22.)"""

    def __init__(self, n: int, seed: int):
        self.rng, self.left, self.turning, self.cmd = np.random.default_rng(seed + 11), np.zeros(n), np.ones(n, bool), np.zeros((n, 3))

    def __call__(self) -> np.ndarray:
        r, new = self.rng, self.left <= 0
        self.turning = np.where(new, ~self.turning, self.turning)
        k = len(new)
        go = np.stack([np.full(k, 0.3) * np.maximum(0.7, r.random(k)), np.zeros(k), np.clip(r.normal(0, 0.25, k), -0.6, 0.6)], axis=1)
        spin = np.stack([np.zeros(k), np.zeros(k), r.choice([-1.0, 1.0], k) * r.uniform(1.2, 1.8, k)], axis=1)
        self.cmd = np.where(new[:, None], np.where(self.turning[:, None], spin, go), self.cmd)
        self.left = np.where(new, np.where(self.turning, r.uniform(0.4, 1.8, k), r.uniform(3.0, 9.0, k)), self.left) - 0.02
        return self.cmd


def walk(ckpt: str, ranges: str, n: int, seconds: float, seed: int, room: bool = True, device: str = "metal", mirror: bool = False, **more) -> dict:
    from .rugged import make_rugged_env, rugged_config

    legs = Legs(ckpt, mirror, "mps" if device == "metal" else "cpu")
    e = legs.env
    keep = {k: tuple(e[k]) if isinstance(e[k], list) else e[k] for k in OF_THE_LEGS if k in e}
    keep["robot_obs"] = bool(keep.get("tell_robot"))
    cfg = rugged_config(ranges, **keep, episode_length=10**8, stand_prob=0.1, lin_vel_x=(-0.2, 0.3), track_filter=0.6,
                        **{**(dict(command_resample_steps=10**8) if room else {}), **more})
    env = make_rugged_env("flat_terrain_backlash", n, cfg, seed=seed, ranges=ranges, backend="gpu", device=device)
    obs = env.reset()["state"]
    falls, metres, off = np.zeros(n), np.zeros(n), np.zeros(3)
    mark, clean, heat, count, up_for = env.b["qpos"][:, :2].copy(), np.zeros(n, bool), 0.0, 0, np.zeros(n)
    told = Errands(n, seed)
    for t in range(int(seconds * 50)):
        if room:
            env.b["task"][:, :3] = told()
        before = up_for
        out, _, done, _, _ = env.step(legs(obs, env.b["task"][:, :3]))
        obs = out["state"]
        up_for = np.where(done, 0, up_for + 1)
        falls += done & (before > 100)  # (one that stands on an edge at its start falls there again and again: a robot counts from its third second)
        clean &= ~done
        if t % 100 == 99:
            now = env.b["qpos"][:, :2].copy()
            metres += np.linalg.norm(now - mark, axis=1) * clean
            mark, clean = now, np.ones(n, bool)
        if t % 10 == 0:
            v = env.b["task"][:, 7 + 4 * 14 + 12 + cfg.action_max_delay * 14 + 14 :][:, :3]  # the running means of its speed
            off += np.abs(v - env.b["task"][:, :3]).mean(axis=0)
            f = env.b["obs"][:, env.n_state_obs + 15 + 28 + 1 :][:, :14]
            heat += float(np.square(f[:, np.r_[0:5, 9:14]]).max(axis=1).mean())
            count += 1
    b = np.random.default_rng(0).integers(0, n, (2000, n))
    lo, hi = np.percentile(metres[b].sum(1) / (falls[b].sum(1) + 0.5), [2.5, 97.5])
    worst = np.sort(falls)[-n // 10 :].sum() / max(falls.sum(), 1)
    return dict(per_fall=float(metres.sum() / (falls.sum() + 0.5)), low=float(lo), high=float(hi), falls=int(falls.sum()), metres=float(metres.sum()),
                off=(off / count).round(3).tolist(), torque2=heat / count, by_the_worst_tenth=float(worst), rows=dict(falls=falls, metres=metres, grip=np.array([w["grip"] for w in env.worlds])))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("legs", nargs="+")
    p.add_argument("--ranges", nargs="+", default=["built_test", "built_ideal"])
    p.add_argument("--robots", type=int, default=4096)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--mirror", action="store_true", help="as generation 20's first legs are run: right turns in the mirror")
    p.add_argument("--cpu", action="store_true", help="the same kernel on one processor, for when the GPU is somebody else's: 256 robots a minute or so")
    p.add_argument("--mix", action="store_true", help="told what the training tells (standing, steps back and aside, ...) instead of an errand through a room")
    p.add_argument("--world", nargs="*", default=[], metavar="KEY=VALUE", help="these worlds with something else about them (duck/rugged.py RANGES), e.g. grip=[0.3,0.4]")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = p.parse_args()
    more = {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in a.set)}
    for r in a.ranges:
        change_worlds(r, a.world)
        for c in a.legs:
            w = walk(c, r, a.robots, a.seconds, a.seed, room=not a.mix, device="cpu" if a.cpu else "metal", mirror=a.mirror, **more)
            print(f"{r:12s} {Path(c).parent.name + '/' + Path(c).stem[-9:]:40s} {w['per_fall']:6.2f} m a fall ({w['low']:.2f} to {w['high']:.2f}), {w['falls']} falls in {w['metres']:.0f} m; off by {w['off']} (m/s, m/s, rad/s); "
                  f"hottest motor {w['torque2']:.2f} (N m)^2; the worst tenth of robots has {100 * w['by_the_worst_tenth']:.0f}% of the falls", flush=True)


if __name__ == "__main__":
    main()
