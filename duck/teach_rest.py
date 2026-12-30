"""Show trained legs how to stand at ease, then let them practise it (duck.train --init-from).

    uv run --extra train python -m duck.teach_rest runs/s1_tall_start/ckpt_000300154880.pt --out runs/s1_taught

Paid for it or not, started in it or not, the walking policies never kept the easy stance (knees at 50 degrees instead of 80, a
quarter to a half of the heat): asked to stand they sink onto one knee's end stop. The way from the crouch to the easy stance is
a slow, coordinated movement of six joints that random exploration does not make. It is simple to write down, though: while all is
quiet, move the motors' targets towards that stance, all in step. A copy of the policy is taught to do that when it is asked to
stand and nothing disturbs it, and to do what it always did otherwise. Two rounds: first watching the teacher, then being
corrected while it acts itself. What it cannot be shown (catching a shove from up there) is for the practice that follows.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import torch

from .env import EnvConfig
from .export import export_onnx
from .ppo import PPO, PPOConfig

EASY = (0.0, 3.0, -27.0, 50.0, -23.0)
LEGS = np.r_[0:5, 9:14]


def teacher(obs: torch.Tensor, act: torch.Tensor, default: torch.Tensor, easy: torch.Tensor, scale: float, speed: float) -> tuple[torch.Tensor, torch.Tensor]:
    """What the taught policy should do for each observation (n, 107), given what the old one does, and where that differs."""
    asked = obs[:, 6:9].abs().amax(1) > 1e-3
    quiet = ~asked & (obs[:, 97:99].sum(1) > 1.5) & (obs[:, 103] > math.cos(math.radians(20.0)))
    quiet &= (obs[:, 104:106].norm(dim=1) < 0.18) & (obs[:, 0:3].norm(dim=1) < 0.9)
    aim = obs[:, 83:97]  # where the motors are aimed
    gap = easy - aim
    gap[:, 5:9] = 0.0
    f = (speed / gap.abs().amax(1, keepdim=True).clamp_min(1e-6)).clamp_max(1.0)
    want = ((aim + f * gap - default) / scale).clamp(-0.97, 0.97)
    out = act.clone()
    legs = torch.as_tensor(LEGS, device=obs.device)
    out[:, legs] = torch.where(quiet[:, None], want[:, legs], act[:, legs])
    return out, quiet


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--speed", type=float, default=0.7, help="rad/s of the fastest joint on the way up")
    p.add_argument("--ranges", default="order")
    a = p.parse_args()
    from .rugged import make_rugged_env

    run = Path(a.ckpt).parent
    conf = json.loads((run / "config.json").read_text())
    names = {f.name for f in dataclasses.fields(EnvConfig)}
    conf["env"].update(stand_pose=list(EASY))
    cfg = EnvConfig(**{**{k: (tuple(v) if isinstance(v, list) else v) for k, v in conf["env"].items() if k in names}, "stand_prob": 0.5, "tall_start": 0.3})
    env = make_rugged_env("flat_terrain_backlash", 4096, cfg, seed=12, ranges=a.ranges, backend="gpu")
    pc = {f.name for f in dataclasses.fields(PPOConfig)}
    ppo = PPOConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in conf["ppo"].items() if k in pc})
    dev = "mps"
    old, new = (PPO(env.n_state_obs, env.n_priv_obs, 14, ppo, device=dev, seed=0) for _ in range(2))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    for ag in (old, new):
        ag.policy.load_state_dict(ck["agent"]["policy"])
        ag.value.load_state_dict(ck["agent"]["value"])
        ag.stats_state.load_state_dict(ck["agent"]["stats_state"])
        ag.stats_priv.load_state_dict(ck["agent"]["stats_priv"])
    default = torch.as_tensor(env.default_actuator, dtype=torch.float32, device=dev)
    easy = torch.as_tensor(env._stand_pose, dtype=torch.float32, device=dev)
    X, Y, S, Q = [], [], [], []
    for turn in range(2):
        obs = env.reset()["state"]
        falls = still = 0
        with torch.no_grad():
            for t in range(700):
                o = torch.from_numpy(np.array(obs, dtype=np.float32)).to(dev)
                loc, scale = old._dist(old.stats_state.normalize(o))
                want, quiet = teacher(o, torch.tanh(loc), default, easy, cfg.action_scale, a.speed * cfg.ctrl_dt)
                act = want if turn == 0 else torch.tanh(new._dist(new.stats_state.normalize(o))[0])
                act = act + 0.04 * torch.randn_like(act) * (t % 100 >= 50)
                if t >= 10 and t % 5 == 0:
                    X.append(o.cpu()), Y.append(want.cpu()), S.append(scale.cpu()), Q.append(quiet.cpu())
                r = env.step(act.clamp(-1, 1).cpu().numpy())
                obs = r[0]["state"]
                falls += int((r[2] & ~r[3]).sum())
                still += int(quiet.sum())
        print(f"round {turn + 1}: {'teacher' if turn == 0 else 'pupil'} acting, {still / (700 * 4096):.0%} of the time at ease, {falls / (4096 * 14 / 60):.2f} falls a minute", flush=True)
        x, y, s, q = torch.cat(X).to(dev), torch.cat(Y).to(dev), torch.cat(S).to(dev), torch.cat(Q).to(dev)
        z, xn = torch.atanh(y.clamp(-0.985, 0.985)), new.stats_state.normalize(x)
        opt = torch.optim.Adam(new.policy.parameters(), lr=1e-3)
        for i in range(a.steps):
            for g in opt.param_groups:
                g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * i / a.steps)) + 1e-6
            k = torch.randint(0, len(xn), (4096,), device=dev)
            l2, s2 = new._dist(xn[k])
            loss = ((l2 - z[k]) ** 2).sum(-1).mean() + 0.1 * ((torch.log(s2) - torch.log(s[k])) ** 2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            k = torch.randint(0, len(xn), (60000,), device=dev)
            e = (torch.tanh(new._dist(xn[k])[0]) - y[k]).abs() * cfg.action_scale
            print(f"  learned: joint targets off by {math.degrees(e[q[k]].mean().item()):.2f} degrees at ease, {math.degrees(e[~q[k]].mean().item()):.2f} otherwise", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck["agent"] = new.state_dict()
    ck.pop("graph_opt", None)
    ck["iteration"] = 0
    torch.save(ck, out / "ckpt_000000000000.pt")
    conf["taught_from"] = str(a.ckpt)
    (out / "config.json").write_text(json.dumps(conf, indent=1))
    export_onnx(new, str(out / "policy_latest.onnx"))
    print("written", out)


if __name__ == "__main__":
    main()
