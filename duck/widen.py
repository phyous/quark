"""Give trained legs more room: the same behaviour, written down for a larger action range.

    uv run --extra train python -m duck.widen runs/m3_near_plain/ckpt_000200048640.pt --to 0.6 --out runs/m3_wide

An action moves a joint's target by at most ``action_scale`` from the resting pose. Upstream's 0.25 rad is 14 degrees, and the
legs trained up to 2026-12-21 stood with a knee and a hip against that limit all the time and walked with some joint at it 40 to
70% of the time: they could not stand taller, step further after a shove or lift a foot higher, whatever they were paid.
Trained from nothing with a larger range they never find a walk. So: roll the old policy out in its own world, and teach a copy to
ask for the same joint targets in the new units (the last actions among its inputs change units too). The critic keeps its weights.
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

LAST = slice(41, 83)  # the last three actions in the observation (duck/env.py _get_obs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt")
    p.add_argument("--to", type=float, default=0.6)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--ranges", default="order")
    a = p.parse_args()
    from .rugged import make_rugged_env

    run = Path(a.ckpt).parent
    conf = json.loads((run / "config.json").read_text())
    names = {f.name for f in dataclasses.fields(EnvConfig)}
    cfg = EnvConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in conf["env"].items() if k in names})
    r = cfg.action_scale / a.to
    env = make_rugged_env("flat_terrain_backlash", 4096, cfg, seed=11, ranges=a.ranges, backend="gpu")
    sd, pd = env.n_state_obs, env.n_priv_obs
    pc = {f.name for f in dataclasses.fields(PPOConfig)}
    ppo = PPOConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in conf["ppo"].items() if k in pc})
    dev = "mps"
    old, new = PPO(sd, pd, 14, ppo, device=dev, seed=0), PPO(sd, pd, 14, ppo, device=dev, seed=0)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    for ag in (old, new):
        ag.policy.load_state_dict(ck["agent"]["policy"])
        ag.value.load_state_dict(ck["agent"]["value"])
        ag.stats_state.load_state_dict(ck["agent"]["stats_state"])
        ag.stats_priv.load_state_dict(ck["agent"]["stats_priv"])
    obs, seen = env.reset()["state"], []
    with torch.no_grad():
        for t in range(400):
            o = torch.from_numpy(np.array(obs, dtype=np.float32)).to(dev)
            loc, scale = old._dist(old.stats_state.normalize(o))
            act = torch.tanh(loc + (0.0 if t % 100 < 50 else 1.0) * scale * torch.randn_like(loc))
            if t >= 20 and t % 4 == 0:
                seen.append(o.cpu())
            obs = env.step(act.cpu().numpy())[0]["state"]
        X = torch.cat(seen).to(dev)
        loc, scale = old._dist(old.stats_state.normalize(X))
        wide = r * torch.tanh(loc)
        want = torch.atanh(wide)
        # the same spread of joint targets near where the action is, but never less than a little: it has to find the new room
        want_std = (scale * r * (1 - torch.tanh(loc) ** 2) / (1 - wide**2)).clamp(0.06, 0.5)
    X2 = X.clone()
    X2[:, LAST] *= r
    for st in (new.stats_state, new.stats_priv):
        st.mean[LAST] *= r
        st.std[LAST] *= r
        st.summed_variance[LAST] *= r * r
    opt = torch.optim.Adam(new.policy.parameters(), lr=1e-3)
    Xn = new.stats_state.normalize(X2)
    for i in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * i / a.steps)) + 1e-6
        k = torch.randint(0, len(Xn), (4096,), device=dev)
        l2, s2 = new._dist(Xn[k])
        loss = ((l2 - want[k]) ** 2).sum(-1).mean() + 0.1 * ((torch.log(s2) - torch.log(want_std[k])) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 1000 == 0 or i == a.steps - 1:
            with torch.no_grad():
                e = (torch.tanh(new._dist(Xn[::97])[0]) * a.to - torch.tanh(loc[::97]) * cfg.action_scale).abs()
            print(f"{i:5d} loss {loss.item():.5f}  joint targets off by {math.degrees(e.mean().item()):.2f} degrees on average, {math.degrees(e.flatten().sort().values[int(0.99 * e.numel())].item()):.2f} at worst in a hundred", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck["agent"] = new.state_dict()
    ck.pop("graph_opt", None)
    ck["iteration"] = 0
    torch.save(ck, out / "ckpt_000000000000.pt")
    conf["env"]["action_scale"] = a.to
    conf["env"]["scale_action_rate"] = conf["env"]["scale_action_rate"] / (r * r)  # the same price for the same change of a joint's target
    conf["widened_from"] = str(a.ckpt)
    (out / "config.json").write_text(json.dumps(conf, indent=1))
    export_onnx(new, str(out / "policy_latest.onnx"))
    print("written", out, "action rate price", round(conf["env"]["scale_action_rate"], 3))


if __name__ == "__main__":
    main()
