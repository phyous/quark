"""Measure the walking trainer on the recipe that produced Quark's v10 legs."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter as clock

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work/training"
RECIPE = ROOT / "training/recipe"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


# Keep the exact experimental settings separate from the simulation defaults.
# parent.npz has just the two networks and normalization statistics from the
# parent checkpoint. Resuming a branch additionally requires snapshot.py.
IDENTITY = {
    "recipe": "beb42162cea0948ac7785869f888b487ac8171ec657bc96c05af9e14d3c9f0b0",
    "init": "469cee09c3de0b083e7233e5663c3e08909083f982b2c71844845e11cd009875",
    "physics": "b74f574f15902a8c16b6670d1e2dbd9b5a60441859b905d3af9d3fa9c4b284de",
    "policy": "0c903a51b5888a9e4210c4a233a659b040ece96c45336c1f03395b9d7d01f51b",
    "touch": "c43042484b07b9e721d7c725715c10dfcb0c9a61096e9656b3a063f3bc037b9a",
}


def load_recipe():
    import numpy as np
    import torch
    from duck.ppo import PPOConfig
    from duck.rugged import change_worlds, rugged_config

    paths = {
        "recipe": RECIPE / "config.json",
        "init": RECIPE / "parent.npz",
        "physics": RECIPE / "inertials.json",
        "policy": ROOT / "assets/body_walk_v10.onnx",
        "touch": ROOT / "robot/data/load.npz",
    }
    for key, source in paths.items():
        if digest(source) != IDENTITY[key]:
            raise ValueError(f"Changed v10 benchmark input: {key}")

    recipe = read(paths["recipe"])
    a = recipe["args"]
    cfg = PPOConfig(**recipe["ppo"])
    change_worlds("slim", a["world"])
    flags = {k: json.loads(v) for k, v in (entry.split("=", 1) for entry in a["set"])}
    env_cfg = rugged_config("slim", sim_dt=a["sim_dt"], gait=a["gait"], **flags)
    if json.loads(json.dumps(dataclasses.asdict(env_cfg))) != recipe["env"]:
        raise ValueError("Simulator configuration drift")
    parent = {k: {} for k in ("policy", "value", "stats_state", "stats_priv")}
    with np.load(paths["init"], allow_pickle=False) as arrays:
        for name, array in arrays.items():
            net, field = name.split(".", 1)
            parent[net][field] = (
                array.item() if field == "count" else torch.from_numpy(array)
            )
    return a, cfg, env_cfg, parent


def prepare(*, smoke=False):
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "The benchmark needs Apple silicon. For CPU training see TRAINING.md."
        )
    from duck import rugged
    from duck.gpu_rollout import GpuRollout
    from duck.graph_ppo import GraphLearner
    from duck.ppo import PPO
    from duck.rugged import make_rugged_env

    a, cfg, env_cfg, parent = load_recipe()
    if smoke:
        # This is a correctness check only. Keep it out of timing reports.
        cfg = dataclasses.replace(cfg, num_envs=128, batch_size=64, num_minibatches=2)
        a.update(num_eval_envs=8, critic_warmup=0)
    # The study used the original inertias, even as the build evolved.
    rugged.INERTIALS = RECIPE / "inertials.json"
    if os.environ.get("DUCK_TOUCH"):
        raise ValueError("Unset DUCK_TOUCH to use the study's foot contact model.")
    tic = clock()

    def make(count, seed):
        return make_rugged_env(
            a["task"],
            count,
            env_cfg,
            seed=seed,
            nthread=2,
            ranges="slim",
            backend="gpu",
            lumps=True,
        )

    env = make(cfg.num_envs, a["seed"])
    print("train worlds", clock() - tic, flush=True)
    evaluation = make(a["num_eval_envs"], a["seed"] + 1)
    agent = PPO(
        env.obs_size["state"],
        env.obs_size["privileged_state"],
        env.action_size,
        cfg,
        device=a["device"],
        seed=a["seed"],
    )
    for key in ("policy", "value", "stats_state", "stats_priv"):
        getattr(agent, key).load_state_dict(parent[key])
    learner = GraphLearner(agent, cfg.unroll_length, cfg.num_envs, seed=a["seed"])
    roll = GpuRollout(env, agent, learner, seed=a["seed"])
    roll.set_obs(env.first_obs)
    if a["critic_warmup"]:
        learner.policy_gate = 0.0
    metadata = dict(
        setup_s=clock() - tic,
        gpu=learner.gpu.name,
        smoke=smoke,
        seed=a["seed"],
        warm=a["critic_warmup"],
        sps_batch=cfg.unroll_length * cfg.num_envs,
        **IDENTITY,
    )
    print(metadata, flush=True)
    return roll, evaluation, metadata


def iterate(roll, warm):
    learner = roll.learner
    if warm and learner.updates == warm and learner.policy_gate == 0.0:
        learner.let_policy_learn()
    tic = clock()
    outputs = roll.run()
    mid = clock()
    loss = learner.update()
    roll.sync_policy()
    end = clock()
    value = float(learner.reward.mean())
    if not all(math.isfinite(f) for f in [value, *loss.values()]):
        raise ValueError("Nonfinite training")
    return dict(
        it=learner.updates,
        rollout_s=mid - tic,
        update_s=end - mid,
        reward=value,
        episode_ends=outputs["done_count"],
        **loss,
    )


def benchmark(folder=WORK):
    from duck.train import evaluate

    roll, evaluation, metadata = prepare()
    try:
        tic = clock()
        base = evaluate(roll.agent, evaluation)
        print("initial evaluation", base, clock() - tic, flush=True)
        rows = []
        for _ in range(38):
            rows.append(iterate(roll, metadata["warm"]))
            if len(rows) % 5 == 1:
                print(rows[-1], flush=True)
        folder.mkdir(exist_ok=True, parents=True)
        with (folder / "baseline.json").open("x") as handle:
            json.dump(
                {"setup": metadata, "initial": base, "rows": rows},
                handle,
                indent=2,
                allow_nan=False,
            )
    finally:
        roll.env.close()
        evaluation.close()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=WORK)
    p.add_argument(
        "--check", action="store_true", help="check all inputs on CPU without training"
    )
    options = p.parse_args()
    if options.check:
        from duck.ppo import PPO

        a, cfg, env_cfg, parent = load_recipe()
        sd, pd = (parent[k]["mean"].numel() for k in ("stats_state", "stats_priv"))
        agent = PPO(sd, pd, 14, cfg, device="cpu", seed=a["seed"])
        for key, state in parent.items():
            getattr(agent, key).load_state_dict(state)
        print(
            f"Verified walking recipe and parent weights ({sd} actor inputs, {pd} critic inputs)."
        )
    else:
        benchmark(options.out)
