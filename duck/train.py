"""Train the Open Duck Mini v2 walking policy on a Mac.

    uv run --extra train python -m duck.train --num-timesteps 300000000

Task logic and physics run on the Apple GPU (duck/task.h around the metal_mjx
engine); --backend metal keeps the task logic in numpy, --backend cpu also
moves the physics to native MuJoCo on CPU threads. Learning runs on the Apple
GPU too: the PPO update as one MPSGraph (--learner torch for the PyTorch
reference implementation).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .env import DuckEnv, EnvConfig, REWARD_NAMES, companion_config
from .export import export_onnx
from .ppo import PPO, PPOConfig, Rollout


def grow_memory(init: dict, sd: int, pd: int, past: int, first: np.ndarray) -> dict:
    """Weights of a policy with the sense of balance, made to fit a task with a memory (EnvConfig.past) and a critic that is told how the
    robot was built (robot_obs): the new inputs come between the policy's and the critic's own, with no say yet (zero weights). The memory is
    scaled as the observation it is made of; the robot's card by what ``first``, the first observations, show."""
    from .env import PAST_COLS

    old, oldp = init["stats_state"]["mean"].shape[0], init["stats_priv"]["mean"].shape[0]
    frames, more = sd - old, pd - oldp
    if frames != past * len(PAST_COLS) or more < frames:
        raise ValueError(f"cannot start from a policy with {old} inputs: this task has {sd}")
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in init.items()}
    for net, k in (("policy", frames), ("value", more)):
        w = init[net]["layers.0.weight"]
        out[net]["layers.0.weight"] = torch.cat([w[:, :old], torch.zeros(w.shape[0], k, dtype=w.dtype), w[:, old:]], 1)
    cols = np.tile(PAST_COLS, past)
    card = torch.from_numpy(first[:, sd : sd + more - frames].astype(np.float64))
    for st, k in (("stats_state", frames), ("stats_priv", more)):
        d = init[st]
        mean = torch.cat([d["mean"][cols], card.mean(0).to(d["mean"].dtype)[: k - frames]])
        std = torch.cat([d["std"][cols], card.std(0).clamp(min=0.1).to(d["std"].dtype)[: k - frames]])
        for key, new in (("mean", mean), ("std", std), ("summed_variance", std**2 * d["count"])):
            out[st][key] = torch.cat([d[key][:old], new.to(d[key].dtype), d[key][old:]])
    return out


def grow_told(init: dict, first: np.ndarray) -> dict:
    """Weights of a policy, made to fit a task that also tells it how its robot was built (EnvConfig.tell_robot). Its critic knew already; the policy's new
    inputs come last, with no say yet (zero weights), scaled by what ``first``, the first observations, show."""
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in init.items()}
    d, w = init["stats_state"], init["policy"]["layers.0.weight"]
    old, sd = d["mean"].shape[0], first.shape[1]
    out["policy"]["layers.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], sd - old, dtype=w.dtype)], 1)
    card = torch.from_numpy(first[:, old:].astype(np.float64))
    mean, std = card.mean(0).to(d["mean"].dtype), card.std(0).clamp(min=0.1).to(d["std"].dtype)
    for key, new in (("mean", mean), ("std", std), ("summed_variance", std**2 * d["count"])):
        out["stats_state"][key] = torch.cat([d[key], new.to(d[key].dtype)])
    return out


def grow_inputs(init: dict, sd: int, pd: int) -> dict:
    """Weights of a policy trained without the sense of balance (EnvConfig.balance_obs), made to fit one that has it: six
    more inputs after the old ones, with no say yet (zero weights) and a sensible scale (up is near [0, 0, 1], speeds are
    a few tenths of a metre a second). The policy starts out doing exactly what it did."""
    old = init["stats_state"]["mean"].shape[0]
    if sd - old != 6 or pd - init["stats_priv"]["mean"].shape[0] != 6:
        raise ValueError(f"cannot start from a policy with {old} inputs: this task has {sd}")
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in init.items()}
    for net in ("policy", "value"):
        w = init[net]["layers.0.weight"]
        out[net]["layers.0.weight"] = torch.cat([w[:, :old], torch.zeros(w.shape[0], 6, dtype=w.dtype), w[:, old:]], 1)
    mean, std = torch.tensor([0.0, 0, 1, 0, 0, 0]), torch.tensor([0.1, 0.1, 0.05, 0.2, 0.2, 0.2])
    for st in ("stats_state", "stats_priv"):
        d = init[st]
        for k, new in (("mean", mean), ("std", std), ("summed_variance", std**2 * d["count"])):
            out[st][k] = torch.cat([d[k][:old], new.to(d[k].dtype), d[k][old:]])
    return out


def evaluate(agent: PPO, env: DuckEnv) -> dict[str, float]:
    """Deterministic policy, one episode per environment (brax's evaluator).

    The reward is summed until each environment's first episode ends.
    """
    obs = env.reset()
    active = np.ones(env.n, dtype=bool)
    ret = np.zeros(env.n)
    length = np.zeros(env.n)
    for _ in range(env.cfg.episode_length):
        action = agent.act_deterministic(torch.from_numpy(obs["state"]).to(agent.device)).cpu().numpy()
        obs, reward, done, _, _ = env.step(action)
        ret += reward * active
        length += active
        active &= ~done
        if not active.any():
            break
    return {
        "eval/episode_reward": float(ret.mean()),
        "eval/episode_reward_std": float(ret.std()),
        "eval/episode_length": float(length.mean()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="flat_terrain_backlash", choices=["flat_terrain", "flat_terrain_backlash"])
    p.add_argument("--num-timesteps", type=int, default=150_000_000)
    p.add_argument("--num-envs", type=int, default=8192)
    p.add_argument("--num-evals", type=int, default=15, help="evaluations, evenly spaced, including one before training")
    p.add_argument("--num-eval-envs", type=int, default=128)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--backend", default=None, choices=["gpu", "metal", "cpu"],
                   help="gpu: task logic and physics on the Apple GPU (the default); metal: physics on the GPU, task logic in numpy; "
                        "cpu: physics on CPU threads. The rugged presets default to cpu (native MuJoCo); with --backend gpu "
                        "they run the same worlds, lumps, ridges and rugs included, about ten times as fast")
    p.add_argument("--flat-floor", action="store_true", help="rugged presets: the same worlds without what lies on their floors")
    p.add_argument("--learner", default="graph", choices=["graph", "torch"],
                   help="PPO update as one MPSGraph per SGD step (duck/graph_ppo.py), or the PyTorch reference (duck/ppo.py)")
    p.add_argument("--cpu-loop", action="store_true",
                   help="step the rollout from Python (policy in PyTorch) instead of encoding it whole on the GPU")
    p.add_argument("--threads", type=int, default=None, help="CPU physics threads (default: all cores)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None, help="default: runs/<timestamp>")
    p.add_argument("--resume", default=None, help="checkpoint .pt to continue from")
    p.add_argument("--init-from", default=None,
                   help="checkpoint .pt to start from (weights and observation normaliser), as a new run from step 0")
    p.add_argument("--preset", default="upstream", choices=["upstream", "companion", "rugged", "rugged-near", "rugged-build", "rugged-build2", "rugged-parts", "rugged-parts2", "rugged-home", "rugged-home2", "rugged-home3", "rugged-home4", "rugged-order", "rugged-built", "rugged-slim",
                                                              "rugged-servo", "rugged-servo-datasheet"],
                   help="training conditions: upstream's, or companion (head aimed by its command and moving often, "
                        "commands every 3 s, a third of them stand still; duck/env.py companion_config)")
    p.add_argument("--gait", default="", help="a rebuilt reference gait (duck/gait.py GAITS), e.g. high; default upstream's")
    p.add_argument("--robot", default="", choices=["", "parts"], help="parts: the robot of Quark's parts list (all presets but rugged, which has its own)")
    p.add_argument("--robot-torque", type=float, default=1.0, help="servo strength of --robot against the model's 3.23 N m")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="environment settings by name (duck/env.py EnvConfig), e.g. scale_clearance=3 scale_heat=-1 stand_crouch=0.4")
    p.add_argument("--world", nargs="*", default=[], metavar="KEY=VALUE", help="the rugged presets' worlds by name (duck/rugged.py RANGES), e.g. slippery=[0.35,0.25,0.42]")
    p.add_argument("--sim-dt", type=float, default=0.002,
                   help="physics timestep of the TRAINING environments (control stays at 50 Hz); evaluations always use 0.002")
    g = p.add_argument_group("PPO settings (upstream's, except 2 passes over each batch instead of 4; see the README)")
    g.add_argument("--learning-rate", type=float, default=3e-4)
    g.add_argument("--critic-warmup", type=int, default=0, help="iterations at the start in which only the critic learns: a policy "
                   "carried over to a new objective meets a critic that misjudges everything, and its first million steps spoil the walk")
    g.add_argument("--mirror", type=float, default=0.0, help="weight of the left-right symmetry of the policy (0: off)")
    g.add_argument("--kl-target", type=float, default=0.0, help="adapt the learning rate to this KL per step (0: fixed)")
    g.add_argument("--num-minibatches", type=int, default=32)
    g.add_argument("--num-updates-per-batch", type=int, default=2, help="passes over each batch (upstream: 4)")
    g.add_argument("--unroll-length", type=int, default=20)
    g.add_argument("--entropy-cost", type=float, default=0.005)
    g.add_argument("--discounting", type=float, default=0.97)
    g.add_argument("--policy-hidden", type=int, nargs="+", default=[512, 256, 128])
    g.add_argument("--value-hidden", type=int, nargs="+", default=[512, 256, 128])
    args = p.parse_args()
    if args.num_minibatches <= 0 or args.num_envs <= 0 or args.num_envs % args.num_minibatches:
        p.error("use positive --num-envs divisible by --num-minibatches")
    if args.backend == "cpu" and args.device == "cpu":
        args.learner = "torch"
    if not torch.backends.mps.is_available() and args.backend in {"gpu", "metal", None}:
        p.error("The Metal path needs Apple silicon. For a CPU run use --backend cpu --device cpu --learner torch.")


    out = Path(args.output_dir or f"runs/{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = PPOConfig(
        num_envs=args.num_envs, learning_rate=args.learning_rate, kl_target=args.kl_target, mirror=args.mirror,
        num_minibatches=args.num_minibatches, num_updates_per_batch=args.num_updates_per_batch,
        unroll_length=args.unroll_length, entropy_cost=args.entropy_cost, discounting=args.discounting,
        policy_hidden=tuple(args.policy_hidden), value_hidden=tuple(args.value_hidden),
    )
    # brax: one unroll per env per training step, split evenly into the minibatches
    cfg = dataclasses.replace(cfg, batch_size=cfg.num_envs // cfg.num_minibatches)
    sets = {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    rugged = {"rugged": "wide", "rugged-near": "near", "rugged-build": "build", "rugged-build2": "build2", "rugged-parts": "parts", "rugged-parts2": "parts2", "rugged-home": "home", "rugged-home2": "home2", "rugged-home3": "home3", "rugged-home4": "home4", "rugged-order": "order", "rugged-built": "built", "rugged-slim": "slim",
              "rugged-servo": "servo", "rugged-servo-datasheet": "servo-datasheet"}.get(args.preset)
    if rugged:  # a world per environment (duck/rugged.py), in native MuJoCo or on the GPU
        from .rugged import change_worlds, make_rugged_env, rugged_config

        change_worlds(rugged, args.world)
        args.backend = args.backend or ("gpu" if "servo" in rugged or rugged in ("built", "slim") else "cpu")  # the servo model exists on the GPU only
        if args.backend == "metal":
            p.error("the rugged presets run on --backend cpu or --backend gpu")
        env_cfg = rugged_config(rugged, sim_dt=args.sim_dt, gait=args.gait, **sets)
    else:
        args.backend = args.backend or "gpu"
        extra = dict(gait=args.gait, robot=args.robot, robot_torque=args.robot_torque, **sets)
        env_cfg = companion_config(sim_dt=args.sim_dt, **extra) if args.preset == "companion" else EnvConfig(sim_dt=args.sim_dt, **extra)
    (out / "config.json").write_text(
        json.dumps({"args": vars(args), "ppo": dataclasses.asdict(cfg), "env": dataclasses.asdict(env_cfg)}, indent=2)
    )

    t0 = time.time()
    if rugged:
        env = make_rugged_env(args.task, cfg.num_envs, env_cfg, seed=args.seed, nthread=args.threads, ranges=rugged,
                              backend=args.backend, lumps=not args.flat_floor)
        eval_env = make_rugged_env(args.task, args.num_eval_envs, rugged_config(rugged, gait=args.gait, **sets), seed=args.seed + 1, nthread=args.threads,
                                   ranges=rugged, backend=args.backend, lumps=not args.flat_floor)
    else:
        if args.backend == "cpu":
            make_env = DuckEnv
        else:
            from .gpu_env import make_env
        env = make_env(args.task, cfg.num_envs, env_cfg, seed=args.seed, nthread=args.threads, backend=args.backend)
        eval_cfg = companion_config(**extra) if args.preset == "companion" else EnvConfig(**extra)
        eval_env = make_env(args.task, args.num_eval_envs, eval_cfg, seed=args.seed + 1, nthread=args.threads, backend=args.backend)
    sd, pd, ad = env.obs_size["state"], env.obs_size["privileged_state"], env.action_size
    agent = PPO(sd, pd, ad, cfg, device=args.device, seed=args.seed)
    dev = agent.device
    T, n = cfg.unroll_length, cfg.num_envs
    steps_per_iter = T * n
    # brax's schedule: num_evals - 1 equal epochs, an evaluation before each
    # and after the last, and (num_resets_per_eval=1 in upstream's config) a
    # fresh reset of every training environment between epochs.
    num_epochs = max(args.num_evals - 1, 1)
    iters_per_epoch = math.ceil(args.num_timesteps / (num_epochs * steps_per_iter))
    num_iters = iters_per_epoch * num_epochs
    start_iter = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        agent.load_state_dict(ck["agent"])
        start_iter = ck["iteration"]
    elif args.init_from:
        init = torch.load(args.init_from, map_location="cpu", weights_only=False)["agent"]
        if (sd, pd) != (init["stats_state"]["mean"].shape[0], init["stats_priv"]["mean"].shape[0]):
            memory = env_cfg.past or env_cfg.robot_obs
            told = env_cfg.tell_robot and pd == init["stats_priv"]["mean"].shape[0]
            init = grow_told(init, env.first_obs["state"]) if told else grow_memory(init, sd, pd, env_cfg.past, env.first_obs["privileged_state"]) if memory else grow_inputs(init, sd, pd)
        agent.policy.load_state_dict(init["policy"])
        agent.value.load_state_dict(init["value"])
        agent.stats_state.load_state_dict(init["stats_state"])
        agent.stats_priv.load_state_dict(init["stats_priv"])
    print(
        f"device={dev} physics={args.backend} envs={n} obs={sd}/{pd} act={ad} "
        f"iters={num_iters} ({steps_per_iter:,} steps each) setup={time.time() - t0:.1f}s -> {out}",
        flush=True,
    )

    use_graph = args.learner == "graph" and dev.type == "mps"
    gpu_rollout = None  # policy, sampling and environment steps in one GPU command buffer (duck/gpu_rollout.py)
    if use_graph:
        from .graph_ppo import GraphLearner

        learner = GraphLearner(agent, T, n, seed=args.seed)
        if args.resume and "graph_opt" in ck:
            learner.load_opt_state(ck["graph_opt"])
        if args.backend == "gpu" and not args.cpu_loop:
            from .gpu_rollout import GpuRollout

            gpu_rollout = GpuRollout(env, agent, learner, seed=args.seed)
            gpu_rollout.step = start_iter * T
    else:
        ro = Rollout(T, n, sd, pd, ad, dev)
    obs = {k: v.copy() for k, v in env.first_obs.items()}
    if gpu_rollout is not None:
        gpu_rollout.set_obs(obs)
    metrics_f = open(out / "metrics.jsonl", "a")
    train_t0 = time.time()

    def checkpoint(it: int, ev: dict) -> None:
        tag = f"{it * steps_per_iter:012d}"
        ck_out = {"agent": agent.state_dict(), "iteration": it, "args": vars(args), "ppo": dataclasses.asdict(cfg),
                  "wall_s": time.time() - train_t0}
        if use_graph:
            ck_out["graph_opt"] = learner.opt_state()
        torch.save(ck_out, out / f"ckpt_{tag}.pt")
        export_onnx(agent, out / f"policy_{tag}.onnx")
        export_onnx(agent, out / "policy_latest.onnx")
        rec = {"iteration": it, "steps": it * steps_per_iter, "wall_s": time.time() - train_t0, **ev}
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()
        print(
            f"== EVAL steps={it * steps_per_iter:,} reward={ev['eval/episode_reward']:.2f} "
            f"(std {ev['eval/episode_reward_std']:.2f}) ep_len={ev['eval/episode_length']:.0f} "
            f"wall={time.time() - train_t0:.0f}s",
            flush=True,
        )

    if args.critic_warmup and use_graph:
        learner.policy_gate = 0.0
    for it in range(start_iter, num_iters):
        if args.critic_warmup and use_graph and it == start_iter + args.critic_warmup:
            learner.let_policy_learn()
        if it % iters_per_epoch == 0:
            checkpoint(it, evaluate(agent, eval_env))
            if it > 0:
                obs = env.reset()
                if gpu_rollout is not None:
                    gpu_rollout.set_obs(obs)
            if gpu_rollout is not None:
                gpu_rollout.sync_policy()
        it_t0 = time.time()
        rew_sum = np.zeros(len(REWARD_NAMES))
        done_count = 0
        sim_t = 0.0
        if gpu_rollout is not None:
            s0 = time.time()
            res = gpu_rollout.run()
            sim_t = time.time() - s0
            rew_sum, done_count = res["reward_terms"] * T, res["done_count"]
        for t in range(T if use_graph and gpu_rollout is None else 0):
            # the rollout goes straight into the learner's GPU-shared buffers
            learner.obs_state[t] = obs["state"]
            learner.obs_priv[t] = obs["privileged_state"]
            action, raw, logp = agent.act(torch.from_numpy(obs["state"]).to(dev))
            packed = torch.cat([action, raw, logp[:, None]], dim=1).cpu().numpy()  # one device sync
            learner.raw_action[t] = packed[:, ad : 2 * ad]
            learner.log_prob[t] = packed[:, 2 * ad]
            s0 = time.time()
            obs, reward, done, truncation, m = env.step(np.ascontiguousarray(packed[:, :ad]))
            sim_t += time.time() - s0
            learner.reward[t], learner.done[t], learner.truncation[t] = reward, done, truncation
            rew_sum += np.array([m[k].mean() for k in REWARD_NAMES])
            done_count += int(done.sum())
        for t in range(0 if use_graph else T):
            obs_state = torch.from_numpy(obs["state"]).to(dev)
            ro.obs_state[t] = obs_state
            ro.obs_priv[t] = torch.from_numpy(obs["privileged_state"]).to(dev)
            action, raw, logp, loc, scale = agent.act(obs_state, with_dist=True)
            ro.raw_action[t] = raw
            ro.log_prob[t] = logp
            ro.loc[t] = loc
            ro.scale[t] = scale
            s0 = time.time()
            obs, reward, done, truncation, m = env.step(action.cpu().numpy())
            sim_t += time.time() - s0
            ro.reward[t] = torch.from_numpy(reward.astype(np.float32)).to(dev)
            ro.done[t] = torch.from_numpy(done.astype(np.float32)).to(dev)
            ro.truncation[t] = torch.from_numpy(truncation.astype(np.float32)).to(dev)
            rew_sum += np.array([m[k].mean() for k in REWARD_NAMES])
            done_count += int(done.sum())
        roll_t = time.time() - it_t0
        u0 = time.time()
        if use_graph:
            if gpu_rollout is None:
                learner.last_next_priv[:] = obs["privileged_state"]
            losses = learner.update()
            mean_reward = float(learner.reward.mean())
            if gpu_rollout is not None:
                gpu_rollout.sync_policy()
        else:
            ro.last_next_priv[:] = torch.from_numpy(obs["privileged_state"]).to(dev)
            losses = agent.update(ro)
            mean_reward = float(ro.reward.mean())
        upd_t = time.time() - u0
        if not math.isfinite(losses["policy_loss"] + losses["v_loss"]):
            raise RuntimeError(f"non-finite loss at iteration {it + 1}: {losses}")
        it_t = time.time() - it_t0
        rec = {
            "iteration": it + 1,
            "steps": (it + 1) * steps_per_iter,
            "wall_s": time.time() - train_t0,
            "sps": steps_per_iter / it_t,
            "rollout_s": roll_t,
            "sim_s": sim_t,
            "update_s": upd_t,
            "reward_per_step": mean_reward,
            "done_rate": done_count / steps_per_iter,
            **{f"reward/{k}": float(v / T) for k, v in zip(REWARD_NAMES, rew_sum)},
            **losses,
        }
        metrics_f.write(json.dumps(rec) + "\n")
        if it % 10 == 0 or it == num_iters - 1:
            metrics_f.flush()
            print(
                f"it {it + 1}/{num_iters} steps={rec['steps']:,} sps={rec['sps']:,.0f} "
                f"(sim {sim_t:.2f}s upd {upd_t:.2f}s) rew/step={rec['reward_per_step']:.4f} "
                f"done_rate={rec['done_rate']:.4f} pi={losses['policy_loss']:.4f} v={losses['v_loss']:.4f} "
                f"ent={losses['entropy']:.2f} lr={losses['lr']:.1e}",
                flush=True,
            )

    checkpoint(num_iters, evaluate(agent, eval_env))
    print(f"done in {time.time() - train_t0:.0f}s; policy at {out / 'policy_latest.onnx'}", flush=True)
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
