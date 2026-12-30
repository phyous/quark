"""PPO in PyTorch, matching the brax PPO the upstream trainer uses.

Same networks (swish MLPs, lecun-uniform init), same tanh-squashed normal
policy, same running observation normalisation, same GAE and loss (including
recomputing advantages from the current value network for every minibatch),
same optimiser settings. Runs on the Apple GPU (``mps``) or the CPU.
"""

from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn.functional as F
from torch import nn


@dataclasses.dataclass
class PPOConfig:
    """``locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain")``."""

    num_envs: int = 8192
    unroll_length: int = 20
    num_minibatches: int = 32
    batch_size: int = 256  # unrolls per minibatch
    num_updates_per_batch: int = 4
    discounting: float = 0.97
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    entropy_cost: float = 0.005
    clipping_epsilon: float = 0.2
    max_grad_norm: float = 1.0
    reward_scaling: float = 1.0
    normalize_advantage: bool = True
    policy_hidden: tuple[int, ...] = (512, 256, 128)
    value_hidden: tuple[int, ...] = (512, 256, 128)
    min_std: float = 0.001
    # Not in brax: adapt the learning rate to keep the policy's KL change per
    # minibatch step near this target (as RSL-RL does). 0 keeps it fixed.
    kl_target: float = 0.0
    # Not in brax: weight of the squared difference between the policy's mean action and the mirror image of its mean action
    # in the mirrored situation (duck/mirror.py). The mirrored side is held fixed in each step. 0: off.
    mirror: float = 0.0
    lr_min: float = 1e-5
    lr_max: float = 1e-2


class MLP(nn.Module):
    def __init__(self, sizes: list[int]):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        for layer in self.layers:  # lecun_uniform, zero bias
            limit = math.sqrt(3.0 / layer.in_features)
            nn.init.uniform_(layer.weight, -limit, limit)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.silu(x)
        return x


class RunningStats:
    """brax ``running_statistics``: mean/std over every observation seen."""

    def __init__(self, size: int, device: torch.device):
        self.count = 0.0
        self.mean = torch.zeros(size, device=device)
        self.summed_variance = torch.zeros(size, device=device)
        self.std = torch.ones(size, device=device)

    def update(self, batch: torch.Tensor) -> None:
        self.count += batch.shape[0]
        diff_old = batch - self.mean
        self.mean = self.mean + diff_old.sum(0) / self.count
        diff_new = batch - self.mean
        self.summed_variance = self.summed_variance + (diff_old * diff_new).sum(0)
        self.std = torch.sqrt(torch.clamp(self.summed_variance / self.count, min=0.0)).clamp(1e-6, 1e6)

    def update_from_sums(self, count: int, s1, s2) -> None:
        """``update`` given sum(x - mean) and sum((x - mean)^2) of the batch, with the current mean."""
        s1 = torch.as_tensor(s1, dtype=self.mean.dtype, device=self.mean.device)
        s2 = torch.as_tensor(s2, dtype=self.mean.dtype, device=self.mean.device)
        self.count += count
        new_mean = self.mean + s1 / self.count
        # sum((x - old) (x - new)) = sum((x - old)^2) - (new - old) sum(x - old)
        self.summed_variance = self.summed_variance + s2 - (new_mean - self.mean) * s1
        self.mean = new_mean
        self.std = torch.sqrt(torch.clamp(self.summed_variance / self.count, min=0.0)).clamp(1e-6, 1e6)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def state_dict(self) -> dict:
        return {"count": self.count, "mean": self.mean.cpu(), "summed_variance": self.summed_variance.cpu(), "std": self.std.cpu()}

    def load_state_dict(self, d: dict) -> None:
        self.count = d["count"]
        self.mean = d["mean"].to(self.mean.device)
        self.summed_variance = d["summed_variance"].to(self.mean.device)
        self.std = d["std"].to(self.mean.device)


_LOG_2PI = math.log(2.0 * math.pi)
_LOG_2 = math.log(2.0)


def _tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * (_LOG_2 - x - F.softplus(-2.0 * x))


def compute_gae(truncation, termination, rewards, values, bootstrap_value, lambda_, discount):
    """brax ``compute_gae``; all inputs time-major (T, B)."""
    mask = 1.0 - truncation
    values_tp1 = torch.cat([values[1:], bootstrap_value[None]], dim=0)
    deltas = (rewards + discount * (1.0 - termination) * values_tp1 - values) * mask
    acc = torch.zeros_like(bootstrap_value)
    vs_minus_v = []
    for t in range(rewards.shape[0] - 1, -1, -1):
        acc = deltas[t] + discount * (1.0 - termination[t]) * mask[t] * lambda_ * acc
        vs_minus_v.append(acc)
    vs = torch.stack(vs_minus_v[::-1], dim=0) + values
    vs_tp1 = torch.cat([vs[1:], bootstrap_value[None]], dim=0)
    advantages = (rewards + discount * (1.0 - termination) * vs_tp1 - values) * mask
    return vs.detach(), advantages.detach()


def gae_operator(truncation, termination, lambda_, discount):
    """The linear map from TD errors to GAE sums, for one rollout.

    ``compute_gae`` accumulates ``acc[t] = delta[t] + c[t] * acc[t + 1]`` with
    ``c = discount * lambda * (1 - termination) * (1 - truncation)``. The
    coefficients depend only on the episode-end flags, not on the networks,
    so the map ``acc = A @ delta`` can be built once per rollout and reused
    for every minibatch (one matrix product instead of a loop over time
    steps, which matters on a GPU where every small op has a fixed cost).

    Inputs are time-major (T, N); returns A of shape (N, T, T).
    """
    T, n = truncation.shape
    c = discount * lambda_ * (1.0 - termination) * (1.0 - truncation)
    A = torch.zeros(n, T, T, device=truncation.device)
    for t in range(T - 1, -1, -1):
        if t + 1 < T:
            A[:, t, :] = c[t][:, None] * A[:, t + 1, :]
        A[:, t, t] = 1.0
    return A


def compute_gae_with_operator(A, truncation, termination, rewards, values, bootstrap_value, discount):
    """Same result as ``compute_gae`` using a precomputed ``gae_operator``; A is (B, T, T)."""
    mask = 1.0 - truncation
    values_tp1 = torch.cat([values[1:], bootstrap_value[None]], dim=0)
    deltas = (rewards + discount * (1.0 - termination) * values_tp1 - values) * mask
    vs = torch.bmm(A, deltas.T.unsqueeze(-1)).squeeze(-1).T + values
    vs_tp1 = torch.cat([vs[1:], bootstrap_value[None]], dim=0)
    advantages = (rewards + discount * (1.0 - termination) * vs_tp1 - values) * mask
    return vs.detach(), advantages.detach()


def compute_gae_env_major(A, mask, cont, rewards, values, bootstrap_value):
    """``compute_gae_with_operator`` for env-major tensors (B, T).

    ``mask`` is 1 - truncation and ``cont`` is discount * (1 - termination),
    both precomputed once per rollout.
    """
    values_tp1 = torch.cat([values[:, 1:], bootstrap_value[:, None]], dim=1)
    deltas = (rewards + cont * values_tp1 - values) * mask
    vs = torch.bmm(A, deltas.unsqueeze(-1)).squeeze(-1) + values
    vs_tp1 = torch.cat([vs[:, 1:], bootstrap_value[:, None]], dim=1)
    advantages = (rewards + cont * vs_tp1 - values) * mask
    return vs.detach(), advantages.detach()


class Rollout:
    """One training batch: ``unroll_length`` steps from every environment."""

    def __init__(self, T: int, n: int, state_dim: int, priv_dim: int, act_dim: int, device: torch.device):
        z = lambda *shape: torch.zeros(*shape, device=device)
        self.obs_state = z(T, n, state_dim)
        self.obs_priv = z(T, n, priv_dim)
        self.raw_action = z(T, n, act_dim)
        self.loc = z(T, n, act_dim)
        self.scale = z(T, n, act_dim)
        self.log_prob = z(T, n)
        self.reward = z(T, n)
        self.done = z(T, n)
        self.truncation = z(T, n)
        self.last_next_priv = z(n, priv_dim)


class PPO:
    def __init__(self, state_dim: int, priv_dim: int, act_dim: int, cfg: PPOConfig, device: str = "mps", seed: int = 0):
        self.cfg = cfg
        self.device = torch.device(device)
        self.act_dim = act_dim
        torch.manual_seed(seed)
        self.policy = MLP([state_dim, *cfg.policy_hidden, 2 * act_dim]).to(self.device)
        self.value = MLP([priv_dim, *cfg.value_hidden, 1]).to(self.device)
        self.params = list(self.policy.parameters()) + list(self.value.parameters())
        self.lr = cfg.learning_rate
        self.opt = torch.optim.Adam(self.params, lr=cfg.learning_rate, eps=1e-8)
        self.stats_state = RunningStats(state_dim, self.device)
        self.stats_priv = RunningStats(priv_dim, self.device)

    # -------------------------------------------------------------- acting

    def _dist(self, obs_norm: torch.Tensor):
        loc, raw_scale = self.policy(obs_norm).chunk(2, dim=-1)
        return loc, F.softplus(raw_scale) + self.cfg.min_std

    def _log_prob(self, loc, scale, raw_action):
        normal = -0.5 * torch.square((raw_action - loc) / scale) - torch.log(scale) - 0.5 * _LOG_2PI
        return (normal - _tanh_log_det_jacobian(raw_action)).sum(-1)

    @torch.no_grad()
    def act(self, obs_state: torch.Tensor, with_dist: bool = False):
        """Sample: returns (action in [-1, 1], pre-tanh action, log-prob[, mean, std])."""
        loc, scale = self._dist(self.stats_state.normalize(obs_state))
        raw = loc + scale * torch.randn_like(loc)
        out = (torch.tanh(raw), raw, self._log_prob(loc, scale, raw))
        return out + (loc, scale) if with_dist else out

    @torch.no_grad()
    def act_deterministic(self, obs_state: torch.Tensor) -> torch.Tensor:
        loc, _ = self._dist(self.stats_state.normalize(obs_state))
        return torch.tanh(loc)

    # ------------------------------------------------------------ learning

    def _mirror_loss(self, loc: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """``obs``: normalised. Summed over the actions, averaged over the samples."""
        from .mirror import action_mirror, obs_mirror

        st, dev = self.stats_state, loc.device
        (op, os_), (ap, as_) = obs_mirror(obs.shape[-1]), action_mirror()
        t = lambda a: torch.as_tensor(a, device=dev)
        with torch.no_grad():
            raw = obs * st.std + st.mean
            other, _ = self._dist(st.normalize(raw[..., t(op)] * t(os_)))
            other = other[..., t(ap)] * t(as_)
        return torch.square(loc - other).sum(-1).mean()

    def loss(self, mb: dict):
        """PPO loss (brax ``compute_ppo_loss``) on one minibatch of env-major tensors (B, T, ...)."""
        cfg = self.cfg
        loc, scale = self._dist(mb["obs_state"])
        baseline = self.value(mb["obs_priv"]).squeeze(-1)
        with torch.no_grad():
            bootstrap = self.value(mb["last_next_priv"]).squeeze(-1)
        vs, advantages = compute_gae_env_major(mb["gae_A"], mb["mask"], mb["cont"], mb["reward"], baseline.detach(), bootstrap)
        if cfg.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std(correction=0) + 1e-8)

        target_log_prob = self._log_prob(loc, scale, mb["raw_action"])
        rho = torch.exp(target_log_prob - mb["log_prob"])
        surrogate = torch.minimum(
            rho * advantages, torch.clamp(rho, 1.0 - cfg.clipping_epsilon, 1.0 + cfg.clipping_epsilon) * advantages
        )
        policy_loss = -surrogate.mean()
        v_loss = torch.square(vs - baseline).mean() * 0.5 * 0.5
        # brax entropy: normal entropy plus the tanh log-det at a fresh sample
        sample = loc + scale * torch.randn_like(loc)
        entropy = (0.5 + 0.5 * _LOG_2PI + torch.log(scale) + _tanh_log_det_jacobian(sample)).sum(-1).mean()
        entropy_loss = -cfg.entropy_cost * entropy
        total = policy_loss + v_loss + entropy_loss
        if cfg.mirror:
            total = total + cfg.mirror * self._mirror_loss(loc, mb["obs_state"])
        parts = {"policy_loss": policy_loss, "v_loss": v_loss, "entropy": entropy}
        if "ref_loc" in mb:
            with torch.no_grad():  # KL(old || new) of the pre-tanh Gaussians
                old_loc, old_scale = mb["ref_loc"], mb["ref_scale"]
                kl = torch.log(scale / old_scale) + (old_scale.square() + (old_loc - loc).square()) / (2.0 * scale.square()) - 0.5
                parts["kl"] = kl.sum(-1).mean()
        return total, parts

    def update(self, ro: Rollout) -> dict[str, float]:
        cfg = self.cfg
        T, n = ro.reward.shape
        # brax updates the normaliser with the new batch before the SGD steps.
        self.stats_state.update(ro.obs_state.reshape(T * n, -1))
        self.stats_priv.update(ro.obs_priv.reshape(T * n, -1))
        termination = ro.done * (1.0 - ro.truncation)
        # Everything a minibatch needs, env-major (n, T, ...), so that one
        # gather per epoch puts the shuffled data in contiguous minibatches.
        data = {
            "obs_state": self.stats_state.normalize(ro.obs_state).transpose(0, 1),
            "obs_priv": self.stats_priv.normalize(ro.obs_priv).transpose(0, 1),
            "last_next_priv": self.stats_priv.normalize(ro.last_next_priv),
            "raw_action": ro.raw_action.transpose(0, 1),
            "log_prob": ro.log_prob.T,
            "reward": (ro.reward * cfg.reward_scaling).T,
            "mask": (1.0 - ro.truncation).T,
            "cont": (cfg.discounting * (1.0 - termination)).T,
            "gae_A": gae_operator(ro.truncation, termination, cfg.gae_lambda, cfg.discounting),
        }
        adaptive = cfg.kl_target > 0
        if adaptive:
            # reference distribution: the policy before this update, on the newly normalised observations,
            # so the KL measures only what the gradient steps change
            with torch.no_grad():
                data["ref_loc"], data["ref_scale"] = self._dist(data["obs_state"])

        sums = {"policy_loss": 0.0, "v_loss": 0.0, "entropy": 0.0}
        logs = []
        B = cfg.batch_size
        for _ in range(cfg.num_updates_per_batch):
            perm = torch.randperm(n, device=self.device)[: cfg.num_minibatches * B]
            shuffled = {k: v[perm] for k, v in data.items()}
            for i in range(cfg.num_minibatches):
                total, parts = self.loss({k: v[i * B : (i + 1) * B] for k, v in shuffled.items()})
                if adaptive:  # needs the value now, so one device sync per step
                    kl = float(parts["kl"])
                    if kl > 2.0 * cfg.kl_target:
                        self.lr = max(cfg.lr_min, self.lr / 1.5)
                    elif kl < 0.5 * cfg.kl_target:
                        self.lr = min(cfg.lr_max, self.lr * 1.5)
                    for group in self.opt.param_groups:
                        group["lr"] = self.lr
                self.opt.zero_grad(set_to_none=True)
                total.backward()
                nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
                self.opt.step()
                logs.append(parts)
        for parts in logs:  # one device sync at the end
            for k in sums:
                sums[k] += float(parts[k].detach())
        out = {k: v / len(logs) for k, v in sums.items()}
        out["lr"] = self.lr
        return out

    # ---------------------------------------------------------- checkpoint

    def state_dict(self) -> dict:
        return {
            "policy": self.policy.state_dict(),
            "value": self.value.state_dict(),
            "opt": self.opt.state_dict(),
            "stats_state": self.stats_state.state_dict(),
            "stats_priv": self.stats_priv.state_dict(),
        }

    def load_state_dict(self, d: dict) -> None:
        self.policy.load_state_dict(d["policy"])
        self.value.load_state_dict(d["value"])
        self.opt.load_state_dict(d["opt"])
        self.stats_state.load_state_dict(d["stats_state"])
        self.stats_priv.load_state_dict(d["stats_priv"])
