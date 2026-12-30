"""The whole rollout on the GPU: policy, sampling and environment steps in one command buffer.

The ordinary loop goes through the CPU twice per control step (observations
to PyTorch, actions back), which costs the copies and, more, leaves the GPU
idle between dispatches so that it clocks down. Here a step is encoded as

    store the observation in the rollout, normalise it        (kernel)
    policy network                                            (4 matrix products, 3 activation kernels)
    sample the action, its log-probability                    (kernel)
    environment step: task logic and physics                  (the kernel of duck/gpu_env.py)
    store reward, done, truncation and the reward terms       (kernel)

and all ``T`` steps of a rollout go into one command buffer, writing straight
into the learner's buffers (duck/graph_ppo.py).
"""

from __future__ import annotations

import Metal
import MetalPerformanceShaders as MPS
import numpy as np

from .env import REWARD_NAMES
from .gpu_env import GpuDuckEnv
from .graph_ppo import GraphLearner
from .ppo import PPO

F32 = MPS.MPSDataTypeFloat32

_KERNELS = r"""
#include <metal_stdlib>
using namespace metal;
static inline uint pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
static inline float softplus(float x) { return max(x, 0.0f) + log(1.0f + exp(-fabs(x))); }

// d = [priv size, state size, row stride of x]
kernel void prep(device const float* obs [[buffer(0)]], device float* priv_slot [[buffer(1)]], device float* state_slot [[buffer(2)]],
                 device float* x [[buffer(3)]], device const float* mean [[buffer(4)]], device const float* sdev [[buffer(5)]],
                 device const uint* d [[buffer(6)]], uint2 id [[thread_position_in_grid]]) {
  uint dp = d[0], ds = d[1], xs = d[2];
  float v = obs[id.y * dp + id.x];
  priv_slot[id.y * dp + id.x] = v;
  if (id.x < ds) {
    state_slot[id.y * ds + id.x] = v;
    x[id.y * xs + id.x] = (v - mean[id.x]) / sdev[id.x];
  }
}

// h <- swish(h + b), in place; d = [row stride of h]
kernel void swish(device float* h [[buffer(0)]], device const float* b [[buffer(1)]], device const uint* d [[buffer(2)]],
                  uint2 id [[thread_position_in_grid]]) {
  uint i = id.y * d[0] + id.x;
  float z = h[i] + b[id.x];
  h[i] = z / (1.0f + exp(-z));
}

// d = [action size, row stride of out]; s = [seed, global step]; f = [min std]
kernel void sample(device const float* out [[buffer(0)]], device const float* b [[buffer(1)]], device float* action [[buffer(2)]],
                   device float* raw_slot [[buffer(3)]], device float* logp_slot [[buffer(4)]], device const uint* d [[buffer(5)]],
                   device const uint* s [[buffer(6)]], device const float* f [[buffer(7)]], device float* action_slot [[buffer(8)]],
                   uint e [[thread_position_in_grid]]) {
  uint da = d[0], os = d[1];
  uint key = pcg(s[0] + 0x9E3779B9u * s[1]);
  float lp = 0.0f;
  for (uint j = 0; j < da; j += 2u) {
    uint h1 = pcg((e * da + j) ^ key), h2 = pcg(h1 + 0x85EBCA6Bu);  // two normals per hash pair (Box-Muller)
    float u1 = (float(h1 >> 8) + 0.5f) * (1.0f / 16777216.0f), u2 = (float(h2 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float r = sqrt(-2.0f * log(u1));
    float eps[2] = {r * cos(6.283185307179586f * u2), r * sin(6.283185307179586f * u2)};
    for (uint k = 0; k < 2u && j + k < da; k++) {
      uint jj = j + k;
      float loc = out[e * os + jj] + b[jj];
      float scale = softplus(out[e * os + da + jj] + b[da + jj]) + f[0];
      float raw = loc + scale * eps[k];
      float act = tanh(clamp(raw, -20.0f, 20.0f));  // Metal's tanh is NaN for large arguments; beyond 20 it is +-1 in float32
      action[e * da + jj] = act;
      action_slot[e * da + jj] = act;
      raw_slot[e * da + jj] = raw;
      lp += -0.5f * eps[k] * eps[k] - log(scale) - 0.9189385332046727f - 2.0f * (0.6931471805599453f - raw - softplus(-2.0f * raw));
    }
  }
  logp_slot[e] = lp;
}

// d = [columns of misc]
kernel void post(device const float* misc [[buffer(0)]], device float* reward [[buffer(1)]], device float* done [[buffer(2)]],
                 device float* trunc [[buffer(3)]], device float* log_slot [[buffer(4)]], device const uint* d [[buffer(5)]],
                 uint e [[thread_position_in_grid]]) {
  uint nm = d[0];
  reward[e] = misc[e * nm];
  done[e] = misc[e * nm + 1u] > 0.5f ? 1.0f : 0.0f;
  trunc[e] = misc[e * nm + 2u] > 0.5f ? 1.0f : 0.0f;
  for (uint k = 0; k < nm; k++) log_slot[e * nm + k] = misc[e * nm + k];
}
"""


class GpuRollout:
    def __init__(self, env: GpuDuckEnv, agent: PPO, learner: GraphLearner, seed: int = 0):
        assert env.device == "metal"
        self.env, self.agent, self.learner = env, agent, learner
        self.gpu = gpu = learner.gpu
        self.n, self.T = n, T = env.n, learner.T
        self.ds, self.dp, self.da = ds, dp, da = env.n_state_obs, env.n_priv_obs, agent.act_dim
        self.nm = nm = env.b["misc"].shape[1]
        self.seed, self.step = seed, 0
        self._pipe = {k: gpu.kernel(_KERNELS, k, fast_math=False).pipeline for k in ("prep", "swish", "sample", "post")}

        def matrix(rows, cols):
            rb = int(MPS.MPSMatrixDescriptor.rowBytesForColumns_dataType_(cols, F32))
            buf = gpu.buffer((rows, rb // 4))
            desc = MPS.MPSMatrixDescriptor.matrixDescriptorWithRows_columns_rowBytes_dataType_(rows, cols, rb, F32)
            return MPS.MPSMatrix.alloc().initWithBuffer_descriptor_(buf.mtl, desc), buf, rb // 4

        sizes = [ds] + [layer.out_features for layer in agent.policy.layers]
        self._x = matrix(n, ds)
        self._w, self._b, self._h, self._mm = [], [], [], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self._w.append(matrix(a, b))
            self._b.append(gpu.buffer((b,)))
            self._h.append(matrix(n, b))
            self._mm.append(MPS.MPSMatrixMultiplication.alloc().initWithDevice_transposeLeft_transposeRight_resultRows_resultColumns_interiorColumns_alpha_beta_(
                gpu.device, False, False, n, b, a, 1.0, 0.0))
        self._mean, self._std = gpu.buffer((ds,)), gpu.buffer((ds,))
        u32 = lambda *v: self._const(np.array(v, dtype=np.uint32))
        self._d_prep = u32(dp, ds, self._x[2])
        self._d_swish = [u32(h[2]) for h in self._h]
        self._d_sample = u32(da, self._h[-1][2])
        self._f_sample = self._const(np.array([agent.cfg.min_std], dtype=np.float32))
        self._d_post = u32(nm)
        self._steps = gpu.buffer((T, 2), np.uint32)  # per step: seed, global step (for the sampling noise)
        # reward, done and truncation live in GPU memory too; the learner reads them from here
        self._done, self._trunc = gpu.buffer((T, n)), gpu.buffer((T, n))
        learner.done, learner.truncation = self._done.np, self._trunc.np
        self._log = gpu.buffer((T, n, nm))
        self._actions = gpu.buffer((T, n, da))  # the actions taken (tanh of the stored pre-tanh ones)
        self.actions, self.log = self._actions.np, self._log.np
        self.sync_policy()

    def _const(self, arr):
        buf = self.gpu.buffer(arr.shape, arr.dtype)
        buf.np[:] = arr
        return buf

    def sync_policy(self) -> None:
        """Copy the agent's policy weights and observation normaliser into the GPU buffers."""
        for (_, wbuf, _), bbuf, layer in zip(self._w, self._b, self.agent.policy.layers):
            w = layer.weight.detach().cpu().numpy().T  # (in, out)
            wbuf.np[:, : w.shape[1]] = w
            bbuf.np[:] = layer.bias.detach().cpu().numpy()
        st = self.agent.stats_state
        self._mean.np[:], self._std.np[:] = st.mean.cpu().numpy(), st.std.cpu().numpy()

    def set_obs(self, obs: dict) -> None:
        """Start from these observations (after a reset; later ones are already in the environment's buffer)."""
        assert np.array_equal(obs["privileged_state"][:, : self.ds], obs["state"])
        self.env.b["obs"][:] = obs["privileged_state"]

    def _dispatch(self, cb, name, bufs, w, h=1):
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(self._pipe[name])
        for i, (buf, off) in enumerate(bufs):
            enc.setBuffer_offset_atIndex_(buf.mtl, off, i)
        enc.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(w, h, 1), Metal.MTLSizeMake(min(w, 32), 1, 1))
        enc.endEncoding()

    def run(self) -> dict:
        """One rollout of T steps. Fills the learner's buffers; returns the reward terms' means and the number of episode ends."""
        env, lr, n, T, ds, dp, da, nm = self.env, self.learner, self.n, self.T, self.ds, self.dp, self.da, self.nm
        B = lr._bufs
        self._steps.np[:, 0] = self.seed
        self._steps.np[:, 1] = self.step + np.arange(T)
        self.step += T
        obs_buf, act_buf, misc_buf = (env._bufs[i] for i in (9, 4, 10))
        cb = self.gpu.queue.commandBuffer()
        for t in range(T):
            self._dispatch(cb, "prep", [(obs_buf, 0), (B["obs_priv"], t * n * dp * 4), (B["obs_state"], t * n * ds * 4), (self._x[1], 0),
                                        (self._mean, 0), (self._std, 0), (self._d_prep, 0)], dp, n)
            left = self._x[0]
            for i, mm in enumerate(self._mm):
                mm.encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix_(cb, left, self._w[i][0], self._h[i][0])
                if i < len(self._mm) - 1:
                    self._dispatch(cb, "swish", [(self._h[i][1], 0), (self._b[i], 0), (self._d_swish[i], 0)], self._w[i][0].columns(), n)
                left = self._h[i][0]
            self._dispatch(cb, "sample", [(self._h[-1][1], 0), (self._b[-1], 0), (act_buf, 0), (B["raw_action"], t * n * da * 4),
                                          (B["log_prob"], t * n * 4), (self._d_sample, 0), (self._steps, t * 8), (self._f_sample, 0),
                                          (self._actions, t * n * da * 4)], n)
            enc = cb.computeCommandEncoder()  # the environment step
            enc.setComputePipelineState_(env._kernel.pipeline)
            for i, buf in enumerate(env._bufs):
                enc.setBuffer_offset_atIndex_(buf.mtl, 0, i)
            enc.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(n, 1, 1), Metal.MTLSizeMake(env._kernel.thread_width, 1, 1))
            enc.endEncoding()
            self._dispatch(cb, "post", [(misc_buf, 0), (B["reward"], t * n * 4), (self._done, t * n * 4), (self._trunc, t * n * 4),
                                        (self._log, t * n * nm * 4), (self._d_post, 0)], n)
        cb.commit()
        cb.waitUntilCompleted()
        if cb.error() is not None:
            raise RuntimeError(f"rollout failed: {cb.error()}")
        lr.last_next_priv[:] = env.b["obs"]
        log = self._log.np
        return {"reward_terms": log[:, :, 3 : 3 + len(REWARD_NAMES)].mean(axis=(0, 1)), "done_count": int(self._done.np.sum())}
