"""The PPO update as one MPSGraph: same maths as ``PPO.update``, one GPU graph run per SGD step.

``PPO.update`` issues a few hundred small PyTorch operations per minibatch
step, and on the Apple GPU each is its own graph execution. Here the whole
step (gather the minibatch, both networks forward, GAE, the loss, both
backward passes, gradient clipping, Adam) is a single graph built once, so a
step is one call, and the rollout is read straight from shared memory:

    learner = GraphLearner(agent, T, n)        # agent: the PyTorch PPO (weights, normaliser, acting)
    learner.obs_state[t] = ...                 # numpy views of GPU memory, time-major (T, n, ...)
    losses = learner.update()                  # one PPO update; writes the new weights back into agent

MPSGraph has no stop-gradient, so the backward pass is written out: closed
forms for the loss's derivative with respect to each network's output (the
value network's is -(vs - v) / 2N with vs held fixed), then four lines per
layer. tests/test_graph_ppo.py checks losses, gradients and updated weights
against the PyTorch implementation.
"""

from __future__ import annotations

import math

import MetalPerformanceShaders as MPS
import MetalPerformanceShadersGraph as MG
import numpy as np
import torch
from Foundation import NSData

from metal_mjx.gpu import GPU

from .ppo import PPO

F32, I32 = MPS.MPSDataTypeFloat32, MPS.MPSDataTypeInt32
_LOG_2PI = math.log(2.0 * math.pi)
_LOG_2 = math.log(2.0)

_NOISE = r"""
#include <metal_stdlib>
using namespace metal;
static inline uint pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
// standard normal samples (Box-Muller on hashed counters); thread i writes out[2 i] and out[2 i + 1]
kernel void fill_normal(device float* out [[buffer(0)]], device const uint* seed [[buffer(1)]], uint id [[thread_position_in_grid]]) {
  uint a = pcg(id ^ pcg(seed[0] + 0x9E3779B9u * seed[1]));
  uint b = pcg(a + 0x85EBCA6Bu);
  float u1 = (float(a >> 8) + 0.5f) * (1.0f / 16777216.0f);
  float u2 = (float(b >> 8) + 0.5f) * (1.0f / 16777216.0f);
  float r = sqrt(-2.0f * log(u1));
  out[2 * id] = r * cos(6.283185307179586f * u2);
  out[2 * id + 1] = r * sin(6.283185307179586f * u2);
}
"""


class _Ops:
    """Short names for MPSGraph operations."""

    def __init__(self, g):
        self.g = g

    def const(self, x, shape=None):
        if shape is None:
            return self.g.constantWithScalar_dataType_(float(x), F32)
        return self.g.constantWithScalar_shape_dataType_(float(x), list(shape), F32)

    def add(self, a, b):
        return self.g.additionWithPrimaryTensor_secondaryTensor_name_(a, b, None)

    def sub(self, a, b):
        return self.g.subtractionWithPrimaryTensor_secondaryTensor_name_(a, b, None)

    def mul(self, a, b):
        return self.g.multiplicationWithPrimaryTensor_secondaryTensor_name_(a, b, None)

    def div(self, a, b):
        return self.g.divisionWithPrimaryTensor_secondaryTensor_name_(a, b, None)

    def scale(self, a, k):
        return self.mul(a, self.const(k))

    def shift(self, a, k):
        return self.add(a, self.const(k))

    def matmul(self, a, b):
        return self.g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(a, b, None)

    def T(self, a, d0=0, d1=1):
        return self.g.transposeTensor_dimension_withDimension_name_(a, d0, d1, None)

    def reshape(self, a, shape):
        return self.g.reshapeTensor_withShape_name_(a, list(shape), None)

    def gather(self, data, idx, axis):
        return self.g.gatherWithUpdatesTensor_indicesTensor_axis_batchDimensions_name_(data, idx, axis, 0, None)

    def concat(self, ts, dim):
        return self.g.concatTensors_dimension_name_(list(ts), dim, None)

    def slice(self, a, dim, start, length):
        return self.g.sliceTensor_dimension_start_length_name_(a, dim, start, length, None)

    def sum(self, a, axes=None):
        return self.g.reductionSumWithTensor_axes_name_(a, axes, None)

    def mean(self, a, axes=None):
        if axes is None:
            axes = list(range(len(a.shape())))
        return self.g.meanOfTensor_axes_name_(a, axes, None)

    def square(self, a):
        return self.g.squareWithTensor_name_(a, None)

    def sqrt(self, a):
        return self.g.squareRootWithTensor_name_(a, None)

    def exp(self, a):
        return self.g.exponentWithTensor_name_(a, None)

    def log(self, a):
        return self.g.logarithmWithTensor_name_(a, None)

    def abs(self, a):
        return self.g.absoluteWithTensor_name_(a, None)

    def sigmoid(self, a):
        return self.g.sigmoidWithTensor_name_(a, None)

    def minimum(self, a, b):
        return self.g.minimumWithPrimaryTensor_secondaryTensor_name_(a, b, None)

    def maximum(self, a, b):
        return self.g.maximumWithPrimaryTensor_secondaryTensor_name_(a, b, None)

    def clamp(self, a, lo, hi):
        return self.g.clampWithTensor_minValueTensor_maxValueTensor_name_(a, self.const(lo), self.const(hi), None)

    def softplus(self, a):  # log(1 + exp(a)), stable for large |a|
        return self.add(self.maximum(a, self.const(0.0)), self.log(self.shift(self.exp(self.scale(self.abs(a), -1.0)), 1.0)))

    def tanh_ldj(self, x):  # log |d tanh(x) / dx| = 2 (log 2 - x - softplus(-2 x))
        return self.scale(self.sub(self.sub(self.const(_LOG_2), x), self.softplus(self.scale(x, -2.0))), 2.0)

    def placeholder(self, shape, dtype=F32, name=None):
        return self.g.placeholderWithShape_dataType_name_(list(shape), dtype, name)

    def variable(self, arr, name=None):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        return self.g.variableWithData_shape_dataType_name_(NSData.dataWithBytes_length_(arr.tobytes(), arr.nbytes), list(arr.shape), F32, name)

    def assign(self, var, value):
        return self.g.assignVariable_withValueOfTensor_name_(var, value, None)


def _read(tensor_data) -> np.ndarray:
    out = np.zeros([int(x) for x in tensor_data.shape()], dtype=np.float32)
    tensor_data.mpsndarray().readBytes_strideBytes_(out, None)
    return out


class GraphLearner:
    def __init__(self, agent: PPO, T: int, n: int, gpu: GPU | None = None, seed: int = 0, chunks: int = 8):
        cfg = agent.cfg
        self.agent, self.cfg, self.T, self.n = agent, cfg, T, n
        self.B = B = cfg.batch_size
        self.steps_per_update = S = cfg.num_updates_per_batch * cfg.num_minibatches
        assert cfg.num_minibatches * B <= n, "minibatches must fit in the batch of environments"
        assert cfg.kl_target == 0, "the graph learner has a fixed learning rate"
        ds, dp = agent.stats_state.mean.shape[0], agent.stats_priv.mean.shape[0]
        da = agent.act_dim
        self.gpu = gpu or GPU()
        self.gdev = MG.MPSGraphDevice.deviceWithMTLDevice_(self.gpu.device)
        self.rng = np.random.default_rng(seed)
        self.seed, self.updates, self.t = seed, 0, 0
        self.policy_gate = 1.0  # 0: only the critic learns (duck/train.py --critic-warmup)
        self.batched = True  # encode a whole pass over the data into one command buffer (no wait between steps)

        # the rollout, time-major, in memory shared with the GPU
        buf = self.gpu.buffer
        self._bufs = dict(
            obs_state=buf((T, n, ds)), obs_priv=buf((T, n, dp)), last_next_priv=buf((n, dp)), raw_action=buf((T, n, da)),
            log_prob=buf((T, n)), reward=buf((T, n)), mask=buf((T, n)), cont=buf((T, n)), gae_A=buf((n, T, T)),
            noise=buf((S, T * B, da)),
        )
        for k, b in self._bufs.items():
            setattr(self, k, b.np)
        self.done = np.zeros((T, n), dtype=np.float32)
        self.truncation = np.zeros((T, n), dtype=np.float32)
        self._noise_seed = buf((2,), np.uint32)
        self._noise_kernel = self.gpu.kernel(_NOISE, "fill_normal")

        self.g = g = MG.MPSGraph.alloc().init()
        o = self.o = _Ops(g)
        ph = {k: o.placeholder(b.shape, name=k) for k, b in self._bufs.items()}
        stats = {k: o.placeholder((1, d), name=k) for k, d in (("mean_s", ds), ("std_s", ds), ("mean_p", dp), ("std_p", dp))}
        idx = o.placeholder((B,), I32, "idx")
        step = o.placeholder((1,), I32, "step")
        hyp = o.placeholder((4,), name="hyp")  # Adam step sizes c1 = lr / (1 - beta1^t), c2 = 1 / sqrt(1 - beta2^t); reset flag; policy gate
        self._ph, self._stats_ph, self._step_ph = ph, stats, (idx, step, hyp)
        N = T * B

        # ---- parameters: weights stored as (in, out), biases as (1, out); the Adam moments are one flat
        # vector over all of them, so clipping and Adam are a handful of operations (each graph
        # operation costs a few microseconds whatever its size)
        self.nets, self.params, self._shapes = {}, [], []
        for tag, net in (("policy", agent.policy), ("value", agent.value)):
            layers = []
            for i, layer in enumerate(net.layers):
                W = o.variable(layer.weight.detach().cpu().numpy().T, f"{tag}_W{i}")
                b = o.variable(layer.bias.detach().cpu().numpy()[None, :], f"{tag}_b{i}")
                layers.append((W, b))
                self.params += [W, b]
                self._shapes += [tuple(int(x) for x in W.shape()), tuple(int(x) for x in b.shape())]
            self.nets[tag] = layers
        self.P = P = sum(a_ * b_ for a_, b_ in self._shapes)
        self.moments = (o.variable(np.zeros(P)), o.variable(np.zeros(P)))

        def forward(x, layers):
            acts = []  # per hidden layer: (input, pre-activation, sigmoid)
            for i, (W, b) in enumerate(layers):
                z = o.add(o.matmul(x, W), b)
                if i < len(layers) - 1:
                    s = o.sigmoid(z)
                    acts.append((x, z, s))
                    x = o.mul(z, s)  # swish
                else:
                    acts.append((x, z, None))
            return z, acts

        def weight_grad(a, delta):
            """a' delta, summed over row chunks (one batched product is faster than one tall one)."""
            rows, ka, kd = (int(v) for v in (a.shape()[0], a.shape()[1], delta.shape()[1]))
            if chunks > 1 and rows % chunks == 0:
                a3 = o.T(o.reshape(a, (chunks, rows // chunks, ka)), 1, 2)
                return o.reshape(o.sum(o.matmul(a3, o.reshape(delta, (chunks, rows // chunks, kd))), [0]), (ka, kd))
            return o.matmul(o.T(a), delta)

        def backward(delta, layers, acts):
            grads = [None] * len(layers)
            for i in range(len(layers) - 1, -1, -1):
                a_in = acts[i][0]
                grads[i] = (weight_grad(a_in, delta), o.sum(delta, [0]))
                if i > 0:
                    _, z, s = acts[i - 1]
                    dswish = o.mul(s, o.shift(o.mul(z, o.sub(o.const(1.0), s)), 1.0))
                    delta = o.mul(o.matmul(delta, o.T(layers[i][0])), dswish)
            return [t for wb in grads for t in wb]

        # ---- the minibatch: environments idx, every time step
        raw_s = o.reshape(o.gather(ph["obs_state"], idx, 1), (N, ds))
        os_ = o.div(o.sub(raw_s, stats["mean_s"]), stats["std_s"])
        op_ = o.reshape(o.gather(ph["obs_priv"], idx, 1), (N, dp))
        op_ = o.div(o.sub(o.concat([op_, o.gather(ph["last_next_priv"], idx, 0)], 0), stats["mean_p"]), stats["std_p"])
        ra = o.reshape(o.gather(ph["raw_action"], idx, 1), (N, da))
        old_logp = o.gather(ph["log_prob"], idx, 1)  # (T, B)
        rw, mk, ct = (o.gather(ph[k], idx, 1) for k in ("reward", "mask", "cont"))
        A = o.gather(ph["gae_A"], idx, 0)  # (B, T, T)
        noise = o.reshape(o.gather(ph["noise"], step, 0), (N, da))

        pol_out, pol_acts = forward(os_, self.nets["policy"])
        val_out, val_acts = forward(op_, self.nets["value"])  # rows N.. are the bootstrap states
        loc = o.slice(pol_out, 1, 0, da)
        scale = o.shift(o.softplus(o.slice(pol_out, 1, da, da)), cfg.min_std)
        if cfg.mirror:  # what it would do in the mirrored situation, in the mirror (duck/mirror.py); no gradient through it
            from .mirror import action_mirror, obs_mirror

            def exchange(perm, sign):
                m = np.zeros((len(perm), len(perm)), dtype=np.float32)
                m[perm, np.arange(len(perm))] = sign
                return o.variable(m)

            self._mirrors = exchange(*obs_mirror(ds)), exchange(*action_mirror())
            mir_out, _ = forward(o.div(o.sub(o.matmul(raw_s, self._mirrors[0]), stats["mean_s"]), stats["std_s"]), self.nets["policy"])
            lopsided = o.sub(loc, o.matmul(o.slice(mir_out, 1, 0, da), self._mirrors[1]))
        values = o.reshape(o.slice(val_out, 0, 0, N), (T, B))
        bootstrap = o.reshape(o.slice(val_out, 0, N, B), (1, B))

        # ---- GAE with the current value network (brax compute_gae), time-major
        def shifted(v):  # v[t + 1], with the bootstrap value after the last step
            return o.concat([o.slice(v, 0, 1, T - 1), bootstrap], 0)

        deltas = o.mul(o.sub(o.add(rw, o.mul(ct, shifted(values))), values), mk)
        acc = o.reshape(o.matmul(A, o.reshape(o.T(deltas), (B, T, 1))), (B, T))
        vs = o.add(o.T(acc), values)
        adv = o.mul(o.sub(o.add(rw, o.mul(ct, shifted(vs))), values), mk)
        if cfg.reward_scaling != 1.0:
            raise NotImplementedError("reward_scaling other than 1")
        if cfg.normalize_advantage:
            centered = o.sub(adv, o.mean(adv))
            adv = o.div(centered, o.shift(o.sqrt(o.mean(o.square(centered))), 1e-8))

        # ---- losses (brax compute_ppo_loss)
        normal = o.sub(o.sub(o.scale(o.square(o.div(o.sub(ra, loc), scale)), -0.5), o.log(scale)), o.const(0.5 * _LOG_2PI))
        new_logp = o.reshape(o.sum(o.sub(normal, o.tanh_ldj(ra)), [1]), (T, B))
        rho = o.exp(o.sub(new_logp, old_logp))
        eps = cfg.clipping_epsilon
        surrogate = o.minimum(o.mul(rho, adv), o.mul(o.clamp(rho, 1.0 - eps, 1.0 + eps), adv))
        policy_loss = o.scale(o.mean(surrogate), -1.0)
        sample = o.add(loc, o.mul(scale, noise))
        entropy = o.mean(o.sum(o.add(o.shift(o.log(scale), 0.5 + 0.5 * _LOG_2PI), o.tanh_ldj(sample)), [1]))
        v_err = o.sub(vs, values)
        v_loss = o.scale(o.mean(o.square(v_err)), 0.25)
        _actor_loss = o.sub(policy_loss, o.scale(entropy, cfg.entropy_cost))

        # ---- gradients, written out. With z = (a - loc) / scale and w = d surrogate / d log-prob:
        #   d log-prob / d loc = z / scale,  d log-prob / d scale = (z^2 - 1) / scale
        #   d entropy / d loc = -2 tanh(sample),  d entropy / d scale = 1 / scale - 2 tanh(sample) noise
        # The clipped surrogate passes gradient where rho adv <= clip(rho) adv (PyTorch's minimum/clamp rules).
        zed = o.div(o.sub(ra, loc), scale)
        pass_ = g.lessThanOrEqualToWithPrimaryTensor_secondaryTensor_name_(o.mul(rho, adv), o.mul(o.clamp(rho, 1.0 - eps, 1.0 + eps), adv), None)
        wgt = g.selectWithPredicateTensor_truePredicateTensor_falsePredicateTensor_name_(pass_, o.mul(rho, adv), o.const(0.0, (T, B)), None)
        wgt = o.reshape(wgt, (N, 1))
        th = o.scale(g.tanhWithTensor_name_(sample, None), -2.0)
        ent_c = cfg.entropy_cost
        g_loc = o.scale(o.add(o.mul(wgt, o.div(zed, scale)), o.scale(th, ent_c)), -1.0 / N)
        g_scale = o.scale(
            o.add(o.mul(wgt, o.div(o.shift(o.square(zed), -1.0), scale)), o.scale(o.add(o.div(o.const(1.0), scale), o.mul(th, noise)), ent_c)),
            -1.0 / N,
        )
        if cfg.mirror:
            g_loc = o.add(g_loc, o.scale(lopsided, 2.0 * cfg.mirror / N))
        d_pol = o.concat([g_loc, o.mul(g_scale, o.sigmoid(o.slice(pol_out, 1, da, da)))], 1)
        d_pol = o.mul(d_pol, o.slice(hyp, 0, 3, 1))
        d_val = o.concat([o.reshape(o.scale(v_err, -0.5 / N), (N, 1)), o.const(0.0, (B, 1))], 0)
        grads = backward(d_pol, self.nets["policy"], pol_acts) + backward(d_val, self.nets["value"], val_acts)
        grads = [o.reshape(gr, shape) for gr, shape in zip(grads, self._shapes)]
        gflat = o.concat([o.reshape(gr, (shape[0] * shape[1],)) for gr, shape in zip(grads, self._shapes)], 0)
        sq = o.sum(o.square(gflat))
        clip = o.minimum(o.const(1.0), o.div(o.const(cfg.max_grad_norm), o.shift(o.sqrt(sq), 1e-6)))  # clip_grad_norm_

        # ---- Adam (PyTorch's form), and running sums of the reported losses
        c1, c2, reset = (o.slice(hyp, 0, i, 1) for i in range(3))
        m, v = self.moments
        gflat = o.mul(gflat, clip)
        m2 = o.add(o.scale(m, 0.9), o.scale(gflat, 0.1))
        v2 = o.add(o.scale(v, 0.999), o.scale(o.square(gflat), 0.001))
        upd = o.div(o.mul(m2, c1), o.shift(o.mul(o.sqrt(v2), c2), 1e-8))
        self._ops = [o.assign(m, m2), o.assign(v, v2)]
        off = 0
        for p_, shape in zip(self.params, self._shapes):
            size = shape[0] * shape[1]
            self._ops.append(o.assign(p_, o.sub(p_, o.reshape(o.slice(upd, 0, off, size), shape))))
            off += size
        self._acc = o.variable(np.zeros(3))
        parts = o.concat([o.reshape(t, (1,)) for t in (policy_loss, v_loss, entropy)], 0)
        self._ops.append(o.assign(self._acc, o.add(o.mul(self._acc, o.sub(o.const(1.0), reset)), parts)))
        self._parts = parts
        self._grad_tensors = grads
        self._stages = {  # scalars that need the graph up to a stage (for profiling)
            "gather": o.add(o.add(o.sum(os_), o.sum(op_)), o.add(o.sum(A), o.sum(noise))),
            "forward": o.add(o.sum(pol_out), o.sum(val_out)),
            "loss": o.sum(parts),
            "backward": sq,
        }

        # ---- normaliser sums: sum(x - mean) and sum((x - mean)^2) over the rollout
        self._stat_out = []
        for key, mean in (("obs_state", stats["mean_s"]), ("obs_priv", stats["mean_p"])):
            d = o.sub(ph[key], o.reshape(mean, (1, 1, int(mean.shape()[1]))))
            self._stat_out += [o.sum(d, [0, 1]), o.sum(o.square(d), [0, 1])]

        self._read_params = [g.readVariable_name_(p_, None) for p_ in self.params]
        self._read_moments = [g.readVariable_name_(t, None) for t in self.moments]
        self._set_ph = [o.placeholder(shape) for shape in self._shapes] + [o.placeholder((P,)), o.placeholder((P,))]
        self._set_ops = [o.assign(var, ph_) for var, ph_ in zip(self.params + [m, v], self._set_ph)]
        self._big = {ph[k]: MG.MPSGraphTensorData.alloc().initWithMTLBuffer_shape_dataType_(b.mtl, list(b.shape), F32) for k, b in self._bufs.items()}
        self._feeds = dict(self._big)

    # ------------------------------------------------------------------ helpers

    def _td(self, arr, dtype=F32):
        arr = np.ascontiguousarray(arr, dtype=np.float32 if dtype == F32 else np.int32)
        return MG.MPSGraphTensorData.alloc().initWithDevice_data_shape_dataType_(
            self.gdev, NSData.dataWithBytes_length_(arr.tobytes(), arr.nbytes), list(arr.shape), dtype
        )

    def _run(self, feeds, targets, ops=None):
        return self.g.runWithMTLCommandQueue_feeds_targetTensors_targetOperations_(self.gpu.queue, feeds, targets, ops)

    def set_stats(self) -> None:
        """Feed the agent's current observation normaliser."""
        a = self.agent
        for key, st in (("s", a.stats_state), ("p", a.stats_priv)):
            self._feeds[self._stats_ph["mean_" + key]] = self._td(st.mean.cpu().numpy()[None, :])
            self._feeds[self._stats_ph["std_" + key]] = self._td(st.std.cpu().numpy()[None, :])

    def fill_noise(self) -> None:
        self._noise_seed.np[:] = (self.seed, self.updates)
        self._noise_kernel.run([self._bufs["noise"], self._noise_seed], self.noise.size // 2)

    def step(self, idx: np.ndarray, step: int, reset: bool = False, targets=None, into=None):
        """One SGD step on the environments ``idx``, with the noise of row ``step``. With ``into``
        (an MPSCommandBuffer) the step is only encoded; it runs when that buffer is committed."""
        self.t += 1
        lr = self.cfg.learning_rate
        hyp = np.array([lr / (1.0 - 0.9**self.t), 1.0 / math.sqrt(1.0 - 0.999**self.t), 1.0 if reset else 0.0, self.policy_gate])
        i_ph, s_ph, h_ph = self._step_ph
        feeds = dict(self._feeds)
        feeds[i_ph], feeds[s_ph], feeds[h_ph] = self._td(idx, I32), self._td(np.array([step]), I32), self._td(hyp)
        if into is not None:
            return self.g.encodeToCommandBuffer_feeds_targetTensors_targetOperations_executionDescriptor_(
                into, feeds, targets or [self._parts], self._ops, None
            )
        return self._run(feeds, targets or [self._parts], self._ops)

    def let_policy_learn(self) -> None:
        """End of the critic's head start: Adam begins afresh, or its bias correction (long spent) would let the policy's
        first steps be three times too long."""
        self.policy_gate, self.t = 1.0, 0
        self._set(len(self.params), [np.zeros(self.P, dtype=np.float32)] * 2)

    def command_buffer(self):
        return MPS.MPSCommandBuffer.commandBufferFromCommandQueue_(self.gpu.queue)

    def read_params(self) -> list[np.ndarray]:
        """Weights (in, out) and biases (1, out), layer by layer, policy then value."""
        res = self._run({}, self._read_params)
        return [_read(res.objectForKey_(t)) for t in self._read_params]

    def _set(self, first: int, arrays: list) -> None:
        """Assign variables first, first + 1, ... of (parameters, m, v)."""
        feeds = {self._set_ph[first + i]: self._td(a) for i, a in enumerate(arrays)}
        self._run(feeds, [self._read_moments[0]], self._set_ops[first : first + len(arrays)])

    def to_agent(self) -> None:
        """Copy the graph's weights into the PyTorch networks."""
        arrays = iter(self.read_params())
        with torch.no_grad():
            for net in (self.agent.policy, self.agent.value):
                for layer in net.layers:
                    layer.weight.copy_(torch.from_numpy(next(arrays).T.copy()))
                    layer.bias.copy_(torch.from_numpy(next(arrays)[0].copy()))

    def from_agent(self) -> None:
        """Copy the PyTorch networks' weights into the graph (after loading a checkpoint)."""
        self._set(0, [arr for net in (self.agent.policy, self.agent.value) for layer in net.layers
                      for arr in (layer.weight.detach().cpu().numpy().T, layer.bias.detach().cpu().numpy()[None, :])])

    def opt_state(self) -> dict:
        res = self._run({}, self._read_moments)
        return {"t": self.t, "updates": self.updates, "moments": [_read(res.objectForKey_(t)).reshape(-1) for t in self._read_moments]}

    def load_opt_state(self, d: dict) -> None:
        self.t, self.updates = d["t"], d["updates"]
        self._set(len(self.params), list(d["moments"]))

    def prepare(self) -> None:
        """Episode-end masks and the GAE operator of the rollout in the buffers (from done, truncation)."""
        cfg, T = self.cfg, self.T
        termination = self.done * (1.0 - self.truncation)
        self.mask[:] = 1.0 - self.truncation
        self.cont[:] = cfg.discounting * (1.0 - termination)
        # the linear map from TD errors to GAE sums (ppo.gae_operator)
        c = cfg.discounting * cfg.gae_lambda * (1.0 - termination) * self.mask
        A = self.gae_A
        A[:] = 0.0
        for t in range(T - 1, -1, -1):
            if t + 1 < T:
                A[:, t, :] = c[t][:, None] * A[:, t + 1, :]
            A[:, t, t] = 1.0

    # ------------------------------------------------------------------- update

    def update(self) -> dict[str, float]:
        """One PPO update from the rollout in the buffers (``PPO.update``)."""
        cfg, a, T, n = self.cfg, self.agent, self.T, self.n
        # brax updates the normaliser with the new batch before the SGD steps
        self.set_stats()
        res = self._run(self._feeds, self._stat_out)
        sums = [_read(res.objectForKey_(t)).reshape(-1) for t in self._stat_out]
        for st, s1, s2 in ((a.stats_state, sums[0], sums[1]), (a.stats_priv, sums[2], sums[3])):
            st.update_from_sums(T * n, s1, s2)
        self.set_stats()
        self.prepare()
        self.fill_noise()
        self.updates += 1
        B, k = self.B, 0
        for _ in range(cfg.num_updates_per_batch):
            perm = self.rng.permutation(n)[: cfg.num_minibatches * B].astype(np.int32)
            cb = self.command_buffer() if self.batched else None  # one pass over the data per command buffer
            for i in range(cfg.num_minibatches):
                self.step(perm[i * B : (i + 1) * B], k, reset=(k == 0), targets=[self._acc_read()], into=cb)
                k += 1
            if cb is not None:
                cb.commit()
                cb.waitUntilCompleted()
        acc = _read(self._run({}, [self._acc_read()]).objectForKey_(self._acc_read())) / k
        self.to_agent()
        return {"policy_loss": float(acc[0]), "v_loss": float(acc[1]), "entropy": float(acc[2]), "lr": cfg.learning_rate}

    def _acc_read(self):
        if not hasattr(self, "_acc_r"):
            self._acc_r = self.g.readVariable_name_(self._acc, None)
        return self._acc_r
