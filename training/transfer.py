"""Test a graph-to-rollout copy against the normal graph → Torch → rollout path.

Keep the exact MPSGraph and physics. Inside the temporary scope the graph owns
the latest network. Exit the scope before evaluating, exporting or forking.
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from training import fork as branch
from training.trainer import WORK, iterate, prepare


def copy_policy(roll, params):
    if len(roll._w) != len(roll._b) or len(params) != len(roll._w) * 2:
        raise ValueError("Wrong policy layer count")
    for i, ((_, weights, stride), bias) in enumerate(zip(roll._w, roll._b)):
        w, b = params[2 * i : 2 * i + 2]
        width = bias.np.size
        if (
            w.shape != (weights.np.shape[0], width)
            or b.shape != (1, width)
            or weights.np.shape[1] != stride
            or width > stride
        ):
            raise ValueError("Policy matrix layout changed")
        np.copyto(weights.np[:, :width], w, casting="no")
        np.copyto(bias.np, b[0], casting="no")
    stats = roll.agent.stats_state
    roll._mean.np[:] = stats.mean.cpu().numpy()
    roll._std.np[:] = stats.std.cpu().numpy()


@contextmanager
def direct(roll):
    from duck.graph_ppo import _read

    learner = roll.learner
    if list(learner.nets) != ["policy", "value"]:
        raise ValueError("Unexpected parameter order")
    tensors = learner._read_params[: 2 * len(learner.nets["policy"])]

    def refresh():
        res = learner._run({}, tensors)
        copy_policy(roll, [_read(res.objectForKey_(t)) for t in tensors])

    try:
        with (
            patch.object(learner, "to_agent", lambda: None),
            patch.object(roll, "sync_policy", refresh),
        ):
            yield
    finally:
        learner.to_agent()
        roll.sync_policy()


def advantage(learner):
    """Construct the same float32 forward-return weights between episode ends."""
    cfg, steps = learner.cfg, learner.T
    done, cut = learner.done, learner.truncation
    if done.dtype != np.float32 or cut.dtype != np.float32:
        raise ValueError("Expected float32 flags")
    if not np.all(((done == 0) | (done == 1)) & ((cut == 0) | (cut == 1))):
        raise ValueError("Non-binary episode flag")
    learner.mask[:] = 1.0 - cut
    termination = done * learner.mask
    learner.cont[:] = cfg.discounting * (1.0 - termination)
    # Use the same descending recurrence. Powers or a float64 intermediate
    # would round differently. Copy once then clear all paths crossing a reset.
    template = np.eye(steps, dtype=np.float32)
    discount = np.float32(cfg.discounting * cfg.gae_lambda)
    for t in reversed(range(steps - 1)):
        template[t, t + 1 :] = discount * template[t + 1, t + 1 :]
    learner.gae_A[:] = template
    for t in range(steps - 1):
        ends = np.flatnonzero((done[t] == 1) | (cut[t] == 1))
        if ends.size:
            learner.gae_A[ends, : t + 1, t + 1 :] = 0.0


def pipelined_update(la):
    """Same step graph and permutation order. Let Metal serialize the passes."""
    from duck.graph_ppo import _read

    cfg, a = la.cfg, la.agent
    la.set_stats()
    res = la._run(la._feeds, la._stat_out)
    sums = [_read(res.objectForKey_(t)).reshape(-1) for t in la._stat_out]
    for st, s1, s2 in ((a.stats_state, *sums[:2]), (a.stats_priv, *sums[2:])):
        st.update_from_sums(la.T * la.n, s1, s2)
    la.set_stats()
    advantage(la)
    la.fill_noise()
    la.updates += 1
    k = 0
    pending = []
    try:
        for _ in range(cfg.num_updates_per_batch):
            perm = la.rng.permutation(la.n)[: cfg.num_minibatches * la.B].astype(
                np.int32
            )
            cb = la.command_buffer()
            for i in range(cfg.num_minibatches):
                la.step(
                    perm[i * la.B : (i + 1) * la.B],
                    k,
                    reset=(k == 0),
                    targets=[la._acc_read()],
                    into=cb,
                )
                k += 1
            cb.commit()
            pending.append(cb)
    finally:
        for cb in pending:
            cb.waitUntilCompleted()
    for cb in pending:
        if cb.error() is not None:
            raise RuntimeError(f"Metal command failed: {cb.error()}")
    acc = _read(la._run({}, [la._acc_read()]).objectForKey_(la._acc_read())) / k
    return {
        "policy_loss": float(acc[0]),
        "v_loss": float(acc[1]),
        "entropy": float(acc[2]),
        "lr": cfg.learning_rate,
    }


@contextmanager
def pipeline(roll):
    with (
        direct(roll),
        patch.object(roll.learner, "update", lambda: pipelined_update(roll.learner)),
    ):
        yield


def measure(folder: Path, count=12):
    if not 1 <= count <= 100:
        raise ValueError("Expected between 1 and 100 updates per trial")
    folder.mkdir(parents=True, exist_ok=False)
    roll, evaluation, meta = prepare()
    try:
        warm = meta["warm"]
        for _ in range(warm + 2):
            iterate(roll, warm)
        split = branch.Fork(roll, evaluation)
        results = []
        modes = {
            "base": lambda _: nullcontext(),
            "direct": direct,
            "pipeline": pipeline,
        }
        for mode in ("base", "direct", "pipeline", "pipeline", "direct", "base"):
            split.restore()
            start = perf_counter()
            with modes[mode](roll):
                rows = [iterate(roll, warm) for _ in range(count)]
            elapsed = perf_counter() - start
            hashes = branch.check_state(roll, evaluation)
            hashes["trajectory"] = branch.fingerprint(branch.learning(rows))
            hashes["rollout"] = branch.fingerprint(
                (
                    roll.actions,
                    roll.log,
                    roll._mean.np,
                    roll._std.np,
                    [(w[1].np[:, : b.np.size], b.np) for w, b in zip(roll._w, roll._b)],
                )
            )
            hashes["last_training_buffers"] = branch.fingerprint(
                {k: v.np for k, v in roll.learner._bufs.items()}
            )
            same = not results or hashes == results[0]["hashes"]
            results.append(
                {
                    "mode": mode,
                    "elapsed_s": elapsed,
                    "hashes": hashes,
                    "equal": same,
                    "rows": rows,
                }
            )
            (folder / "results.json").write_text(
                json.dumps({"meta": meta, "runs": results}, indent=2, allow_nan=False)
            )
            print("mode", mode, elapsed, "same", same, flush=True)
            if not same:
                raise ValueError(
                    [k for k in hashes if hashes[k] != results[0]["hashes"][k]]
                )
    finally:
        roll.env.close()
        evaluation.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=WORK / "transfer")
    p.add_argument("--count", type=int, default=12)
    a = p.parse_args()
    measure(a.out, a.count)
