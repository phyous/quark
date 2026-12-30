"""Branch a running Metal duck trainer, checking the complete training state.

The fork is scoped to one live learner and one unmodified recipe. Only the
learning rate of updates after the fork may change. No pickle import or
replacement of published weights, no replay for a new seed or terrain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from training.trainer import digest, iterate, prepare


def arrays(obj):
    """The kernel sees all these buffers, including warm starts, terrain and RNGs."""
    return {k: v.copy() for k, v in obj.b.items()}


def streams(obj):
    return {
        k: deepcopy(v.bit_generator.state)
        for k, v in vars(obj).items()
        if isinstance(v, np.random.Generator)
    }


def restore_world(obj, state):
    data, rng = state
    if set(obj.b) != set(data) or set(streams(obj)) != set(rng):
        raise ValueError("World schema changed")
    if any(
        a.shape != obj.b[name].shape or a.dtype != obj.b[name].dtype
        for name, a in data.items()
    ):
        raise ValueError("World buffer shape or type changed")
    for name, a in data.items():
        np.copyto(obj.b[name], a, casting="no")
    for key, value in rng.items():
        getattr(obj, key).bit_generator.state = deepcopy(value)


class Fork:
    """Capture at an update boundary after policy sync and before any scheduled evaluation."""

    def __init__(self, roll, evaluation):
        import torch

        torch.mps.synchronize()
        la = roll.learner
        self.worlds = [
            (obj, (arrays(obj), streams(obj))) for obj in (roll.env, evaluation)
        ]
        self.roll = roll
        self.step = roll.step
        self.agent = deepcopy(roll.agent.state_dict())
        self.adam = deepcopy(la.opt_state())
        self.shuffle = deepcopy(la.rng.bit_generator.state)
        self.gate = la.policy_gate
        self.rate = la.cfg.learning_rate
        self.it = la.updates
        self.bytes = sum(
            a.nbytes for _, (data, _) in self.worlds for a in data.values()
        )

    def restore(self, rate=None):
        import torch

        rate = self.rate if rate is None else rate
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid learning rate")
        torch.mps.synchronize()
        roll = self.roll
        la = roll.learner
        for obj, state in self.worlds:
            restore_world(obj, state)
        roll.agent.load_state_dict(deepcopy(self.agent))
        la.from_agent()
        la.load_opt_state(self.adam)
        la.rng.bit_generator.state = deepcopy(self.shuffle)
        la.policy_gate = self.gate
        la.cfg.learning_rate = rate
        roll.step = self.step
        roll.sync_policy()
        torch.mps.synchronize()


def fingerprint(tree):
    h = hashlib.sha256()

    def visit(item):
        if isinstance(item, dict):
            for key in sorted(item):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            for v in item:
                visit(v)
        elif isinstance(item, np.ndarray):
            h.update(str((item.dtype, item.shape)).encode())
            h.update(np.ascontiguousarray(item).view(np.uint8))
        elif hasattr(item, "detach"):
            visit(item.detach().cpu().numpy())
        else:
            h.update((repr(item) + "\n").encode())

    visit(tree)
    return h.hexdigest()


def check_state(roll, evaluation):
    la = roll.learner
    return {
        name: fingerprint(obj)
        for name, obj in (
            ("training_world", (roll.env.b, streams(roll.env))),
            ("evaluation_world", (evaluation.b, streams(evaluation))),
            ("agent", roll.agent.state_dict()),
            ("parameters", la.read_params()),
            ("adam", la.opt_state()),
            ("shuffle", streams(la)),
            ("clock", (roll.step, la.policy_gate)),
        )
    }


def learning(rows):
    return [
        {k: v for k, v in r.items() if k not in ("rollout_s", "update_s")} for r in rows
    ]


def run(folder, total=612, tail=18, extra=()):
    from duck.export import export_onnx
    from duck.train import evaluate

    if not 0 < tail < total <= 612 or (total - tail <= 306 < total):
        raise ValueError(
            "Branch inside one training epoch, with at least one shared update"
        )
    folder.mkdir(parents=True, exist_ok=False)
    start = clock()
    roll, evaluation, meta = prepare()
    events = []
    rows = []

    def assess(name):
        begin = clock()
        scores = evaluate(roll.agent, evaluation)
        path = folder / (name + ".onnx")
        export_onnx(roll.agent, path)
        print(name, round(clock() - begin, 3), scores, flush=True)
        return {"elapsed": clock() - begin, "scores": scores, "onnx": digest(path)}

    def train(i, last):
        logs = []
        for index in range(i, last):
            if index == 306:
                events.append(assess("midpoint"))
                roll.set_obs(roll.env.reset())
                roll.sync_policy()
            row = iterate(roll, meta["warm"])
            logs.append(row)
            if row["it"] % 40 == 0 or row["it"] in (1, last):
                print(row["it"], round(clock() - start, 2), row["reward"], flush=True)
        return logs

    try:
        events.append(assess("initial"))
        roll.sync_policy()
        at = total - tail
        rows = train(0, at)
        prefix = clock() - start
        tic = clock()
        fork = Fork(roll, evaluation)
        save = clock() - tic
        tic = clock()
        original = train(at, total)
        ref = assess("uninterrupted")
        original_s = clock() - tic
        signature = check_state(roll, evaluation)
        result = {
            "meta": meta,
            "total": total,
            "tail": tail,
            "shared": at,
            "prefix_s": prefix,
            "save_s": save,
            "world_bytes": fork.bytes,
            "reference_tail_s": original_s,
            "reference_s": prefix + original_s,
            "reference": ref,
            "events": events,
            "hashes": signature,
            "branches": [],
        }
        (folder / "metrics.json").write_text(json.dumps(rows + original, indent=2))
        for i, rate in enumerate((fork.rate, *extra)):
            t0 = clock()
            fork.restore(rate)
            restore = clock() - t0
            recent = train(at, total)
            ev = assess(f"branch-{i}")
            elapsed = clock() - t0
            state = check_state(roll, evaluation)
            match = {k: state[k] == v for k, v in signature.items()}
            match.update(
                trajectory=learning(recent) == learning(original),
                onnx=ev["onnx"] == ref["onnx"],
                evaluation=ev["scores"] == ref["scores"],
            )
            print("branch", rate, match, flush=True)
            result["branches"].append(
                {
                    "rate": rate,
                    "restore_s": restore,
                    "elapsed_s": elapsed,
                    "assessment": ev,
                    "hashes": state,
                    "match": match,
                    "rows": recent,
                }
            )
            (folder / "comparison.json").write_text(
                json.dumps(result, indent=2, allow_nan=False)
            )
            if i == 0 and not all(match.values()):
                raise ValueError("Replayed control differs from uninterrupted training")
        return result
    finally:
        roll.env.close()
        evaluation.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--total", type=int, default=612)
    parser.add_argument("--tail", type=int, default=18)
    parser.add_argument("--rate", type=float, action="append", default=[])
    args = parser.parse_args()
    run(args.out, args.total, args.tail, args.rate)
