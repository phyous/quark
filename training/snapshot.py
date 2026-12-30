"""Reopen Quark's exact 594-update fork in a new process.

The first continuation must reproduce the independently trained schedule.
A mismatch rejects the snapshot before any extra learning rates run.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from training import fork as branch
from training.trainer import digest, iterate, prepare, read


def encode(tree, arrays):
    """Store dense arrays as .npy members. The tree contains plain JSON only."""
    if isinstance(tree, dict):
        return ["map", [[k, encode(v, arrays)] for k, v in tree.items()]]
    if isinstance(tree, (list, tuple)):
        return [
            "tuple" if isinstance(tree, tuple) else "list",
            [encode(v, arrays) for v in tree],
        ]
    tensor = hasattr(tree, "detach")
    if tensor or isinstance(tree, np.ndarray):
        name = f"x{len(arrays)}"
        a = tree.detach().cpu().numpy() if tensor else tree
        if a.dtype.hasobject:
            raise ValueError("Object array")
        arrays[name] = a
        return ["tensor" if tensor else "array", name]
    if isinstance(tree, np.generic):
        tree = tree.item()
    if tree is None or type(tree) in (bool, float, int, str):
        return ["scalar", tree]
    raise TypeError(type(tree))


def decode(node, arrays):
    tag, data = node
    if tag == "scalar":
        return data
    if tag == "map":
        return {k: decode(v, arrays) for k, v in data}
    if tag in ("list", "tuple"):
        return (tuple if tag == "tuple" else list)(decode(x, arrays) for x in data)
    if tag == "tensor":
        import torch

        return torch.from_numpy(arrays[data])
    if tag == "array":
        return arrays[data]
    raise ValueError(f"Unknown marker {tag}")


def environment(meta):
    import duck
    import metal_mjx
    import mujoco
    import torch

    sources = {}
    for mod in (duck, metal_mjx):
        root = Path(mod.__file__).parent
        for file in sorted(root.rglob("*")):
            if file.is_file() and file.suffix in (".py", ".metal", ".h", ".cpp", ".mm"):
                sources[mod.__name__ + "/" + str(file.relative_to(root))] = digest(file)
    return dict(
        version=1,
        python=platform.python_version(),
        os=platform.platform(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        mujoco=mujoco.__version__,
        sources=branch.fingerprint(sources),
        **{k: v for k, v in meta.items() if k != "setup_s"},
    )


FIELDS = ("agent", "adam", "step", "shuffle", "gate", "rate", "it")


def validate(data):
    if (
        set(data) != {*FIELDS, "worlds"}
        or len(data["worlds"]) != 2
        or data["it"] != 594
        or data["step"] != 594 * 20
        or data["gate"] != 1.0
        or data["rate"] != 0.0001
        or data["adam"]["updates"] != 594
        or data["adam"]["t"] != (594 - 30) * 64
    ):
        raise ValueError("Not a compatible 594-update checkpoint")


def write_snapshot(folder, saved, meta):
    start = clock()
    data = {k: getattr(saved, k) for k in FIELDS}
    data["worlds"] = [state for _, state in saved.worlds]
    validate(data)
    arrays = {}
    encoded = encode(data, arrays)
    path = folder / "fork.npz"
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    manifest = {
        "context": environment(meta),
        "sha256": digest(path),
        "arrays": encoded,
        "state": branch.fingerprint(data),
        "bytes": path.stat().st_size,
        "write_s": clock() - start,
    }
    with (folder / "fork.json").open("x") as f:
        json.dump(manifest, f, allow_nan=False)
    print("saved", manifest["bytes"], manifest["write_s"], flush=True)


def load_snapshot(folder, roll, evaluation, meta):
    record = read(folder / "fork.json")
    path = folder / "fork.npz"
    if environment(meta) != record["context"] or digest(path) != record["sha256"]:
        raise ValueError("Changed environment or damaged snapshot")
    with np.load(path, allow_pickle=False) as arrays:
        data = decode(record["arrays"], arrays)
    validate(data)
    if branch.fingerprint(data) != record["state"]:
        raise ValueError("Snapshot contents differ")
    saved = branch.Fork.__new__(branch.Fork)
    saved.roll = roll
    saved.origin = {k: record[k] for k in ("context", "sha256", "state")}
    for name in FIELDS:
        setattr(saved, name, data[name])
    saved.worlds = list(zip((roll.env, evaluation), data["worlds"], strict=True))
    saved.bytes = sum(
        a.nbytes for _, (world, _) in saved.worlds for a in world.values()
    )
    return saved


def replay(folder, out, rates=()):
    from duck.export import export_onnx
    from duck.train import evaluate

    out.mkdir(parents=True, exist_ok=False)
    start = clock()
    ref = read(folder / "result.json")
    if not ref["checks"] or not all(ref["checks"].values()):
        raise ValueError("Independent reference failed")
    rows = read(folder / "metrics.json")[-18:]
    roll, evaluation, meta = prepare()
    try:
        saved = load_snapshot(folder, roll, evaluation, meta)
        setup = clock() - start
        results = []
        for i, rate in enumerate([ref["rate"], *rates]):
            begin = clock()
            saved.restore(rate)
            updates = [iterate(roll, meta["warm"]) for _ in range(18)]
            scores = evaluate(roll.agent, evaluation)
            path = out / f"policy-{i}.onnx"
            export_onnx(roll.agent, path)
            sha = digest(path)
            elapsed = clock() - begin
            state = branch.check_state(roll, evaluation)
            match = {
                "trajectory": branch.learning(rows) == branch.learning(updates),
                "state": state == ref["hashes"],
                "scores": scores == ref["events"][-1]["scores"],
                "onnx": sha == ref["events"][-1]["onnx"],
            }
            print(i, rate, elapsed, match, flush=True)
            results.append(
                {
                    "rate": rate,
                    "elapsed_s": elapsed,
                    "scores": scores,
                    "onnx": sha,
                    "hashes": state,
                    "match": match,
                    "rows": updates,
                }
            )
            (out / "replay.json").write_text(
                json.dumps(
                    {
                        "meta": meta,
                        "setup_s": setup,
                        "origin": saved.origin,
                        "results": results,
                    },
                    indent=2,
                    allow_nan=False,
                )
            )
            if rate == ref["rate"] and not all(match.values()):
                raise ValueError("Continuation failed to reproduce the independent run")
    finally:
        roll.env.close()
        evaluation.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rate", type=float, action="append", default=[])
    a = parser.parse_args()
    replay(a.folder, a.out, a.rate)
