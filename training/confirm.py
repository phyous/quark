"""Independent full run of a late learning-rate change, including all evaluations."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter as clock

from training import fork as branch
from training.trainer import WORK, digest, iterate, prepare, read


def same_event(actual, expected):
    return all(actual[key] == expected[key] for key in ("onnx", "scores"))


def run(folder, reference, index=1, fast=False):
    from duck.export import export_onnx
    from duck.train import evaluate

    from training.transfer import pipeline

    baseline = read(reference / "comparison.json")
    if (baseline["total"], baseline["shared"]) != (612, 594):
        raise ValueError("Expected the 594/612 split")
    variant = baseline["branches"][index]
    expected = read(reference / "metrics.json")[:594] + variant["rows"]
    if len(expected) != 612:
        raise ValueError("Incomplete reference")
    folder.mkdir(parents=True, exist_ok=False)
    start = clock()
    roll, evaluation, meta = prepare()
    rows = []
    events = []

    def assess(name):
        tic = clock()
        scores = evaluate(roll.agent, evaluation)
        file = folder / (name + ".onnx")
        export_onnx(roll.agent, file)
        events.append(
            {"scores": scores, "onnx": digest(file), "elapsed": clock() - tic}
        )
        print(name, scores, flush=True)

    def train(last):
        with pipeline(roll) if fast else nullcontext():
            while len(rows) < last:
                rows.append(iterate(roll, meta["warm"]))
                if len(rows) % 50 == 0 or len(rows) in (1, last):
                    print(
                        len(rows),
                        round(clock() - start, 2),
                        rows[-1]["reward"],
                        flush=True,
                    )
        if branch.learning(rows) != branch.learning(expected[:last]):
            first = next(
                i
                for i, (a, b) in enumerate(
                    zip(branch.learning(rows), branch.learning(expected))
                )
                if a != b
            )
            raise ValueError(f"Independent training differs on update {first + 1}")

    try:
        assess("initial")
        roll.sync_policy()
        train(306)
        assess("midpoint")
        roll.set_obs(roll.env.reset())
        roll.sync_policy()
        train(594)
        # Save a copy without restoring it. The independent path runs uninterrupted.
        tic = clock()
        saved = branch.Fork(roll, evaluation)
        save_s = clock() - tic
        roll.learner.cfg.learning_rate = variant["rate"]
        train(612)
        assess("final")
        seconds = clock() - start - save_s
        hashes = branch.check_state(roll, evaluation)
        checks = {k: hashes[k] == v for k, v in variant["hashes"].items()}
        checks.update(
            trajectory=branch.learning(rows) == branch.learning(expected),
            inputs=all(
                v == baseline["meta"][k] for k, v in meta.items() if k != "setup_s"
            ),
            events=all(
                same_event(a, b)
                for a, b in zip(
                    events, baseline["events"] + [variant["assessment"]], strict=True
                )
            ),
        )
        report = {
            "meta": meta,
            "rate": variant["rate"],
            "fast": fast,
            "events": events,
            "elapsed_s": seconds,
            "save_s": save_s,
            "hashes": hashes,
            "checks": checks,
        }
        (folder / "metrics.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False)
        )
        (folder / "result.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        print(seconds, checks, flush=True)
        if not all(checks.values()):
            raise ValueError("Independent run differs")
        from training.snapshot import write_snapshot

        write_snapshot(folder, saved, meta)
    finally:
        roll.env.close()
        evaluation.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, default=WORK / "full")
    parser.add_argument("--index", type=int, default=1)
    parser.add_argument("--fast", action="store_true")
    a = parser.parse_args()
    run(a.out, a.reference, a.index, a.fast)
