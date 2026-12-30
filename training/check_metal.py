"""Check queued PPO and an in-memory fork with a single small update per path."""

from __future__ import annotations

from . import fork, trainer
from .transfer import pipeline


def main():
    roll, evaluation, meta = trainer.prepare(smoke=True)
    try:
        saved = fork.Fork(roll, evaluation)
        first = trainer.iterate(roll, meta["warm"])
        hashes = fork.check_state(roll, evaluation)
        saved.restore()
        with pipeline(roll):
            second = trainer.iterate(roll, meta["warm"])
        replay = fork.check_state(roll, evaluation)
        mismatches = [name for name in hashes if replay[name] != hashes[name]]
        if fork.learning([first]) != fork.learning([second]):
            mismatches.append("metrics")
        if mismatches:
            raise RuntimeError(f"Queued replay differs: {mismatches}")
        print("Queued and ordinary PPO matched after restoring the same small batch.")
    finally:
        roll.env.close()
        evaluation.close()


if __name__ == "__main__":
    main()
