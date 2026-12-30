# Contributing to Quark

A good first pull request is a short, reproducible scene where Quark does something surprising. Describe what you expected, what happened and how to reproduce it. A [small preset change](docs/remix.md) can be enough.

## Test the part you changed

Run these commands from the repository root. The initial downloads need a network connection. The simulation and browser checks use no service keys.

**Python simulation** · Install [uv](https://docs.astral.sh/uv/) and Git. Run a focused test while editing, then the full suite.

```sh
uv sync --frozen
./scripts/fetch_upstream.sh
uv run --frozen python -m pytest -q tests/test_house.py
uv run --frozen python -m pytest -q
```

**Browser controls and movement** · Use Node.js 22 or newer. Fetch both scene files so the physics tests run. Try walking, sidestepping and recovery in the [motion lab](playground/README.md) after a visual or input change.

```sh
(cd playground && npm ci --ignore-scripts && npm run fetch && npm test)
```

**Training** · Follow the [CPU exercise](TRAINING.md#run-a-tiny-cpu-experiment) through ONNX export. For changes to Metal, run the [Apple silicon comparison](TRAINING.md#apple-silicon) if available. Report which paths you tested.

**Hardware** · Run `python3 hardware/estimate.py` for price or inventory changes. For geometry changes, regenerate the affected [CAD studies](hardware/README.md#change-a-shape) and describe the fit and tool access you checked. Keep power isolated. Simulation and CAD checks cannot establish physical safety.

## Share the result

- Include the preset, scene, seed and exact command. Add a regression test for a bug fix. Use synthetic dialogue and remove credentials, private recordings and personal data from examples and logs.
- For performance claims, report the machine, training budget, wall time and quality on the same evaluation seeds. Separate the cost of a fresh run from the cost of resuming a checkpoint.
- Keep run directories, downloaded assets and local caches out of the patch. Credit new sources and document their license terms in [NOTICE.md](NOTICE.md). Quark's original code uses the [MIT License](LICENSE).
