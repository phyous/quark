# Remix Quark

Start with one errand. Sam has the kitchen fan on and misses the doorbell. Quark hears it from across the house. How slowly can he walk and still reach Sam in time?

## Give Quark a slower walk

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/), Git and Bash. The first two commands install the dependencies and fetch the model. The scene runs offline and uses a temporary diary.

```sh
uv sync --frozen
./scripts/fetch_upstream.sh
uv run --frozen python -m examples.scene home-door --seed 0
```

Find the time of Quark's message to Sam in the transcript. Record falls, bumps, battery voltage and the hottest servo temperature. Now make a copy of [V23](../quark/configs/v23.json) with a lower forward speed setting. Keep the same scene and seed.

```sh
config=$(mktemp -d)/my-duck.json
uv run --frozen python - "$config" <<'PY'
import json
import sys
from pathlib import Path

preset = json.loads(Path("quark/configs/v23.json").read_text())
preset["decider"]["vmax"] = 0.12
Path(sys.argv[1]).write_text(json.dumps(preset, indent=2) + "\n")
PY
uv run --frozen python -m examples.scene home-door --seed 0 --config "$config"
```

In one seed-0 run, lowering `vmax` from 0.28 to 0.12 m/s moved Quark's message from 25.70 to 26.16 simulated seconds. Both runs finished with zero falls and bumps. The [decider](../quark/mind/decider.py) adjusts the requested speed for heading and distance, so halving the setting needn't double the trip time.

Try replacing the assignment with `preset["decider"]["personal_space"] = 0.75`. This sets a distance in metres at which Quark stops asking for forward motion near a person ahead. A scene that never triggers this rule can produce the same transcript. Try a few more seeds before drawing conclusions.

## Change what Quark does

The [doorbell scene](../quark/scenarios/home.py) plays a sound at four seconds. In [examples/scene.py](../examples/scene.py), `Doorbell.respond` turns that sound into a plan. Change the words inside the plan to give Quark a new line.

```python
return Reply(plan='tell sam "Sam, the doorbell rang."; stay')
```

Rerun the first scene command. The [plan interpreter](../quark/mind/plan.py) handles getting close enough to speak. The [body controller](../quark/body.py) turns motion commands into motor targets. To try a different task, list the scene names with `uv run --frozen python -m examples.scene --help`. Only the offline `home-door` scene uses the custom `Doorbell` class.

## Change the route or battery

For a shorter test, edit `ROUTE` in [examples/walk.py](../examples/walk.py). Each row gives duration in seconds, forward and sideways speeds in m/s, and yaw rate in rad/s. Compare the same route at two starting charges.

```sh
uv run --frozen python -m examples.walk --seed 0 --charge 0.9
uv run --frozen python -m examples.walk --seed 0 --charge 0.5
```

The printed positions are measured in simulation. To learn a new gait, start with the [training guide](../TRAINING.md).

## Optional paid dialogue

The `--claude` flag sends the simulated context and dialogue to Anthropic and can make multiple billable calls. Use fictional data. Set `ANTHROPIC_API_KEY` in your environment or an untracked `.env` at the repository root. You can set `QUARK_MODEL` to a model available to your account that supports structured outputs.

```sh
uv run --frozen --extra voice python -m examples.scene home-door --seed 0 --claude
```

This replaces the scripted responder and prints a transcript. The command does not synthesize speech. [Voice rendering](../quark/voice.py) is separate.
