# Quark models

A regular Git clone includes all 13 ONNX files, about 11.5 MB combined. The three policies used by the [live Playground](https://quark-duck.agent-alpha.workers.dev/playground) together take 2.64 MB. To download an individual model, open its file below and choose **Download raw file**.

| Controller | Weights | Input | Output |
| --- | --- | --- | --- |
| Forward walking, turning and balance | [body_walk_v10.onnx](body_walk_v10.onnx) | 107 observations | 14 motor targets |
| Backing up and sidestepping | [body_walk_v8.onnx](body_walk_v8.onnx) | 107 observations | 14 motor targets |
| Getting up | [body_getup_v1.onnx](body_getup_v1.onnx) | 95 observations | 14 motor targets |
| Experimental keyword detector | [stop.onnx](stop/stop.onnx) | 40 × 122 log-mel features | One score for “stop” |

## Check the files

From the repository root, run the following commands. The first installs Python dependencies. The second runs offline without downloading a physics scene.

```sh
uv sync --frozen
uv run --frozen python -m examples.models
```

The [checker](../examples/models.py) verifies [SHA-256 checksums](SHA256SUMS), then uses ONNX Runtime on CPU to check that every model returns finite values with the expected shape. These are loading and inference tests. To try a walk with real simulated sensor inputs, follow the [Python quickstart](../README.md#run-the-simulator-in-python).

## Use the policies

The movement networks take a float32 batch of one named `obs` and return `continuous_actions`. The [body controller](../quark/body.py) prepares the observations, selects a network and scales its outputs for the simulated joints. Keep the matching JSON settings alongside the weights. The older walking policies and the assembly-variation model are included for comparisons. Earlier networks can expect just 101 observations. Sitting and kicking use motion tables in the JSON files.

For training, the [parent checkpoint](../training/recipe/parent.npz) holds the starting actor, critic and normalization arrays for the [walking experiment](../TRAINING.md#repeat-the-comparison). The exported ONNX files are for inference. Train into a separate directory to keep the release checksums intact.

## Keyword detection

The separate experimental listener scores a 1.25-second clip of mono audio at 16 kHz. [`log_mel`](../examples/models.py) converts 20,000 normalized samples into the float32 input named `mel`. The raw score can give false alarms and miss spoken words. The [calibration values](stop/stop.json) require additional speech-recognition and voice-activity signals. Never use this model as an emergency stop.

Keep the [source credits](stop/STOP-SOURCES.md) and [detailed attribution](stop/STOP-SOURCES.csv) with the keyword model. The recordings, hosted conversation services and third-party voice models are outside this distribution. See [NOTICE.md](../NOTICE.md).
