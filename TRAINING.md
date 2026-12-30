# Train Quark's legs

The walking controller gets a desired velocity, turn rate and head pose. It chooses 14 motor targets 50 times a second. Try a single update before changing rewards or running a long experiment. All examples run in simulation and need no service keys.

## Set up

From the repository root, with [uv](https://docs.astral.sh/uv/) and Git installed, run these commands in a shell.

```sh
uv sync --frozen --extra train
./scripts/fetch_upstream.sh
uv run --extra train python -m training.trainer --check
```

The last command checks the study recipe, inertias, parent weights, contact estimator and reference policy on CPU. It loads the actor and critic to verify their input shapes. The [fetch script](scripts/fetch_upstream.sh) checks out the [pinned Open Duck Playground revision](https://github.com/apirrone/Open_Duck_Playground/tree/b9be205ac64488c23504ca42e5ec790337adeec3) into the ignored `third_party/` directory. The model, meshes and reference motions are upstream material. This repository does not redistribute them. The first run checks the reference file's SHA-256 digest before decoding it.

## Run a tiny CPU experiment

```sh
uv run --extra train python -m duck.train \
  --backend cpu --device cpu --learner torch --threads 2 \
  --num-envs 4 --num-eval-envs 2 --num-minibatches 2 \
  --num-timesteps 80 --num-evals 2 --output-dir runs/smoke
```

Expect two evaluation lines and one PPO update. Look in `runs/smoke/` for the configuration, metrics, checkpoints and `policy_latest.onnx`. Eighty steps exercise the pipeline. A usable walk takes far more practice. Keep the bundled policies in `assets/` intact. Only load trusted local `.pt` checkpoints with the training and inspection tools, since PyTorch can execute code while loading them.

To experiment, pick a new output directory and try `--preset companion` for changing head positions and frequent stops. Add `--set cmd_second=true` to bias the commands toward the second walker's specialty, backing up and sidestepping. Compare trials with the same seed and budget, then test the result on fresh seeds. See [the reward and command settings](duck/env.py), [terrain and robot variations](duck/rugged.py) and [policy export](duck/export.py).

## Apple silicon

The Metal backend needs macOS on Apple silicon with an available GPU. First check ordinary and queued PPO against each other on a small batch. This runs one update, restores its starting state and repeats it with the optimized learner. It checks metrics, world buffers, model weights, optimizer state and random streams.

```sh
uv run --extra train python -m training.check_metal
```

To try a short walking run, use the following example. Increase the budget only after checking memory use and evaluation results. Training rounds the requested step count up to complete rollouts.

```sh
uv run --extra train python -m duck.train \
  --backend gpu --device mps --learner graph \
  --num-envs 128 --num-eval-envs 2 --num-minibatches 2 \
  --num-timesteps 2560 --num-evals 2 --threads 2 --output-dir runs/metal
```

### Where the speed comes from

* [Batched physics](metal_mjx/) specializes kernels for the robot. [The task kernel](duck/task.h) handles motor delays, pushes, noisy observations, reward and resets alongside physics. The full benchmark models the servos and varies the floor and robot across 8,192 parallel worlds.
* [GPU rollouts](duck/gpu_rollout.py) put 20 control steps into one Metal command buffer. Shared memory carries the policy observations, actions and rewards to [MPSGraph PPO](duck/graph_ppo.py). This avoids a Python round trip at every step.
* [Queued updates](training/transfer.py) move weights straight from the graph to the rollout, queue both learning passes and reuse the return-weight calculation up to episode boundaries. The order of minibatches stays the same. In two short matched tests the combined change averaged **1.04×**. Direct copying alone gave **0.995×**. This path is opt-in.
* [Branching](training/fork.py) captures simulator and evaluation state, policy and value networks, normalization, Adam moments, shuffle state, clocks and random streams. For a late learning-rate change, train the common portion once and replay just the tail. The first replay has to match the control before the new rate runs. Changes to earlier rewards, seeds, dynamics or observations require a fresh start.

### What we measured

One Apple M4 Max study used seed 202 and 612 updates of 8,192 worlds × 20 controls, or 100,270,080 control steps. The learning rate changed only after update 594. This leaves 18 updates plus a 256-world evaluation and ONNX export per additional result. See [the measured timings and agreement checks](training/measurements.json).

| Comparison | Independent | Shared state | Speedup |
| --- | ---: | ---: | ---: |
| Additional schedule, branch already in memory | 398.05 s | 19.46 s | 20.46× |
| Reopen and reproduce that schedule, including setup | 398.05 s | 31.94 s | 12.46× |
| Two schedules together, including the common work, save and a control replay | 847.02 s | 487.47 s | 1.74× |

These are historical measurements on one machine. The 20.46× result applies only to the extra late experiment. The first run took 448.96 s. Timers exclude imports, process startup, diagnostic hashes and extra checkpoint files. Each replay matched its corresponding independent run, including evaluation results and exported policy bytes. Hardware, OS or library changes can affect numerical reproducibility. These comparisons establish consistency for that experiment. They do not establish better walking on hardware.

### Repeat the comparison

The full study requires considerably more memory and time than the small checks. It starts from the included [parent weights](training/recipe/parent.npz), originally the previous walker's actor, critic and normalization statistics, with [the original body inertias](training/recipe/inertials.json) and [fixed configuration](training/recipe/config.json). The study script reads the NumPy arrays without pickle. The bundled final policy is checked for identity and never used as the starting point. Leave `DUCK_TOUCH` unset for this comparison.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dest=work/training
uv run --extra train python -m training.fork "$dest/full" --rate 0.00005
uv run --extra train python -m training.confirm "$dest/confirm" --reference "$dest/full" --fast
uv run --extra train python -m training.snapshot "$dest/confirm" "$dest/reopen" --rate 0.0001
```

1. The first command after setting `dest` trains the original schedule, restores update 594, checks the original rate and tries the changed rate. Read `full/comparison.json`.
2. The confirmation starts from the parent independently, with queued PPO enabled by `--fast`. It verifies the changed schedule against the branch and saves a new snapshot after a successful check.
3. A separate process verifies the saved context and repeats the changed rate before trying the original rate. Read `reopen/replay.json`. Additional rates are expected to differ from the control.

Each experiment creates a fresh output directory. Set a new `dest` for a second run. To isolate the transfer optimizations separately, use `uv run --extra train python -m training.transfer work/transfer`.

## Train recovery separately

The [get-up task](duck/getup.py) adds collision geometry and joint stops so the duck can roll, brace against the ground and regain its footing. Generate separate pools of settled poses for learning and evaluation. This longer example uses CPU physics with a 200-million-step budget and a 600-minute time limit by default. See `uv run --extra train python -m duck.getup train --help` for smaller settings.

```sh
mkdir -p work/getup
uv run --extra train python -m duck.getup pool --seed 0 --out work/getup/train.npz
uv run --extra train python -m duck.getup pool --seed 100 --out work/getup/held.npz
uv run --extra train python -m duck.getup train --pool work/getup/train.npz \
  --held work/getup/held.npz --out runs/getup
```
