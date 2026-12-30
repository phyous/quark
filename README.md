# Quark

A robot duck learning to walk, get back up and help around a simulated home.

[**▶ Watch Meet Quark with sound · 1 min**](https://quark-duck.agent-alpha.workers.dev/media/films/film-g23-meet-quark-072f4411.mp4) · [Live site](https://quark-duck.agent-alpha.workers.dev/) · [Talk to Quark](https://quark-duck.agent-alpha.workers.dev/playground) · [Models](assets/README.md) · [Remix guide](docs/remix.md) · [Training](TRAINING.md)

<a href="https://quark-duck.agent-alpha.workers.dev/media/films/film-g23-meet-quark-072f4411.mp4">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/meet-quark.jpg">
    <img width="100%" alt="Play Meet Quark, a one-minute film showing the duck assembling itself, answering the door, passing a ball and dancing in simulation" src="docs/meet-quark.webp">
  </picture>
</a>

*Meet Quark* is a scripted demo in simulation. [More films](https://quark-duck.agent-alpha.workers.dev/#films) · [Explore the hardware](hardware/README.md)

How much of a companion robot can you design and test before you build it? Quark’s simulator tracks what happens when a foot slips, a motor heats up, a battery sags under load or someone interrupts an errand.

## Drive Quark in your browser

You need Git, Node.js 22 or newer and a WebGL 2 browser. No API keys or robot hardware required.

```sh
git clone https://github.com/phyous/quark.git
cd quark/playground
npm ci --ignore-scripts
npm run fetch
npm start
```

Open [localhost on port 8788](http://127.0.0.1:8788). Hold **↑** to walk, **←** to sidestep or **Q** to turn. Press **Test recovery** and watch which controller takes over. The [motion lab](playground/README.md) runs locally after the initial download. The [hosted Playground](https://quark-duck.agent-alpha.workers.dev/playground) adds a shared house, voice and conversation.

**First remix** · In [playground/app.js](playground/app.js), find `ArrowUp` and change the forward speed from `0.18` to `0.10`. Reload, walk and turn. Compare the measured speed with the command you sent.

[![The local Quark motion lab with controls for walking, turning, sidestepping and testing fall recovery](docs/playground.png)](playground/README.md)

## Run the simulator in Python

From the repository root, use [uv](https://docs.astral.sh/uv/) and a Bash shell on macOS or Linux. The project pins Python 3.12. The fetch script retrieves a pinned model and gait reference from Open Duck Playground. The first simulation can take longer while it builds local caches.

```sh
uv sync --frozen
./scripts/fetch_upstream.sh
uv run --frozen python -m examples.walk
uv run --frozen python -m examples.scene
```

- **Change a walk.** Edit the sequence in [walk.py](examples/walk.py) or run it again with `--charge 0.5`. The output includes heading, battery voltage, peak servo temperature and falls.
- **Change a decision.** The doorbell rings while Sam is cooking. Edit the short `Doorbell.respond` method in [scene.py](examples/scene.py). It sets a goal. Quark has to navigate the room and get within earshot. The example uses scripted dialogue and runs offline.
- **Make your own duck.** Copy [v23.json](quark/configs/v23.json), change `decider.vmax`, then pass your copy to `python -m examples.scene --config my-duck.json` via `uv run --frozen`. Keep the seed fixed for comparisons. See [the remix guide](docs/remix.md) for more experiments and optional dialogue services. You can also [edit the fictional household](docs/your-family.md).

## How Quark moves

**[Pretrained models](assets/README.md)** come with the clone. The three movement networks below total 2.64 MB. Run `uv run --frozen python -m examples.models` to verify all 13 ONNX files, including the earlier walkers and an experimental keyword detector. No Git LFS or service keys required.

The controller gets a desired velocity, turn rate and head pose. At **50 Hz** it chooses targets for 14 motors. MuJoCo advances ten 2 ms steps between decisions.

| Model | Job |
| --- | --- |
| [Walk](assets/body_walk_v10.onnx) | Balance, walk forward and turn while moving the head |
| [Step](assets/body_walk_v8.onnx) | Back up and sidestep when a maneuver calls for it |
| [Recover](assets/body_getup_v1.onnx) | Roll, brace against the ground and stand after a fall |

The [body controller](quark/body.py) chooses when to switch. The [decision layer](quark/mind/decider.py) handles attention, goals and interruptions. In the hosted experience, Claude chooses what to say and what to try next. ElevenLabs handles speech recognition and synthesis. The movement loop can run without either service.

## Training and speed

The [training guide](TRAINING.md) includes a one-update CPU exercise, an Apple silicon GPU path, the recovery task and a reproducible checkpoint experiment. The [Metal engine](metal_mjx/) and [trainer](duck/) are included in this checkout.

| Optimization | What changes |
| --- | --- |
| [Batched physics](duck/task.h) | Many simulated ducks run in parallel with distinct noise, motor delays and disturbances. |
| [GPU rollouts](duck/gpu_rollout.py) | One Metal command buffer runs 20 control steps. Shared buffers feed the PPO learner. |
| [Queued learning](training/transfer.py) | The graph passes policy weights directly to the next rollout, preserving minibatch order. |
| [Checkpoint branching](training/fork.py) | Replay only the part of training affected by a late change. Restore physics, optimizer state and random streams together. |

**How much faster?** In one M4 Max study, two learning-rate schedules shared 594 of 612 updates across 8,192 worlds. The second result took **19.46 s** from an in-memory branch versus **398.05 s** independently. That's **20.46× for that follow-up**. Across both schedules, including the shared work and a control replay, the gain was **1.74×**. Each replay matched its corresponding independent evaluation and exported ONNX bytes. A fresh run still takes minutes. [Measurements and limits](TRAINING.md#what-we-measured)

## What we optimize

1. **Task completion.** Can Quark carry out a request in an unfamiliar room?
2. **Companionship.** Does he stay interesting over repeated visits, remember the right things and avoid making up facts?
3. **Balance and recovery.** How far can he walk between falls, and can he get up after a shove?
4. **Build effort.** What would parts, sourcing, printing, assembly and calibration cost a first-time builder?

The public Playground uses **V23**. Its design counts 114 pieces, including 49 printable parts, with an estimated parts bill of $774.90 before shipping. **V33** is the later selected Python simulation preset. Later prediction and braking studies remain experimental. The [hardware guide](hardware/README.md) separates the design estimates from the mass model used for training.

> **Simulation and CAD only.** Physical fit, balance and safety are unverified. Keep power isolated. Head and neck assembly and repair are on hold because of clearance and tool-access issues. This release omits motor deployment tools.

## Where to start

| Directory | What to change |
| --- | --- |
| [playground/](playground/) | Browser controls, 3D view and local policy inference |
| [examples/](examples/) · [quark/](quark/) | Scenarios, sensing, dialogue, navigation and power model |
| [assets/](assets/) · [robot/](robot/) | Trained policies, simulated maps, kinematics and contact estimates |
| [duck/](duck/) · [metal_mjx/](metal_mjx/) · [training/](training/) | Rewards, batched physics, policy training and experiment replay |
| [hardware/](hardware/) | Editable CAD, component prices and inertial properties |
| [tests/](tests/) | Seeded checks for the simulator and its behavior |

See [CONTRIBUTING.md](CONTRIBUTING.md) for the checks to run before sharing a change.

## Credits and license

Based on [Open Duck Mini v2](https://github.com/apirrone/Open_Duck_Mini) by Antoine Pirrone and contributors, with a training scene from [Open Duck Playground](https://github.com/apirrone/Open_Duck_Playground).

Quark's original code is released under the [MIT License](LICENSE). Keep the copyright and license notice with your remix. The upstream meshes and adapted portions of the trainer, physics engine and browser controller retain their [Apache 2.0 license](hardware/cad/upstream/LICENSE). See [third-party notices](NOTICE.md) for source credits, motion data terms and separately fetched assets.
