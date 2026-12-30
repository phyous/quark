# Credits and third-party notices

Quark's original code, movement weights and training parent are Copyright (c) 2026 phyous, released under the
[MIT License](LICENSE). Keep the copyright and permission notice with copies
or substantial portions. The components below retain their own terms.

## Apache License 2.0

The [full Apache License, Version 2.0](hardware/cad/upstream/LICENSE) applies
to the following upstream material. Keep the license, attribution and change
notices with it when redistributing it.

### Open Duck Mini v2

Antoine Pirrone and contributors created [Open Duck Mini v2](https://github.com/apirrone/Open_Duck_Mini/tree/b23317a485b3cec7d8417f352478778b3475173c/print).
The six [source meshes](hardware/cad/upstream/) are unmodified. Quark's
[CAD generator](hardware/cad/generate.py) changes the torso, pack and switch
mounts, frame clearance and screw recesses. See the [mesh notes](hardware/cad/upstream/README.md)
for details before sharing generated parts.

### Open Duck Playground

> Copyright 2025 DeepMind Technologies Limited<br>
> Copyright 2025 Antoine Pirrone - Steve Nguyen

Quark adapts the Apache-licensed [joystick task](https://github.com/apirrone/Open_Duck_Playground/blob/b9be205ac64488c23504ca42e5ec790337adeec3/playground/open_duck_mini_v2/joystick.py)
and [domain randomization](https://github.com/apirrone/Open_Duck_Playground/blob/b9be205ac64488c23504ca42e5ec790337adeec3/playground/common/randomize.py).
The [environment](duck/env.py) and [model builder](duck/model.py) use batches
of native MuJoCo models. The [GPU task](duck/task.h) implements the control
step in Metal. The [browser controller](playground/motion/body.js) implements
the observation and action loop in JavaScript.

### Brax and MuJoCo Playground

> Copyright 2025 The Brax Authors.<br>
> Copyright 2025 DeepMind Technologies Limited

The task ports above adapt the episode limits in [Brax](https://github.com/google/brax/blob/v0.12.4/brax/envs/wrappers/training.py)
and automatic resets in [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground/blob/v0.0.5/mujoco_playground/_src/wrapper.py).
Quark's [PyTorch trainer](duck/ppo.py) follows Brax's PPO algorithm.

### MuJoCo MJX

> Copyright 2023 DeepMind Technologies Limited

The [physics core](metal_mjx/core.h) ports selected dynamics, collision,
constraint and integration routines from [MuJoCo MJX 3.3.5](https://github.com/google-deepmind/mujoco/tree/3.3.5/mjx/mujoco/mjx/_src)
to Metal and C++. The [model exporter](metal_mjx/model.py) adapts MJX convex
mesh processing for those kernels.

## Motion capture

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

Quark's [dance table](quark/show/people.npz) retargets motion from the
[Carnegie Mellon University Graphics Lab](http://mocap.cs.cmu.edu/), using
[Bruce Hahn's BVH conversion](https://github.com/una-dinosauria/cmu-mocap).
The [source notes](quark/show/people.json) record the clips and terms.
CMU permits redistribution and inclusion in commercial products. Do not
resell the data directly, even in converted form.

## Spoken “stop” detector

Quark's [keyword model](assets/stop/stop.onnx) and [decision rule](assets/stop/stop.json)
use speech, background sounds and simulated room acoustics from multiple sources.
Keep the [source credits and reuse terms](assets/stop/STOP-SOURCES.md) and
[attribution table](assets/stop/STOP-SOURCES.csv) with the model and any
modified versions. The training recordings are excluded. Their individual
licenses continue to apply to the source material.

## Meet Quark

The [film](https://quark-duck.agent-alpha.workers.dev/media/films/film-g23-meet-quark-072f4411.mp4), its poster and the short README preview show a scripted simulation of the modified Open Duck Mini v2 design. The film uses synthetic voices from ElevenLabs and a dance adapted from the motion data credited above. The MIT license covers original code and documentation. It does not grant rights to third-party assets or voices.

## Engineering references and downloads

- [Rhoban BAM](https://github.com/Rhoban/bam/tree/main/bam/params/feetech_sts3215_12V)
  supplied published measurements for the STS3215 servo model. The
  [parameter notes](hardware/behaviour.json) distinguish measurements from
  Quark's estimates.
- The [Python setup script](scripts/fetch_upstream.sh) fetches the model XML,
  meshes and reference data from a [pinned Open Duck Playground revision](https://github.com/apirrone/Open_Duck_Playground/tree/b9be205ac64488c23504ca42e5ec790337adeec3/playground/open_duck_mini_v2).
  The [gait reader](duck/refmotion.py) and imitation reward use the project's
  reference format and scoring conventions. The file-specific Apache notices
  above do not establish a license for the downloaded assets.
- The [browser setup script](playground/fetch.js) downloads the modified
  V23 robot mesh and simulation scene from the live Playground. See
  [model provenance](playground/README.md#model-files). Both setup scripts
  store downloads outside Git. Check the source terms before redistribution.
- Dependencies such as [MuJoCo](https://github.com/google-deepmind/mujoco)
  and [Three.js](https://github.com/mrdoob/three.js) install separately
  under their own licenses.
