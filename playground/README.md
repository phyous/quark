# Quark motion lab

Drive a robot duck across a flat floor, then give it a shove and watch which controller takes over. This is a small, local version of the [live Playground](https://quark-duck.agent-alpha.workers.dev/playground) movement loop. It uses the same V23 weights, MuJoCo physics and articulated model. It leaves out the house, voice services and multiplayer server. No keys or robot hardware are needed.

## Run it

Use Node.js 22 or newer and a browser with WebGL 2. From the repository root, run

```sh
cd playground
npm ci --ignore-scripts
npm run fetch
npm test
npm start
```

Open [127.0.0.1:8788](http://127.0.0.1:8788). The server listens only on your machine. Stop it with Ctrl+C. After the initial downloads, the app and tests can run offline.

- Hold **Walk** or **↑** to move forward. Hold **↓** to back up. **←** and **→** step sideways. **Q** and **E** turn the body.
- Release the controls and click **Test recovery**. The simulator gives the trunk a 1.5 m/s push. Watch the controller move through *Settling*, *Recovery* and back to *Walking*. A timed-out attempt leaves Quark down until you choose **Reset**.
- The speed display shows measured horizontal speed. The command is a target, and the two can differ during a step.

## Change one thing

In [app.js](app.js), change the first number in `ArrowUp: [0.18, 0, 0]` to `0.10`. Refresh and hold **Walk**. Try the same keyboard input on both settings and compare the speed and stride. The three numbers represent forward speed in m/s, leftward speed in m/s and turn rate in rad/s. Four more values control the neck and head.

The [simulation adapter](simulation.js) loads three [checkpoints](../assets). Each network supplies 14 values at a time.

| File | Input size | Job |
| --- | ---: | --- |
| `body_walk_v10.onnx` | 107 | Walk, turn and balance |
| `body_walk_v8.onnx` | 107 | Take larger steps sideways or backwards |
| `body_getup_v1.onnx` | 95 | Recover after falling |

[Body](motion/body.js) builds observations, applies actuator limits and advances physics ten times at 2 ms per control tick. [Legs](motion/legs.js) waits for support from both feet or a short timeout before it switches policies. [Touch](motion/touch.js) estimates foot contact from simulated motor loads. [Riser](motion/getup.js) waits for the body to settle, then uses the recovery network until Quark can stand steadily or needs help.

[The JavaScript runner](motion/policy.js) supports the ONNX operators used by these specific networks. Use trusted checkpoints with the matching observation layout and actuator order. If you log outputs, copy them with `Float32Array.from(output)` before the next step because the runner reuses its buffers. The [tests](motion.test.js) show how to run the controller without a browser. Without the downloaded scene only the inference test runs.

## Model files

[fetch.js](fetch.js) downloads the V23 robot configuration and scene (`robot.json`) and mesh (`quark.glb`) from the public Playground. It checks both SHA-256 digests and keeps the files in the ignored `.cache/` directory. If the hosted version changes, retain a verified V23 pair until the controller is updated too. The JavaScript dependencies are pinned separately in the npm lockfile.

The robot is based on [Open Duck Mini v2](https://github.com/apirrone/Open_Duck_Mini) by Antoine Pirrone and contributors (Apache 2.0), modified for Quark. The simulation scene derives from [Open Duck Playground](https://github.com/apirrone/Open_Duck_Playground). These externally fetched files have their own provenance and are outside this repository's MIT license. The simulation runs with [MuJoCo](https://github.com/google-deepmind/mujoco) and renders with [Three.js](https://threejs.org/).
