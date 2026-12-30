// Shared by the Node tests and the browser. These are V23's weights, in the
// order expected by its controller. All limits and sensor addresses come from
// robot.json. The runner reuses its output buffer at the next control step.
import { Body } from "./motion/body.js";
import { loadPolicy } from "./motion/policy.js";

export const weights = ["body_walk_v10.onnx", "body_walk_v8.onnx", "body_getup_v1.onnx"];

export function simulation(mujoco, info, files) {
  if (info.gen !== 23) throw Error("Use the V23 robot from npm run fetch.");
  const [walk, step, rise] = files.map(bytes => loadPolicy(bytes));
  if (walk.inputSize !== info.obs_size || step.inputSize !== info.obs_size ||
      rise.inputSize !== 95 || [walk, step, rise].some(net => net.outputSize !== info.nu)) {
    throw Error("These networks don't match the V23 observation and actuator layout.");
  }
  const body = new Body({ mujoco, info, policy: walk.run, getup: rise.run });
  body.legs.learn(step.run);
  body.load({ grip: 0.6, soft: 0.02 });
  body.place(0, 0, 0);
  return body;
}

export function controller(body) {
  if (body.riser.phase === "down") return "Settling";
  if (body.riser.phase === "up") return "Recovery";
  return body.legs.now[0] ? "Side & back" : "Walking";
}
