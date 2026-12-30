import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import loadMujoco from "@mujoco/mujoco";
import { loadPolicy } from "./motion/policy.js";
import { simulation, controller, weights } from "./simulation.js";

const files = weights.map(name => new Uint8Array(readFileSync("../assets/" + name)));

test("the three V23 networks return fourteen finite controls", () => {
  const inputs = [107, 107, 95];
  const first = [0.046995, 0.835402, 0.424978];
  files.forEach((bytes, i) => {
    const net = loadPolicy(bytes);
    assert.equal(net.inputSize, inputs[i]);
    const output = net.run(new Float32Array(inputs[i]));
    assert.equal(output.length, 14);
    assert.ok(output.every(Number.isFinite));
    assert.ok(Math.abs(output[0] - first[i]) < 1e-5);
  });
});

const skip = existsSync(".cache/robot.json") ? false : "Run npm run fetch for the V23 scene";
test("V23 under MuJoCo WebAssembly", { skip }, async t => {
  const mujoco = await loadMujoco();
  const info = JSON.parse(readFileSync(".cache/robot.json"));
  const body = simulation(mujoco, info, files);
  t.after(() => { body.data.delete(); body.model.delete(); });

  for (const [label, x, y, axis, sign, policy] of [
    ["forward", 0.16, 0, 0, 1, "Walking"],
    ["backward", -0.12, 0, 0, -1, "Side & back"],
    ["sidestep", 0, 0.09, 1, 1, "Side & back"],
  ]) {
    await t.test(label, () => {
      body.place(0, 0, 0);
      for (let i = 0; i < 140; i++) body.step([x, y, 0, 0, 0, 0, 0]);
      assert.equal(controller(body), policy);
      assert.ok(sign * body.state().pos[axis] > 0.15);
      assert.equal(body.falls, 0);
    });
  }

  await t.test("a push triggers recovery and returns control to walking", () => {
    body.place(0, 0, 0);
    const phases = new Set();
    for (let i = 0; i < 700; i++) {
      if (i === 60) body.shove(1.5, 0);
      const state = body.step([0, 0, 0, 0, 0, 0, 0]);
      phases.add(controller(body));
      assert.ok(!state.help);
    }
    assert.ok(phases.has("Recovery"));
    assert.equal(controller(body), "Walking");
    assert.ok(body.state().up > 0.9);
  });
});
