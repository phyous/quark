// A local demo server. Only expose the imports used by this page, never the
// source checkout, package cache or arbitrary paths from the request.
import { createServer } from "node:http";
import { existsSync, readFileSync } from "node:fs";
import { extname } from "node:path";
import { weights } from "./simulation.js";

const files = new Map([["/", "index.html"]]);
for (const name of ["app.js", "simulation.js", "style.css"]) files.set("/" + name, name);
for (const name of ["body", "legs", "getup", "kick", "pace", "policy", "rest", "steer", "touch"]) {
  files.set("/motion/" + name + ".js", "motion/" + name + ".js");
}
for (const name of weights) files.set("/" + name, "../assets/" + name);
for (const name of ["robot.json", "quark.glb"]) files.set("/" + name, ".cache/" + name);
for (const name of ["mujoco.js", "mujoco.wasm"]) files.set("/" + name, "node_modules/@mujoco/mujoco/" + name);
for (const name of [
  "build/three.module.js", "build/three.core.js",
  "examples/jsm/loaders/GLTFLoader.js", "examples/jsm/libs/meshopt_decoder.module.js",
  "examples/jsm/utils/BufferGeometryUtils.js", "examples/jsm/utils/SkeletonUtils.js",
]) files.set("/three/" + name, "node_modules/three/" + name);

for (const file of files.values()) {
  if (!existsSync(file)) throw Error("Missing " + file + ". Run npm ci and npm run fetch from playground/.");
}
const types = { ".js": "text/javascript", ".html": "text/html", ".css": "text/css", ".wasm": "application/wasm", ".json": "application/json" };
createServer((req, res) => {
  const file = files.get(req.url.split("?")[0]);
  if (!file) return res.writeHead(404).end();
  res.writeHead(200, {
    "content-type": types[extname(file)] || "application/octet-stream",
    "cache-control": "no-cache",
    "cross-origin-resource-policy": "same-origin",
  });
  res.end(readFileSync(file));
}).listen(8788, "127.0.0.1", () => console.log("Quark motion lab at http://127.0.0.1:8788"));
