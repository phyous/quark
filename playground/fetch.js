// The two model files have separate upstream provenance and stay outside Git.
// Pin both to V23 so that a future Playground update cannot silently mix versions.
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";

const base = "https://quark-duck.agent-alpha.workers.dev/playground/";
const pins = {
  "robot.json": "7de1dc5ef7a7ce6cc547be0eb6bf3b72216b4a2a1888f449534f24aa54c4119a",
  "quark.glb": "9cf5e1e481fe28445bcc1b550dd651525da95b9b9396de8d561e734ac4328b37",
};
const sum = bytes => createHash("sha256").update(bytes).digest("hex");
await mkdir(".cache", { recursive: true });
for (const [name, pin] of Object.entries(pins)) {
  const file = ".cache/" + name;
  const old = await readFile(file).catch(error => {
    if (error.code !== "ENOENT") throw error;
  });
  if (old && sum(old) === pin) {
    console.log(name, "already verified");
    continue;
  }
  const response = await fetch(base + name, {signal: AbortSignal.timeout(30000)});
  if (!response.ok) throw Error(name + " returned HTTP " + response.status);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (sum(bytes) !== pin) throw Error("Unexpected version of " + name + ". Keep the matching V23 files together.");
  await writeFile(file, bytes);
  console.log(name, "verified");
}
