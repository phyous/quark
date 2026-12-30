import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import loadMujoco from "./mujoco.js";
import { simulation, controller, weights } from "./simulation.js";

const message = document.querySelector("#message");
const moves = {
  // Forward and left speeds in m/s, turn rate in rad/s.
  ArrowUp: [0.18, 0, 0], ArrowDown: [-0.12, 0, 0],
  ArrowLeft: [0, 0.10, 0], ArrowRight: [0, -0.10, 0],
  q: [0, 0, 1.0], e: [0, 0, -1.0],
};

function controls(body) {
  const held = new Set();
  const buttons = [...document.querySelectorAll("[data-key]")];
  function press(key, down) {
    if (down) held.add(key);
    else held.delete(key);
    for (const b of buttons) b.classList.toggle("active", held.has(b.dataset.key));
  }
  for (const b of buttons) {
    const key = b.dataset.key;
    b.onpointerdown = event => {
      b.setPointerCapture(event.pointerId);
      press(key, true);
    };
    b.onlostpointercapture = () => press(key, false);
    b.onkeydown = e => { if (e.key === " " || e.key === "Enter") press(key, true); };
    b.onkeyup = e => { if (e.key === " " || e.key === "Enter") press(key, false); };
    b.onblur = () => press(key, false);
  }
  for (const type of ["keydown", "keyup"]) window.addEventListener(type, e => {
    if (e.ctrlKey || e.altKey || e.metaKey || !Object.hasOwn(moves, e.key)) return;
    e.preventDefault();
    press(e.key, type === "keydown");
  });
  window.addEventListener("blur", () => {
    held.clear();
    for (const b of buttons) b.classList.remove("active");
  });
  document.querySelector("#push").onclick = () => {
    if (!body.riser.phase) body.shove(1.5, 0);
  };
  document.querySelector("#reset").onclick = () => {
    body.place(0, 0, 0);
    body.falls = 0;
    message.textContent = "";
  };
  return () => {
    const cmd = [0, 0, 0, 0, 0, 0, 0]; // last four command the neck and head
    for (const key of held) moves[key].forEach((v, i) => { cmd[i] += v; });
    return cmd;
  };
}

// Each mesh is fixed to a simulated rigid body. MuJoCo reports its world
// orientation in wxyz order and the bind matrices are stored row-major.
function bind(scene, gltf, info) {
  const parts = [];
  const lens = new T.MeshStandardMaterial({ color: 0x08132b, metalness: .26, roughness: .25 });
  gltf.scene.updateMatrixWorld(true);
  gltf.scene.traverse(node => {
    if (!node.isMesh) return;
    const label = node.name.startsWith("eye_") ? "head" : node.name.replaceAll("_", " ");
    const { body, inv } = info.bind[label];
    const mesh = new T.Mesh(node.geometry, node.name.startsWith("eye_") ? lens : node.material);
    mesh.matrixAutoUpdate = false;
    mesh.castShadow = true;
    const local = new T.Matrix4().fromArray(inv).transpose().multiply(node.matrixWorld);
    parts.push({ mesh, local, id: info.bodies.indexOf(body) });
    scene.add(mesh);
  });
  const q = new T.Quaternion();
  return ({ xpos, xquat }) => {
    for (const { mesh, local, id } of parts) {
      const j = 4 * id, i = 3 * id;
      q.set(xquat[j + 1], xquat[j + 2], xquat[j + 3], xquat[j]);
      mesh.matrix.makeRotationFromQuaternion(q).setPosition(xpos[i], xpos[i + 1], xpos[i + 2]).multiply(local);
      mesh.matrixWorldNeedsUpdate = true;
    }
  };
}

function view(body, gltf) {
  const canvas = document.querySelector("canvas");
  const renderer = new T.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  const scene = new T.Scene();
  scene.background = new T.Color(0x061220);
  scene.fog = new T.FogExp2(0x061220, 0.47);
  const camera = new T.PerspectiveCamera(42, 1, 0.02, 14);
  camera.up.set(0, 0, 1);
  const resize = () => {
    const { clientWidth: w, clientHeight: h } = canvas;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(canvas);
  resize();
  const floor = new T.Mesh(new T.PlaneGeometry(24, 24), new T.MeshStandardMaterial({ color: 0x183046 }));
  floor.receiveShadow = true;
  const grid = new T.GridHelper(24, 120, 0x62879f, 0x3e5d76);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = 0.001;
  const key = new T.DirectionalLight(0xfff5e8, 2.9);
  key.castShadow = true;
  Object.assign(key.shadow.camera, { left: -.6, right: .6, top: .6, bottom: -.6, near: .1, far: 4 });
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.normalBias = .001;
  const rim = new T.DirectionalLight(0x81ccff, 2.8);
  rim.position.set(-2, 1, 1);
  scene.add(floor, grid, new T.HemisphereLight(0xe7f7ff, 0x8aacc2, 1.6), key, key.target, rim);
  const pose = bind(scene, gltf, body.info);
  const eye = new T.Vector3(0.80, -0.46, 0.215);
  const center = new T.Vector3();
  return () => {
    const [x, y] = body.data.qpos;
    center.set(x, y, 0.246);
    camera.position.copy(center).add(eye);
    camera.lookAt(center);
    key.target.position.copy(center);
    key.position.set(x + 1, y - .75, 2);
    floor.position.set(Math.round(x), Math.round(y), 0);
    grid.position.set(Math.round(x), Math.round(y), 0.001);
    pose(body.data);
    renderer.render(scene, camera);
  };
}

async function main() {
  const [mujoco, info, files, gltf] = await Promise.all([
    loadMujoco(), fetch("robot.json").then(r => r.json()),
    Promise.all(weights.map(async name => new Uint8Array(await (await fetch(name)).arrayBuffer()))),
    new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync("quark.glb"),
  ]);
  const body = simulation(mujoco, info, files);
  const draw = view(body, gltf), command = controls(body);
  const policy = document.querySelector("#policy"), speed = document.querySelector("#speed"), falls = document.querySelector("#falls");
  message.textContent = "";
  let last = performance.now(), pending = 0, next = 0;
  function tick(now) {
    // Limit catch-up on a slow device or after switching tabs. Each policy
    // tick still gets ten MuJoCo substeps at a fixed 2 ms each.
    pending += Math.min(.08, (now - last) / 1000);
    last = now;
    while (pending >= body.dt && !message.textContent) {
      const state = body.step(command());
      if (state.help) message.textContent = "Recovery timed out. Press Reset to stand Quark up.";
      pending -= body.dt;
    }
    if (message.textContent) pending = 0;
    if (now >= next) {
      next = now + 100;
      policy.textContent = controller(body);
      speed.textContent = Math.hypot(...body.state().vel).toFixed(2) + " m/s";
      falls.textContent = body.falls;
    }
    draw();
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

main().catch(error => {
  console.error(error);
  message.textContent = "Couldn’t start. Check WebGL 2 support and run npm run fetch.";
});
