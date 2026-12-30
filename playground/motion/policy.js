// The walking policy's forward pass in plain JavaScript, so that the page needs no 3.7 MB runtime for a network of
// 220,000 weights. Reads the .onnx file itself (a little protobuf) and runs the handful of operators such a policy is
// made of. Anything it does not know, it refuses to load.

function varint(b, i) {
  let v = 0, m = 1, c;
  do {
    c = b[i++];
    v += (c & 127) * m;
    m *= 128;
  } while (c > 127);
  return [v, i];
}

/** The fields of one protobuf message: [number, wire type, value]. */
function* fields(b) {
  for (let i = 0; i < b.length; ) {
    let k, v;
    [k, i] = varint(b, i);
    const wire = k & 7, num = k >>> 3;
    if (wire === 0) [v, i] = varint(b, i);
    else if (wire === 2) {
      let n;
      [n, i] = varint(b, i);
      v = b.subarray(i, i + n);
      i += n;
    } else if (wire === 5) {
      v = b.subarray(i, i + 4);
      i += 4;
    } else if (wire === 1) {
      v = b.subarray(i, i + 8);
      i += 8;
    } else throw new Error("not an onnx file");
    yield [num, wire, v];
  }
}

const text = (u) => new TextDecoder().decode(u);
const f32 = (u) => new DataView(u.buffer, u.byteOffset, 4).getFloat32(0, true);

function tensor(b) {
  const dims = [];
  let name = "", type = 0, raw = null;
  const floats = [];
  for (const [n, w, v] of fields(b)) {
    if (n === 1) {
      if (w === 0) dims.push(v);
      else for (let i = 0; i < v.length; ) {
        let d;
        [d, i] = varint(v, i);
        dims.push(d);
      }
    } else if (n === 2) type = v;
    else if (n === 8) name = text(v);
    else if (n === 9) raw = v;
    else if (n === 4) {
      if (w === 5) floats.push(f32(v));
      else for (let i = 0; i < v.length; i += 4) floats.push(f32(v.subarray(i, i + 4)));
    }
  }
  if (type === 10 && raw) {
    // half precision: the same weights to three or four digits, in half the bytes
    const v = new DataView(raw.buffer, raw.byteOffset, raw.length), data = new Float32Array(raw.length / 2);
    for (let i = 0; i < data.length; i++) {
      const h = v.getUint16(2 * i, true), e = (h >> 10) & 31, m = h & 1023;
      data[i] = (h & 32768 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : m * 2 ** -24);
    }
    return { name, dims, data };
  }
  if (type !== 1) return { name, dims, data: null };
  return { name, dims, data: raw ? new Float32Array(raw.slice().buffer) : Float32Array.from(floats) };
}

const BINARY = { Add: (a, b) => a + b, Sub: (a, b) => a - b, Mul: (a, b) => a * b, Div: (a, b) => a / b };
const UNARY = {
  Sigmoid: (x) => 1 / (1 + Math.exp(-x)), Tanh: Math.tanh, Relu: (x) => (x > 0 ? x : 0), Elu: (x) => (x > 0 ? x : Math.expm1(x)), Identity: (x) => x,
};

/** @param {Uint8Array} file  @returns {{run: (obs: Float32Array) => Float32Array, inputSize: number, outputSize: number}} */
export function loadPolicy(file) {
  let graph = null;
  for (const [n, , v] of fields(file)) if (n === 7) graph = v;
  if (!graph) throw new Error("the policy file holds no network");
  const consts = {}, nodes = [];
  let input = null, output = null;
  for (const [n, , v] of fields(graph)) {
    if (n === 5) {
      const t = tensor(v);
      consts[t.name] = t;
    } else if (n === 1) {
      const node = { in: [], out: [], op: "", attr: {} };
      for (const [a, , c] of fields(v)) {
        if (a === 1) node.in.push(text(c));
        else if (a === 2) node.out.push(text(c));
        else if (a === 4) node.op = text(c);
        else if (a === 5) {
          let key = "", val = 0;
          for (const [x, w, y] of fields(c)) {
            if (x === 1) key = text(y);
            else if (x === 2 && w === 5) val = f32(y);
            else if (x === 3 && w === 0) val = y;
          }
          node.attr[key] = val;
        }
      }
      nodes.push(node);
    } else if (n === 11 && !input) for (const [a, , c] of fields(v)) if (a === 1) input = text(c);
    if (n === 12 && !output) for (const [a, , c] of fields(v)) if (a === 1) output = text(c);
  }
  // compile: each node becomes a function that fills its own array
  const size = { };
  const slot = {};
  const steps = [];
  const inputSize = (() => {
    for (const nd of nodes) if (nd.in.includes(input)) for (const o of nd.in) if (consts[o]) {
      const d = consts[o].dims;
      return nd.op === "Gemm" ? (nd.attr.transB ? d[1] : d[0]) : nd.op === "MatMul" ? d[0] : consts[o].data.length;
    }
    throw new Error("cannot tell the policy's input size");
  })();
  size[input] = inputSize;
  slot[input] = new Float32Array(inputSize);
  const get = (name) => (consts[name] ? consts[name].data : slot[name]);
  for (const nd of nodes) {
    const [a, b, c] = nd.in;
    const out = nd.out[0];
    if (nd.op === "Gemm" || nd.op === "MatMul") {
      const W = consts[b];
      if (!W) throw new Error("the policy multiplies by something that is not a weight");
      const transposed = nd.op === "Gemm" && nd.attr.transB; // stored [out, in]
      const nIn = transposed ? W.dims[1] : W.dims[0], nOut = transposed ? W.dims[0] : W.dims[1];
      let w = W.data;
      if (!transposed) {
        w = new Float32Array(nIn * nOut);
        for (let i = 0; i < nIn; i++) for (let j = 0; j < nOut; j++) w[j * nIn + i] = W.data[i * nOut + j];
      }
      const bias = c ? consts[c].data : null;
      if (size[a] !== nIn) throw new Error(`the policy's layers do not fit: ${size[a]} into ${nIn}`);
      const x = slot[a], y = (slot[out] = new Float32Array(nOut));
      size[out] = nOut;
      steps.push(() => {
        for (let j = 0, o = 0; j < nOut; j++) {
          let s = bias ? bias[j] : 0, i = 0;
          for (; i + 3 < nIn; i += 4, o += 4) s += w[o] * x[i] + w[o + 1] * x[i + 1] + w[o + 2] * x[i + 2] + w[o + 3] * x[i + 3];
          for (; i < nIn; i++, o++) s += w[o] * x[i];
          y[j] = s;
        }
      });
    } else if (BINARY[nd.op]) {
      const f = BINARY[nd.op], x = get(a), z = get(b), n = Math.max(x.length, z.length);
      const y = (slot[out] = new Float32Array(n)), xi = x.length === 1 ? 0 : 1, zi = z.length === 1 ? 0 : 1;
      size[out] = n;
      steps.push(() => {
        for (let i = 0; i < n; i++) y[i] = f(x[i * xi], z[i * zi]);
      });
    } else if (UNARY[nd.op]) {
      const f = UNARY[nd.op], x = get(a), y = (slot[out] = new Float32Array(x.length));
      size[out] = x.length;
      steps.push(() => {
        for (let i = 0; i < x.length; i++) y[i] = f(x[i]);
      });
    } else throw new Error(`the policy uses ${nd.op}, which this page cannot run`);
  }
  const x = slot[input], y = slot[output] || slot[nodes[nodes.length - 1].out[0]];
  return {
    inputSize, outputSize: y.length,
    run(obs) {
      x.set(obs);
      for (const s of steps) s();
      return y;
    },
  };
}
