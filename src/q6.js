import { SetupError } from './gpu.js'

// A stripe owns four adjacent columns in each of four 32-value planes.
// Odd 210-byte blocks start halfway through a word. Even the last
// straddling scale byte is followed by the two bytes of the super-scale.
export const unpack = `
@group(0) @binding(1) var<storage, read> w: array<u32>;
fn word(base: u32, index: u32) -> u32 {
  let i = base / 2u + index;
  let a = w[i];
  if (base % 2u == 0u) { return a; }
  return (a >> 16u) | (w[i + 1u] << 16u);
}
fn bytes(a: u32) -> vec4u {
  return (vec4u(a) >> vec4u(0, 8, 16, 24)) & vec4u(255);
}
fn decode(lo: vec4u, hi: vec4u, scale: f32) -> vec4f {
  let code = (lo & vec4u(15)) | ((hi & vec4u(3)) << vec4u(4));
  return scale * (vec4f(code) - 32.0);
}
fn stripe(block: u32, s: u32) -> mat4x4f {
  let base = block * 105u;
  let h = s / 8u;
  let j = s % 8u;
  let a = bytes(word(base, h * 16u + j));
  let b = bytes(word(base, h * 16u + j + 8u));
  let hi = bytes(word(base, 32u + s));
  let d = unpack2x16float(w[base / 2u + 52u])[base % 2u];
  let scales = vec2u(word(base, 48u + h * 2u), word(base, 49u + h * 2u));
  let shift = vec4u(24, 8, 24, 8) - vec4u(j / 4u * 8u);
  let f = d * vec4f(bitcast<vec4i>(scales.xxyy << shift) >> vec4u(24));
  return mat4x4f(decode(a, hi, f.x), decode(b, hi >> vec4u(2), f.y),
    decode(a >> vec4u(4), hi >> vec4u(4), f.z),
    decode(b >> vec4u(4), hi >> vec4u(6), f.w));
}`

export function q6Layout(lanes) {
  if (![8, 16, 32].includes(lanes)) throw Error('Invalid Q6_K lane count')
  const rows = 64 / lanes
  return { rows, matvec(n) {
    if (![1536, 2048, 3584, 5120].includes(n)) throw Error('Invalid Q6_K width')
    return `
${unpack}
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let row = group.x * ${rows}u + lane / ${lanes}u;
  let local = lane % ${lanes}u;
  var acc = vec4f(0);
  for (var i = local; i < ${n / 16}u; i += ${lanes}u) {
    let v = stripe(row * ${n / 256}u + i / 16u, i % 16u);
    let k = i / 8u * 32u + i % 8u;
    acc += x[k] * v[0];
    acc += x[k + 8u] * v[1];
    acc += x[k + 16u] * v[2];
    acc += x[k + 24u] * v[3];
  }
  part[lane] = (acc.x + acc.z) + (acc.y + acc.w);
  for (var stride = ${lanes / 2}u; stride > 1u; stride >>= 1u) {
    workgroupBarrier();
    if (local < stride) { part[lane] += part[lane + stride]; }
  }
  workgroupBarrier();
  if (local == 0u) { y[row] = part[lane] + part[lane + 1u]; }
}`
  } }
}

// A zero override freezes the scalar control in the matched experiments.
export function selectedLanes(info, width) {
  if (info.fallback !== false) return 0
  return [2048, 3584, 5120].includes(width) ? 16 : width === 1536 ? 8 : 0
}

export async function q6Output(gpu, tensor, lanes, build) {
  const layout = q6Layout(lanes)
  if ([1536, 2048, 3584, 5120].includes(tensor.n) && tensor.parts.every(p => p.count % layout.rows === 0)) {
    try {
      const runs = await gpu.setupOptional('Q6_K projection', () => build(layout))
      // Confirm the actual module, not just the requested layout. A null
      // tensor layout must not silently select the generic shader.
      if (!gpu.pipelines.has(layout.matvec(tensor.n))) throw Error('Missing Q6_K pipeline')
      gpu.q6Lanes = lanes
      return runs
    } catch (error) {
      if (!(error instanceof SetupError)) throw error
      gpu.check()
      gpu.q6Fallback = error.message
    }
  }
  return build(null)
}
