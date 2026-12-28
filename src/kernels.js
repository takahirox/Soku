import { subgroupSum } from './subgroups.js'
import { context, models } from './gguf.js'

// Each source specializes a small compute pipeline. All arithmetic after
// unpacking is f32, including on devices without shader-f16.
const step = '@group(0) @binding(0) var<uniform> step: vec2u;' // local embedding row, absolute position
const reduce = `
var<workgroup> partial: array<f32, 64>;
fn sum64(lane: u32, value: f32) -> f32 {
  partial[lane] = value;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { partial[lane] += partial[lane + stride]; }
    workgroupBarrier();
  }
  return partial[0];
}`

function unpack(format) {
  // Both quantized block sizes are 2 mod 4, so the scale may
  // reside in either half of a word. Q4 pairs elements i and i+16.
  const body = {
    f16: 'return unpack2x16float(w[i / 2u])[i % 2u];',
    q4_0: `
      let start = (i / 32u) * 18u;
      let packed = byte(start + 2u + i % 16u);
      let q = (packed >> ((i / 16u % 2u) * 4u)) & 15u;
      return scale(start) * (f32(q) - 8.0);`,
    // GGML Q6_K packs two 128-value halves. Each group of four
    // 32-value planes shares high bits and pairs of low nibbles.
    q6_k: `
      let start = (i / 256u) * 210u;
      let halfIndex = (i / 128u) % 2u;
      let plane = (i / 32u) % 4u;
      let lo = byte(start + halfIndex * 64u + i % 64u);
      let hi = byte(start + 128u + halfIndex * 32u + i % 32u);
      let bits = ((lo >> (4u * (plane / 2u))) & 15u) | (((hi >> (2u * plane)) & 3u) << 4u);
      let factor = byte(start + 192u + (i / 16u) % 16u);
      return scale(start + 208u) * f32(i32(factor << 24u) >> 24u) * (f32(bits) - 32.0);`,
    q8_0: `
      let start = (i / 32u) * 34u;
      let q = byte(start + 2u + i % 32u);
      return scale(start) * f32(i32(q << 24u) >> 24u);`,
  }[format]
  if (!body) throw Error('Unsupported matrix format ' + format)
  return `
    @group(0) @binding(1) var<storage, read> w: array<u32>;
    fn byte(i: u32) -> u32 { return (w[i/4u] >> (8u * (i%4u))) & 255u; }
    fn scale(i: u32) -> f32 { return unpack2x16float(w[i/4u])[(i/2u)%2u]; }
    fn weight(i: u32) -> f32 { ${body} }`
}

export const embedding = (format, n) => `
${step}
${unpack(format)}
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  x[id.x] = weight(step.x * ${n}u + id.x);
}`

export const matvec = (format, n, mode = 'write') => `
${reduce}
${unpack(format)}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
${mode === 'bias' ? '@group(0) @binding(3) var<storage, read> bias: array<f32>;' : ''}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u,
                                      @builtin(local_invocation_index) lane: u32) {
  let row = group.x;
  var acc = 0.0;
  for (var i = lane; i < ${n}u; i += 64u) {
    acc += x[i] * weight(row * ${n}u + i);
  }
  let dot = sum64(lane, acc);
  if (lane == 0u) {
    y[row] ${mode === 'add' ? '+=' : '='} dot ${mode === 'bias' ? '+ bias[row]' : ''};
  }
}`

function normalize(half, subgroup = false) {
  const value = 'x[base+i] * factor * w[i]'
  return `${half ? 'enable f16;' : ''}
${subgroup ? subgroupSum : reduce}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<${half ? 'f16' : 'f32'}>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u,
                                     ${subgroup ? '@builtin(subgroup_id) id: u32, @builtin(num_subgroups) count: u32,' : ''}
                                     @builtin(local_invocation_index) lane: u32) {
  let n = arrayLength(&w);
  let base = group.y * n;
  var acc = 0.0;
  for (var i = lane; i < n; i += 64u) { acc += x[base+i] * x[base+i]; }
  let factor = inverseSqrt(sum64(${subgroup ? 'id, count' : 'lane'}, acc) / f32(n) + 1e-6);
  for (var i = lane; i < n; i += 64u) { y[base+i] = ${half ? `f16(clamp(${value}, -65504.0, 65504.0))` : value}; }
}`
}

export const subgroupRmsHalf = normalize(true, true)
export const rms = normalize(false)
export const rmsHalf = normalize(true)

export const swiglu = `
@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u,
                                     @builtin(num_workgroups) groups: vec3u) {
  let i = id.y * groups.x * 64u + id.x;
  let g = gate[i];
  gate[i] = g / (1.0 + exp(-g)) * up[i];
}`

// Use the same f32 operations for the original shader and the optional
// prefill table. One workgroup fills a position in NeoX pair order.
const coefficients = half => `  let theta = f32(position) * pow(1000000.0, -f32(lane) / ${half}.0);
  let c = cos(theta);
  let s = sin(theta);`

export function ropeTable({ headSize }) {
  const half = headSize / 2
  return `
@group(0) @binding(0) var<storage, read_write> table: array<vec2f>;
@compute @workgroup_size(${half}) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let position = group.x;
${coefficients(half)}
  table[position * ${half}u + lane] = vec2f(c, s);
}`
}

// After all K/V reads, move the final live row to slot zero for the
// one-row suffix. Each invocation owns both ends of its copy.
export const lastRow = `
enable f16;
${step}
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> norm: array<vec4h>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u,
                                     @builtin(num_workgroups) groups: vec3u) {
  let src = (step.x - 1u) * groups.x * 64u + id.x;
  x[id.x] = x[src];
  norm[id.x] = norm[src];
}`

export function attentionKernels({ heads, kvHeads, headSize, kv, context: capacity = context }, lookup = false, cache = false, only) {
  const type = cache ? 'f16' : 'f32'
  const enable = cache ? 'enable f16;' : ''
  const store = x => cache ? `f16(clamp(${x}, -65504.0, 65504.0))` : x
  const load = x => cache ? `f32(${x})` : x
  const half = headSize / 2
  // Rotate split halves (NeoX layout). Only the two KV heads write to cache.
  const query = only !== 'kv'
  const write = only !== 'q'
  const rotate = `${enable}
${step}
${query ? '@group(0) @binding(1) var<storage, read_write> q: array<f32>;' : ''}
${write ? `@group(0) @binding(${query ? 2 : 1}) var<storage, read> k: array<f32>;
@group(0) @binding(${query ? 3 : 2}) var<storage, read> v: array<f32>;
@group(0) @binding(${query ? 4 : 3}) var<storage, read_write> keys: array<${type}>;
@group(0) @binding(${query ? 5 : 4}) var<storage, read_write> values: array<${type}>;` : ''}${lookup ? '\n@group(0) @binding(6) var<storage, read> coefficients: array<vec2f>;' : ''}
@compute @workgroup_size(${half}) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let position = step.y + group.y;
${lookup ? `  let pair = coefficients[position * ${half}u + lane];
  let c = pair.x;
  let s = pair.y;` : coefficients(half)}
  ${query ? `let i = (group.y * ${heads}u + group.x) * ${headSize}u + lane;
  let a = q[i];
  let b = q[i+${half}u];
  q[i] = c*a - s*b;
  q[i+${half}u] = s*a + c*b;
  ` : ''}
  ${write ? `if (group.x < ${kvHeads}u) {
    let j = position * ${kv}u + group.x * ${headSize}u + lane;
    let source = group.y * ${kv}u + group.x * ${headSize}u + lane;
    keys[j] = ${store(`c*k[source] - s*k[source+${half}u]`)};
    keys[j+${half}u] = ${store(`s*k[source] + c*k[source+${half}u]`)};
    values[j] = ${store(`v[source]`)};
    values[j+${half}u] = ${store(`v[source+${half}u]`)};
  }` : ''}
}`

  const attention = `${enable}
${step}
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<${type}>;
@group(0) @binding(3) var<storage, read> values: array<${type}>;
@group(0) @binding(4) var<storage, read_write> outVec: array<f32>;
var<workgroup> scores: array<f32, ${context}>;
@compute @workgroup_size(${headSize}) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let position = step.y + group.y;
  let head = (group.y * ${heads}u + group.x) * ${headSize}u;
  let kv = (group.x / ${heads / kvHeads}u) * ${headSize}u;
  ${capacity > context ? `
  var peak = -3.402823466e38f;
  var total = 0.0;
  var result = 0.0;
  // All lanes visit the same causal tiles. Rescale the partial numerator
  // and denominator whenever the running maximum increases.
  for (var base = 0u; base <= position; base += ${context}u) {
    let count = min(${context}u, position + 1u - base);
    for (var t = lane; t < count; t += ${headSize}u) {
      var score = 0.0;
      for (var j = 0u; j < ${headSize}u; j++) {
        score += q[head+j] * ${load(`keys[(base+t)*${kv}u + kv+j]`)};
      }
      scores[t] = score * ${1 / Math.sqrt(headSize)};
    }
    workgroupBarrier();
    let old = peak;
    for (var t = 0u; t < count; t++) { peak = max(peak, scores[t]); }
    let scale = exp(old - peak);
    total *= scale;
    result *= scale;
    for (var t = 0u; t < count; t++) {
      let p = exp(scores[t] - peak);
      result += p * ${load(`values[(base+t)*${kv}u + kv+lane]`)};
      total += p;
    }
    workgroupBarrier();
  }` : `  for (var t = lane; t <= position; t += ${headSize}u) {
    var score = 0.0;
    for (var j = 0u; j < ${headSize}u; j++) {
      score += q[head+j] * ${load(`keys[t*${kv}u + kv+j]`)};
    }
    scores[t] = score * ${1 / Math.sqrt(headSize)};
  }
  workgroupBarrier();
  var peak = scores[0];
  for (var t = 1u; t <= position; t++) { peak = max(peak, scores[t]); }
  var total = 0.0;
  var result = 0.0;
  for (var t = 0u; t <= position; t++) {
    let p = exp(scores[t] - peak);
    result += p * ${load(`values[t*${kv}u + kv+lane]`)};
    total += p;
  }
`}
  outVec[head+lane] = result / total;
}`
  return { rotate, attention }
}
export const { rotate, attention } = attentionKernels(models.q4_0)
