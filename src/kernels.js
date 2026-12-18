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

export const rms = `
${reduce}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let n = arrayLength(&w);
  let base = group.y * n;
  var acc = 0.0;
  for (var i = lane; i < n; i += 64u) { acc += x[base+i] * x[base+i]; }
  let factor = inverseSqrt(sum64(lane, acc) / f32(n) + 1e-6);
  for (var i = lane; i < n; i += 64u) { y[base+i] = x[base+i] * factor * w[i]; }
}`

export const swiglu = `
@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u,
                                     @builtin(num_workgroups) groups: vec3u) {
  let i = id.y * groups.x * 64u + id.x;
  let g = gate[i];
  gate[i] = g / (1.0 + exp(-g)) * up[i];
}`

// Rotate split halves (NeoX layout). Only the two KV heads write to cache.
export const rotate = `
${step}
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> keys: array<f32>;
@group(0) @binding(5) var<storage, read_write> values: array<f32>;
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let position = step.y + group.y;
  let theta = f32(position) * pow(1000000.0, -f32(lane) / 32.0);
  let c = cos(theta);
  let s = sin(theta);
  let i = (group.y * 14u + group.x) * 64u + lane;
  let a = q[i];
  let b = q[i+32u];
  q[i] = c*a - s*b;
  q[i+32u] = s*a + c*b;
  if (group.x < 2u) {
    let j = position * 128u + group.x * 64u + lane;
    let source = group.y * 128u + group.x * 64u + lane;
    keys[j] = c*k[source] - s*k[source+32u];
    keys[j+32u] = s*k[source] + c*k[source+32u];
    values[j] = v[source];
    values[j+32u] = v[source+32u];
  }
}`

export const attention = `
${step}
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read_write> outVec: array<f32>;
var<workgroup> scores: array<f32, 512>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let position = step.y + group.y;
  let head = (group.y * 14u + group.x) * 64u;
  let kv = (group.x / 7u) * 64u;
  for (var t = lane; t <= position; t += 64u) {
    var score = 0.0;
    for (var j = 0u; j < 64u; j++) {
      score += q[head+j] * keys[t*128u + kv+j];
    }
    scores[t] = score * 0.125;
  }
  workgroupBarrier();
  var peak = scores[0];
  for (var t = 1u; t <= position; t++) { peak = max(peak, scores[t]); }
  var total = 0.0;
  var result = 0.0;
  for (var t = 0u; t <= position; t++) {
    let p = exp(scores[t] - peak);
    result += p * values[t*128u + kv+lane];
    total += p;
  }
  outVec[head+lane] = result / total;
}`
