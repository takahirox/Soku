// A shard contains whole pairs of 32-weight blocks. Keep the codes first
// and copy the scale bits verbatim, including signed zero and NaN payloads.
export function splitQ4(bytes, destination = new Uint8Array(bytes.length)) {
  if (!bytes.length || bytes.length % 36 || destination.length < bytes.length)
    throw Error('Expected Q4 block pairs and sufficient staging space')
  const src = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2)
  const dst = new Uint16Array(destination.buffer, destination.byteOffset, src.length)
  const blocks = src.length / 9
  for (let b = 0; b < blocks; b++) {
    dst[blocks * 8 + b] = src[b * 9]
    for (let j = 0; j < 8; j++) dst[b * 8 + j] = src[b * 9 + 1 + j]
  }
  return destination.subarray(0, bytes.length)
}

// Each lane expands one aligned word (four columns and their +16 partners).
export function wordLayout(read, pack) {
  const unpack = `
@group(0) @binding(1) var<storage, read> w: array<u32>;
struct Terms { lo: vec4f, hi: vec4f }
fn terms(b: u32, word: u32) -> Terms {
  ${read}
  let scale = unpack2x16float(scales)[b % 2u];
  let bytes = vec4u(codes) >> vec4u(0, 8, 16, 24);
  return Terms((vec4f(bytes & vec4u(15)) - 8.0) * scale,
               (vec4f((bytes >> vec4u(4)) & vec4u(15)) - 8.0) * scale);
}`
  return {
    pack,
    embedding: n => embedding(n, unpack),
    matvec: (n, mode) => matvec(n, mode, unpack),
  }
}

export const split = wordLayout(`
  let codes = w[b * 4u + word];
  let scales = w[arrayLength(&w) / 9u * 8u + b / 2u];`, splitQ4)

// Chrome reports an empty device string. Dawn identifies the chip. Keep
// unknown architectures, fallback adapters and other named GPUs on GGUF.
export function selectQ4({ vendor, architecture, fallback, device }) {
  return vendor === 'apple' && architecture === 'metal-3' && fallback === false &&
    (device === '' || device === 'apple-m4-max') ? split : null
}

function embedding(n, unpack) {
  return `
${unpack}
@group(0) @binding(0) var<uniform> step: vec2u;
@group(0) @binding(2) var<storage, read_write> x: array<vec4f>;
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let b = id.x / 4u;
  let word = id.x % 4u;
  let t = terms(step.x * ${n / 32}u + b, word);
  x[b * 8u + word] = t.lo;
  x[b * 8u + word + 4u] = t.hi;
}`
}

// Eight lanes per row, eight rows per workgroup. Each component still sums
// columns 64 apart. Reduce offsets 32, 16, 8, 4, 2, 1 as in sum64.
function matvec(n, mode, unpack) {
  return `
${unpack}
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
${mode === 'bias' ? '@group(0) @binding(3) var<storage, read> bias: array<f32>;' : ''}
var<workgroup> low: array<vec4f, 64>;
var<workgroup> high: array<vec4f, 64>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u,
                                      @builtin(local_invocation_index) lane: u32) {
  let row = group.x * 8u + lane / 8u;
  let block = lane % 8u / 4u;
  let word = lane % 4u;
  var lo = vec4f(0);
  var hi = vec4f(0);
  for (var b = block; b < ${n / 32}u; b += 2u) {
    let t = terms(row * ${n / 32}u + b, word);
    lo += x[b * 8u + word] * t.lo;
    hi += x[b * 8u + word + 4u] * t.hi;
  }
  low[lane] = lo;
  high[lane] = hi;
  workgroupBarrier();
  if (block == 0u) {
    low[lane] = (lo + low[lane + 4u]) + (hi + high[lane + 4u]);
  }
  workgroupBarrier();
  if (lane % 8u == 0u) {
    let v = (low[lane] + low[lane + 2u]) + (low[lane + 1u] + low[lane + 3u]);
    let pair = v.xy + v.zw;
    let dot = pair.x + pair.y;
    y[row] ${mode === 'add' ? '+=' : '='} dot ${mode === 'bias' ? '+ bias[row]' : ''};
  }
}`
}
