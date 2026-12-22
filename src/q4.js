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
export const tileRows = 4

export function wordLayout(read, pack) {
  const weights = (name, binding, fn) => `
@group(0) @binding(${binding}) var<storage, read> ${name}: array<u32>;
fn ${fn}(b: u32, word: u32) -> Terms {
  ${read(name)}
  let scale = unpack2x16float(scales)[b % 2u];
  let bytes = vec4u(codes) >> vec4u(0, 8, 16, 24);
  return Terms((vec4f(bytes & vec4u(15)) - 8.0) * scale,
               (vec4f((bytes >> vec4u(4)) & vec4u(15)) - 8.0) * scale);
}`
  const unpack = `struct Terms { lo: vec4f, hi: vec4f }${weights('w', 1, 'terms')}`
  return {
    pack,
    fused: n => projection(n, 'swiglu', unpack + weights('up', 3, 'upTerms'), 1),
    embedding: n => embedding(n, unpack),
    matvec: (n, mode) => projection(n, mode, unpack, 1),
    matmul: (n, mode, rows = tileRows) => rows === tileRows ?
      projection(n, mode, unpack, rows) : blocked(n, mode, unpack, rows),
    gather: (n, first, count) => gather(n, first, count, unpack),
  }
}

export const split = wordLayout(w => `
  let codes = ${w}[b * 4u + word];
  let scales = ${w}[arrayLength(&${w}) / 9u * 8u + b / 2u];`, splitQ4)

// Same lanes and arithmetic as split, reconstructing words from GGUF.
export const gguf = wordLayout(w => `
  let base = b * 9u / 2u;
  let scales = ${w}[base];
  let i = base + word;
  var codes = ${w}[i + 1u];
  if (b % 2u == 0u) { codes = (${w}[i] >> 16u) | (codes << 16u); }`)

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

// Each shard writes only the positions whose IDs it owns.
function gather(n, first, count, unpack) {
  return `
${unpack}
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> x: array<vec4f>;
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = ids[id.y] - ${first}u;
  if (row >= ${count}u) { return; }
  let b = id.x / 4u;
  let word = id.x % 4u;
  let t = terms(row * ${n / 32}u + b, word);
  let dst = id.y * ${n / 4}u + b * 8u + word;
  x[dst] = t.lo;
  x[dst + 4u] = t.hi;
}`
}

// Eight lanes per row, eight rows per workgroup. Each component still sums
// columns 64 apart. Reduce offsets 32, 16, 8, 4, 2, 1 as in sum64.
// Unroll the token tile to keep independent accumulators in registers.
// A single terms() fetch and unpack feeds every token in this tile.
function projection(n, mode, unpack, rows) {
  // For SwiGLU the two slots correspond to weights, not token rows.
  // Share the input loads and both barriers, with the same reduction tree.
  const fused = mode === 'swiglu'
  const slots = fused ? 2 : rows
  const each = fn => Array.from({ length: slots }, (_, i) => fn(i)).join('\n')
  return `
${unpack}
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
${mode === 'bias' ? '@group(0) @binding(3) var<storage, read> bias: array<f32>;' : ''}
var<workgroup> low: array<vec4f, ${64 * slots}>;
var<workgroup> high: array<vec4f, ${64 * slots}>;
@compute @workgroup_size(64) fn main(@builtin(num_workgroups) groups: vec3u,
                                      @builtin(workgroup_id) group: vec3u,
                                      @builtin(local_invocation_index) lane: u32) {
  let row = group.x * 8u + lane / 8u;
  let block = lane % 8u / 4u;
  let word = lane % 4u;
  let token = group.y * ${rows}u;
  ${each(i => `
  var lo${i} = vec4f(0);
  var hi${i} = vec4f(0);`)}
  for (var b = block; b < ${n / 32}u; b += 2u) {
    let t = terms(row * ${n / 32}u + b, word);
    ${fused ? `
    let u = upTerms(row * ${n / 32}u + b, word);
    let src = b * 8u + word;
    let a = x[src];
    let c = x[src + 4u];
    lo0 += a * t.lo;
    hi0 += c * t.hi;
    lo1 += a * u.lo;
    hi1 += c * u.hi;` : each(i => `
    let src${i} = (token + ${i}u) * ${n / 4}u + b * 8u + word;
    lo${i} += x[src${i}] * t.lo;
    hi${i} += x[src${i} + 4u] * t.hi;`)}
  }
  ${each(i => `
  let offset${i} = lane + ${64 * i}u;
  low[offset${i}] = lo${i};
  high[offset${i}] = hi${i};`)}
  workgroupBarrier();
  if (block == 0u) {
    ${each(i => `
    low[offset${i}] = (lo${i} + low[offset${i} + 4u]) + (hi${i} + high[offset${i} + 4u]);`)}
  }
  workgroupBarrier();
  if (lane % 8u == 0u) {
    ${fused ? 'var dots: vec2f;' : ''}
    ${each(i => `{
      let j = offset${i};
      let v = (low[j] + low[j + 2u]) + (low[j + 1u] + low[j + 3u]);
      let pair = v.xy + v.zw;
      let dot = pair.x + pair.y;
      ${fused ? `dots[${i}] = dot;` : `let dst = (token + ${i}u) * (groups.x * 8u) + row;
      y[dst] ${mode === 'add' ? '+=' : '='} dot ${mode === 'bias' ? '+ bias[row]' : ''};`}
    }`)}
    ${fused ? 'y[row] = dots.x / (1.0 + exp(-dots.x)) * dots.y;' : ''}
  }
}`
}

// One 8 x 8 grid of lanes. Each lane owns four adjacent channels and
// 1, 2 or 4 tokens. Stage a complete Q4 block in K before advancing.
// Consecutive lanes load consecutive words. The two barriers protect
// consumers from both incomplete loads and the next block's stores.
function blocked(n, mode, unpack, rows) {
  const each = fn => Array.from({ length: rows / 8 }, (_, i) => fn(i)).join('\n')
  return `
${unpack}
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4f>;
${mode === 'bias' ? '@group(0) @binding(3) var<storage, read> bias: array<vec4f>;' : ''}
var<workgroup> inputs: array<vec4f, ${rows * 8}>;
var<workgroup> weights: array<vec4f, 256>;
@compute @workgroup_size(64) fn main(@builtin(num_workgroups) groups: vec3u,
                                      @builtin(workgroup_id) group: vec3u,
                                      @builtin(local_invocation_index) lane: u32) {
  let token = group.y * ${rows}u;
  let channel = lane % 8u;
  ${each(i => `var sum${i} = vec4f(0);`)}
  for (var b = 0u; b < ${n / 32}u; b++) {
    for (var j = lane; j < ${rows * 8}u; j += 64u) {
      inputs[j] = x[(token + j / 8u) * ${n / 4}u + b * 8u + j % 8u];
    }
    for (var j = lane; j < 128u; j += 64u) {
      let t = terms((group.x * 32u + j / 4u) * ${n / 32}u + b, j % 4u);
      let dst = (j / 4u) * 8u + j % 4u;
      weights[dst] = t.lo;
      weights[dst + 4u] = t.hi;
    }
    workgroupBarrier();
    for (var k = 0u; k < 8u; k++) {
      let base = channel * 32u + k;
      let a = weights[base];
      let c = weights[base + 8u];
      let d = weights[base + 16u];
      let e = weights[base + 24u];
      ${each(i => `
      let v${i} = inputs[(lane / 8u + ${i * 8}u) * 8u + k];
      sum${i} += vec4f(dot(v${i}, a), dot(v${i}, c), dot(v${i}, d), dot(v${i}, e));`)}
    }
    workgroupBarrier();
  }
  let col = group.x * 8u + channel;
  ${each(i => `
  let dst${i} = (token + lane / 8u + ${i * 8}u) * (groups.x * 8u) + col;
  y[dst${i}] ${mode === 'add' ? '+=' : '='} sum${i}${mode === 'bias' ? ' + bias[col]' : ''};`)}
}`
}
