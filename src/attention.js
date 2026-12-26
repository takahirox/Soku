import { context } from './gguf.js'

// step.x is the live row count for a slab. step.y is its absolute start.
function bindings(type, { cache, output } = {}) {
  return `${cache || output ? 'enable f16;' : ''}
@group(0) @binding(0) var<uniform> step: vec2u;
@group(0) @binding(1) var<storage, read> q: array<${type}>;
@group(0) @binding(2) var<storage, read> keys: array<${cache ? 'vec4h' : type}>;
@group(0) @binding(3) var<storage, read> values: array<${cache ? 'vec4h' : type}>;
@group(0) @binding(4) var<storage, read_write> outVec: array<${output ? 'vec4h' : type}>;`
}

// Keep the original dot and value traversal. Sixteen disjoint stripes
// reduce the live prefix. Read only stripes with at least one element.
function shared({ heads, kvHeads, headSize, kv }) {
  return `${bindings('f32')}
var<workgroup> scores: array<f32, ${context}>;
var<workgroup> peaks: array<f32, 16>;
var<workgroup> sums: array<f32, 16>;
@compute @workgroup_size(${headSize}) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let position = step.y + group.y;
  let head = (group.y * ${heads}u + group.x) * ${headSize}u;
  let kv = (group.x / ${heads / kvHeads}u) * ${headSize}u;
  if (position == 0u) {
    outVec[head+lane] = values[kv+lane];
    return;
  }
  for (var t = lane; t <= position; t += ${headSize}u) {
    var score = 0.0;
    for (var j = 0u; j < ${headSize}u; j++) {
      score += q[head+j] * keys[t*${kv}u + kv+j];
    }
    scores[t] = score * ${1 / Math.sqrt(headSize)};
  }
  workgroupBarrier();
  let count = min(16u, position + 1u);
  if (lane < count) {
    var peak = scores[lane];
    for (var t = lane + 16u; t <= position; t += 16u) { peak = max(peak, scores[t]); }
    peaks[lane] = peak;
  }
  workgroupBarrier();
  if (lane < count) {
    var peak = peaks[0];
    for (var i = 1u; i < count; i++) { peak = max(peak, peaks[i]); }
    var sum = 0.0;
    for (var t = lane; t <= position; t += 16u) {
      let p = exp(scores[t] - peak);
      scores[t] = p;
      sum += p;
    }
    sums[lane] = sum;
  }
  workgroupBarrier();
  var total = 0.0;
  for (var i = 0u; i < count; i++) { total += sums[i]; }
  var result = 0.0;
  for (var t = 0u; t <= position; t++) {
    result += scores[t] * values[t*${kv}u + kv+lane];
  }
  outVec[head+lane] = result / total;
}`
}

// Share each 16-key panel across queries. Recycle its storage for V.
// Each lane computes one score, then owns 4 or 8 output channels.
// In the combined arm each lane also publishes one exponential.
function blocked({ heads, kvHeads, headSize, kv }, combine, rows, span, stage, storage) {
  const widen = x => storage?.cache ? `vec4f(${x})` : x
  const store = x => storage?.output ? `vec4h(clamp(${x}, vec4f(-65504), vec4f(65504)))` : x
  // One stripe of 16 lanes per (row, query head). All stripes in
  // a workgroup share the same KV head and the same barrier sequence.
  const lanes = 16 * rows * span
  const width = headSize / 4
  const vectors = Array.from({ length: width / 16 }, (_, i) => i)
  const each = fn => vectors.map(fn).join('\n')
  const load = source => `
    for (var i = lane; i < live * ${width}u; i += ${lanes}u) {
      panel[i] = ${widen(`${source}[(base + i / ${width}u) * ${kv / 4}u + kv + i % ${width}u]`)};
    }
    workgroupBarrier();`
  return `${bindings('vec4f', storage)}
var<workgroup> panel: array<vec4f, ${16 * width}>;
${stage ? `var<workgroup> queries: array<vec4f, ${rows * span * width}>;` : ''}
var<workgroup> scores: array<f32, ${lanes}>;
${combine ? `var<workgroup> weights: array<f32, ${lanes}>;` : ''}
@compute @workgroup_size(${lanes}) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let row = group.y * ${rows}u + lane / ${16 * span}u;
  let col = lane % 16u;
  let offset = lane - col;
  let head = (row * ${heads}u + ${span === 1 ? 'group.x' : `group.x * ${span}u + lane / 16u % ${span}u`}) * ${width}u;
  ${stage ? `let query = lane / 16u * ${width}u;
  if (row < step.x) {
    ${each(i => `queries[query + col + ${16 * i}u] = q[head + col + ${16 * i}u];`)}
  }` : ''}
  let kv = (group.x / ${heads / kvHeads / span}u) * ${width}u;
  let end = step.y + min(step.x, (group.y + 1u) * ${rows}u);
  let limit = select(0u, step.y + row + 1u, row < step.x);
  var peak = -3.402823466e38f;
  var total = 0.0;
  ${each(i => `var result${i} = vec4f(0);`)}
  for (var base = 0u; base < end; base += 16u) {
    let live = min(16u, end - base);
    let count = min(16u, max(limit, base) - base);
    ${load('keys')}
    if (col < count) {
      var score = 0.0;
      for (var j = 0u; j < ${width}u; j++) {
        score += dot(${stage ? 'queries[query+j]' : 'q[head+j]'}, panel[col*${width}u+j]);
      }
      scores[lane] = score * ${1 / Math.sqrt(headSize)};
    }
    workgroupBarrier();
    let old = peak;
    for (var t = 0u; t < count; t++) { peak = max(peak, scores[offset+t]); }
    ${combine ? 'if (col < count) { weights[lane] = exp(scores[lane] - peak); }' : ''}
    ${load('values')}
    if (base > 0u) {
      let scale = exp(old - peak);
      total *= scale;
      ${each(i => `result${i} *= scale;`)}
    }
    for (var t = 0u; t < count; t++) {
      let p = ${combine ? 'weights[offset+t]' : 'exp(scores[offset+t] - peak)'};
      total += p;
      ${each(i => `result${i} += p * panel[t*${width}u + col + ${16 * i}u];`)}
    }
    if (base + 16u < end) { workgroupBarrier(); }
  }
  if (row < step.x) {
    ${each(i => `outVec[head + col + ${16 * i}u] = ${store(`result${i} / total`)};`)}
  }
}`
}

// Experimental alternatives keep the 16-key softmax traversal identical.
export const headTiles = {
  h2: [2, 2], h4: [4, 2], h8: [8, 2], h2r4: [2, 4], h4q: [4, 2, true],
}

export function attentionPlan(name, config, limits, storage) {
  // Only tiled batch kernels can participate in the optional transaction.
  if (storage && name === 'shared') return
  const cross = Object.hasOwn(headTiles, name)
  if (!cross && !['shared', 'blocked', 'combined'].includes(name)) throw Error('Unknown attention plan')
  const { headSize, heads, kvHeads } = config
  const simple = name === 'shared'
  const [span, rows, stage = false] = cross ? headTiles[name] : [1, simple ? 1 : 4]
  const combine = cross || name === 'combined'
  const lanes = simple ? headSize : 16 * rows * span
  const bytes = simple ? (context + 32) * 4 :
    (16 + (stage ? rows * span : 0)) * headSize * 4 + lanes * (combine ? 8 : 4)
  if (!Number.isInteger(heads / kvHeads / span) || ![64, 128].includes(headSize) ||
      limits.maxComputeWorkgroupStorageSize < bytes ||
      limits.maxComputeInvocationsPerWorkgroup < lanes || limits.maxComputeWorkgroupSizeX < lanes) return
  return { name, bytes, rows, span, lanes, stage,
    code: simple ? shared(config) : blocked(config, combine, rows, span, stage, storage) }
}

// One workgroup per live query and head. Each lane scores one key,
// then owns a slice of the output. Keep all lanes active for the shuffle.
export function subgroupAttention({ heads, kvHeads, headSize, kv }, lanes) {
  const width = headSize / 4
  if (![16, 32].includes(lanes) || width % lanes) throw Error('Unsupported attention width')
  const each = fn => Array.from({ length: width / lanes }, (_, i) => fn(i, i * lanes)).join('\n')
  return { name: 'subgroup', bytes: 0, rows: 1, span: 1, lanes, code: `
enable subgroups;
${bindings('vec4f')}
@compute @workgroup_size(${lanes}) fn main(@builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_index) local: u32, @builtin(subgroup_invocation_id) lane: u32,
    @builtin(num_subgroups) count: u32) {
  let head = (group.y * ${heads}u + group.x) * ${width}u;
  let kv = group.x / ${heads / kvHeads}u * ${width}u;
  let end = step.y + group.y + 1u;
  // Even when the minimum size covers this workgroup, an implementation
  // may split it. In that case each invocation computes its own softmax.
  let single = count == 1u;
  let col = select(local, lane, single);
  let block = select(1u, ${lanes}u, single);
  var peak = -3.402823466e38f;
  var total = 0.0;
  ${each(i => `var result${i} = vec4f(0);`)}
  for (var base = 0u; base < end; base += block) {
    let key = base + select(0u, lane, single);
    var score = -3.402823466e38f;
    if (key < end) {
      var sum = 0.0;
      for (var j = 0u; j < ${width}u; j++) {
        sum += dot(q[head+j], keys[key * ${kv / 4}u + kv+j]);
      }
      score = sum * ${1 / Math.sqrt(headSize)};
    }
    let old = peak;
    peak = max(peak, subgroupMax(score));
    let scale = exp(old - peak);
    let weight = select(0.0, exp(score - peak), key < end);
    let sum = subgroupAdd(weight);
    total = total * scale + select(weight, sum, single);
    ${each(i => `result${i} *= scale;`)}
    for (var t = 0u; t < min(block, end - base); t++) {
      var p = weight;
      if (single) { p = subgroupShuffle(weight, t); }
      let index = (base+t) * ${kv / 4}u + kv + col;
      ${each((i, offset) => `result${i} += p * values[index + ${offset}u];`)}
    }
  }
  ${each((i, offset) => `outVec[head + col + ${offset}u] = result${i} / total;`)}
}` }
}

// The end is exclusive. Decide once for the entire slab, including tails.
export function useSubgroup({ threshold, minRows }, start, rows) {
  return start + rows >= threshold && rows >= minRows
}

export function bindAttention(gpu, bindings, heads, kernel, alternate) {
  function bind(plan) {
    const run = gpu.kernel('attention', plan.code, bindings, heads / (plan.span ?? 1))
    return plan.rows > 1 ? (pass, length) => run(pass, Math.ceil(length / plan.rows)) : run
  }
  const tiled = bind(kernel)
  if (!alternate) return tiled
  const subgroup = bind(alternate)
  return (pass, length, enabled) => (enabled ? subgroup : tiled)(pass, length)
}
