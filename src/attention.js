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

// Share each key panel across queries. Recycle its storage for V.
// Each lane computes one score, then owns 4, 8 or 16 output channels.
// In the combined arm each lane also publishes one exponential.
function blocked({ heads, kvHeads, headSize, kv }, combine, rows, span, stage, storage, keys = 16) {
  const widen = x => storage?.cache ? `vec4f(${x})` : x
  const store = x => storage?.output ? `vec4h(clamp(${x}, vec4f(-65504), vec4f(65504)))` : x
  // One stripe of lanes per (row, query head). All stripes in
  // a workgroup share the same KV head and the same barrier sequence.
  const lanes = keys * rows * span
  const width = headSize / 4
  const vectors = Array.from({ length: width / keys }, (_, i) => i)
  const each = fn => vectors.map(fn).join('\n')
  const load = source => `
    for (var i = lane; i < live * ${width}u; i += ${lanes}u) {
      panel[i] = ${widen(`${source}[(base + i / ${width}u) * ${kv / 4}u + kv + i % ${width}u]`)};
    }
    workgroupBarrier();`
  return `${bindings('vec4f', storage)}
var<workgroup> panel: array<vec4f, ${keys * width}>;
${stage ? `var<workgroup> queries: array<vec4f, ${rows * span * width}>;` : ''}
var<workgroup> scores: array<f32, ${lanes}>;
${combine ? `var<workgroup> weights: array<f32, ${lanes}>;` : ''}
@compute @workgroup_size(${lanes}) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let row = group.y * ${rows}u + lane / ${keys * span}u;
  let col = lane % ${keys}u;
  let offset = lane - col;
  let head = (row * ${heads}u + ${span === 1 ? 'group.x' : `group.x * ${span}u + lane / ${keys}u % ${span}u`}) * ${width}u;
  ${stage ? `let query = lane / ${keys}u * ${width}u;
  if (row < step.x) {
    ${each(i => `queries[query + col + ${keys * i}u] = q[head + col + ${keys * i}u];`)}
  }` : ''}
  let kv = (group.x / ${heads / kvHeads / span}u) * ${width}u;
  let end = step.y + min(step.x, (group.y + 1u) * ${rows}u);
  let limit = select(0u, step.y + row + 1u, row < step.x);
  var peak = -3.402823466e38f;
  var total = 0.0;
  ${each(i => `var result${i} = vec4f(0);`)}
  for (var base = 0u; base < end; base += ${keys}u) {
    let live = min(${keys}u, end - base);
    let count = min(${keys}u, max(limit, base) - base);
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
      ${each(i => `result${i} += p * panel[t*${width}u + col + ${keys * i}u];`)}
    }
    if (base + ${keys}u < end) { workgroupBarrier(); }
  }
  if (row < step.x) {
    ${each(i => `outVec[head + col + ${keys * i}u] = ${store(`result${i} / total`)};`)}
  }
}`
}

// The 3B head alone needs 16 KiB for 32 FP32 keys. Stream K and V
// from the cache instead. Each stripe computes one or two query rows,
// reusing each register vector for both dot products and both PV updates.
export const kvTiles = {
  stage16: { keys: 16, stage: true },
  direct32: { keys: 32 }, direct64: { keys: 64 },
  stage32: { keys: 32, stage: true }, stage64: { keys: 64, stage: true },
  pair32: { keys: 32, stage: true, pair: true },
  pair64: { keys: 64, stage: true, pair: true },
  shared32: { keys: 32, stage: true, pair: true, share: true },
  shared64: { keys: 64, stage: true, pair: true, share: true },
}

function streamed({ heads, kvHeads, kv }, { keys, stage, pair, share }, storage) {
  const rows = pair ? 2 : 1
  const each = fn => Array.from({ length: rows }, (_, i) => fn(i)).join('\n    ')
  const query = i => stage ? `queries[(stripe + ${i}u) * 32u + j]` : `q[head${i}+j]`
  const value = i => `result${i} / total${i}`
  return `${bindings('vec4f', storage)}
${stage ? 'var<workgroup> queries: array<vec4f, 128>;' : ''}
var<workgroup> scores: array<f32, ${4 * keys}>;
${share ? 'var<workgroup> state: array<vec2f, 4>;' : ''}
@compute @workgroup_size(${128 / rows}) fn main(@builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_index) lane: u32) {
  let stripe = lane / 32u * ${rows}u;
  let col = lane % 32u;
  let row = group.y * 4u + stripe;
  let end = step.y + min(step.x, group.y * 4u + 4u);
  let kv = group.x / ${heads / kvHeads}u * 32u;
  ${each(i => `let head${i} = ((row + ${i}u) * ${heads}u + group.x) * 32u;
    let limit${i} = select(0u, step.y + row + ${i+1}u, row + ${i}u < step.x);
    let offset${i} = (stripe + ${i}u) * ${keys}u;
    var peak${i} = -3.402823466e38f;
    var total${i} = 0.0;
    var result${i} = vec4f(0);
    ${stage ? `if (limit${i} > 0u) { queries[(stripe + ${i}u) * 32u + col] = q[head${i}+col]; }` : ''}`)}
  ${stage ? 'workgroupBarrier();' : ''}
  for (var base = 0u; base < end; base += ${keys}u) {
    ${each(i => `let count${i} = min(${keys}u, max(limit${i}, base) - base);`)}
    let count = ${pair ? 'max(count0, count1)' : 'count0'};
    for (var t = col; t < count; t += 32u) {
      ${each(i => `var dot${i} = 0.0;`)}
      for (var j = 0u; j < 32u; j++) {
        let key = keys[(base+t)*${kv / 4}u + kv + j];
        ${each(i => `dot${i} += dot(${query(i)}, key);`)}
      }
      ${each(i => `scores[offset${i}+t] = dot${i} * ${1 / Math.sqrt(128)};`)}
    }
    workgroupBarrier();
    ${each(i => `${share ? 'if (col == 0u) {' : ''}
      let old${i} = peak${i};
      for (var t = 0u; t < count${i}; t++) {
        peak${i} = max(peak${i}, scores[offset${i}+t]);
      }
      let scale${i} = exp(old${i} - peak${i});
      total${i} *= scale${i};
      ${share ? `for (var t = 0u; t < count${i}; t++) {
        let p = exp(scores[offset${i}+t] - peak${i});
        scores[offset${i}+t] = p;
        total${i} += p;
      }
      state[stripe + ${i}u] = vec2f(scale${i}, total${i});
    }` : `result${i} *= scale${i};`}`)}
    ${share ? `workgroupBarrier();
    ${each(i => `result${i} *= state[stripe + ${i}u].x;
    total${i} = state[stripe + ${i}u].y;`)}` : ''}
    for (var t = 0u; t < count; t++) {
      let v = values[(base+t)*${kv / 4}u + kv + col];
      ${each(i => `if (t < count${i}) {
        ${share ? `let p = scores[offset${i}+t];` : `let p = exp(scores[offset${i}+t] - peak${i});
        total${i} += p;`}
        result${i} += p * v;
      }`)}
    }
    if (base + ${keys}u < end) { workgroupBarrier(); }
  }
  ${each(i => `if (limit${i} > 0u) {
    outVec[head${i}+col] = ${storage?.output ? `vec4h(clamp(${value(i)}, vec4f(-65504), vec4f(65504)))` : value(i)};
  }`)}
}`
}

// Experimental alternatives keep the 16-key softmax traversal identical.
export const headTiles = {
  h2: [2, 2], h4: [4, 2], h8: [8, 2], h2r4: [2, 4], h4q: [4, 2, true],
}

// One workgroup per KV head and two consecutive tokens. The smaller
// panel leaves space to stage all queries even with seven heads per row.
export const groupTiles = { group8: 8, group16: 16 }

// A stripe owns two consecutive queries of the same head. Each lane
// reuses a K vector across two dot products and a V vector across two
// output rows. Only the cache and the recycled 32-key panel may be half.
export const registerTiles = {
  reg8: { keys: 8, rows: 2 }, reg16: { keys: 16, rows: 2 },
  reg4x16: { keys: 16, rows: 4 }, reg32: { keys: 32, rows: 2 },
}

function registerTile({ heads, kv }, { keys, rows, span, lanes }, storage) {
  const columns = Math.min(keys, 16)
  const half = keys === 32
  const each = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n    ')
  const pair = f => each(2, f)
  const channels = f => each(32 / columns, i => f(i, `col + ${i * columns}u`))
  const panel = index => half ? `vec4f(panel[${index}])` : `panel[${index}]`
  const load = source => `
    for (var i = lane; i < live * 32u; i += ${lanes}u) {
      panel[i] = ${half ? 'vec4h' : 'vec4f'}(${source}[(base + i / 32u) * ${kv / 4}u + kv + i % 32u]);
    }
    workgroupBarrier();`
  const store = x => storage?.output ? `vec4h(clamp(${x}, vec4f(-65504), vec4f(65504)))` : x
  return `${bindings('vec4f', storage)}
var<workgroup> panel: array<${half ? 'vec4h' : 'vec4f'}, ${keys * 32}>;
var<workgroup> scores: array<f32, ${rows * span * keys}>;
var<workgroup> state: array<vec2f, ${rows * span}>;
@compute @workgroup_size(${lanes}) fn main(@builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_index) lane: u32) {
  let stripe = lane / ${columns}u;
  let col = lane % ${columns}u;
  let first = group.y * ${rows}u;
  let row = first + stripe / ${span}u * 2u;
  let head = (row * ${heads}u + group.x * ${span}u + stripe % ${span}u) * 32u;
  let kv = group.x * 32u;
  let end = step.y + min(step.x, first + ${rows}u);
  let limit = select(0u, min(end, step.y + row + 2u), row < step.x);
  var peak = -3.402823466e38f;
  var total = 0.0;
  ${pair(r => `let q${r} = head + ${r * heads * 32}u;
    let index${r} = stripe * 2u + ${r}u;
    ${channels(i => `var result${r}_${i} = vec4f(0);`)}`)}
  for (var base = 0u; base < end; base += ${keys}u) {
    let live = min(${keys}u, end - base);
    let count = min(live, max(limit, base) - base);
    ${load('keys')}
    for (var t = col; t < count; t += ${columns}u) {
      var s0 = vec4f(0);
      var s1 = vec4f(0);
      for (var j = 0u; j < 32u; j += 4u) {
        ${each(4, i => `let k${i} = ${panel(`t * 32u + j + ${i}u`)};
        s0 = fma(q[q0 + j + ${i}u], k${i}, s0);
        if (row + 1u < step.x) { s1 = fma(q[q1 + j + ${i}u], k${i}, s1); }`)}
      }
      ${pair(r => `scores[index${r} * ${keys}u + t] = dot(s${r}, vec4f(${1 / Math.sqrt(128)}));`)}
    }
    workgroupBarrier();
    // Pack state owners together. Each overwrites just its own live
    // scores with weights. The V load barrier also publishes the state.
    if (lane < ${rows * span}u) {
      let owner = first + lane / ${2 * span}u * 2u + lane % 2u;
      let stop = select(0u, step.y + owner + 1u, owner < step.x);
      let n = min(live, max(stop, base) - base);
      let offset = lane * ${keys}u;
      let old = peak;
      for (var t = 0u; t < n; t++) { peak = max(peak, scores[offset + t]); }
      let scale = exp(old - peak);
      total *= scale;
      for (var t = 0u; t < n; t++) {
        let p = exp(scores[offset + t] - peak);
        scores[offset + t] = p;
        total += p;
      }
      state[lane] = vec2f(scale, total);
    }
    ${load('values')}
    ${pair(r => channels(i => `result${r}_${i} *= state[index${r}].x;`))}
    for (var t = 0u; t < count; t++) {
      ${pair(r => `let p${r} = vec4f(select(0.0, scores[index${r} * ${keys}u + t], base + t <= step.y + row + ${r}u));`)}
      ${channels((i, c) => `let v${i} = ${panel(`t * 32u + ${c}`)};
      ${pair(r => `result${r}_${i} = fma(p${r}, v${i}, result${r}_${i});`)}`)}
    }
    if (base + ${keys}u < end) { workgroupBarrier(); }
  }
  ${pair(r => `if (row + ${r}u < step.x) {
    ${channels((i, c) => `outVec[q${r} + ${c}] = ${store(`result${r}_${i} / state[index${r}].y`)};`)}
  }`)}
}`
}

export function attentionPlan(name, config, limits, storage) {
  // Only tiled batch kernels can participate in the optional transaction.
  if ((storage || config.context > context) && name === 'shared') return
  if (Object.hasOwn(kvTiles, name)) {
    const tile = kvTiles[name]
    const { keys, stage = false, pair, share } = tile
    const lanes = keys === 16 || pair ? 64 : 128
    const bytes = (stage ? 2048 : 0) + (keys === 16 ? 8704 : keys * 16 + (share ? 32 : 0))
    if (storage?.cache || config.headSize !== 128 || !Number.isInteger(config.heads / config.kvHeads) ||
        !(limits.maxComputeWorkgroupStorageSize >= bytes && limits.maxComputeWorkgroupSizeX >= lanes &&
          limits.maxComputeInvocationsPerWorkgroup >= lanes &&
          limits.maxComputeWorkgroupsPerDimension >= Math.max(config.heads, Math.ceil((config.context ?? context) / 4)))) return
    return { name, bytes, rows: 4, span: 1, lanes, stage,
      code: keys === 16 ? blocked(config, true, 4, 1, true, storage) : streamed(config, tile, storage) }
  }
  const register = Object.hasOwn(registerTiles, name)
  if (register || Object.hasOwn(groupTiles, name)) {
    const { keys, rows } = register ? registerTiles[name] : { keys: groupTiles[name], rows: 2 }
    const stage = !register && keys === 8
    const { heads, kvHeads, headSize, kv } = config
    const span = heads / kvHeads
    const lanes = register ? Math.min(keys, 16) * rows * span / 2 : keys * rows * span
    const bytes = register ? keys * (keys === 32 ? 256 : 512) + rows * span * (keys * 4 + 8) :
      (keys + (stage ? rows * span : 0)) * headSize * 4 + lanes * 8
    if ((keys === 32 && !storage?.cache) || !Number.isInteger(span) || span < 2 || headSize !== 128 ||
        kv !== kvHeads * headSize || !(limits.maxComputeWorkgroupStorageSize >= bytes &&
          limits.maxComputeWorkgroupSizeX >= lanes && limits.maxComputeInvocationsPerWorkgroup >= lanes &&
          limits.maxComputeWorkgroupsPerDimension >= Math.max(kvHeads, Math.ceil((config.context ?? context) / rows)))) return
    return { name, bytes, rows, span, lanes, stage,
      code: register ? registerTile(config, { keys, rows, span, lanes }, storage) :
        blocked(config, true, rows, span, stage, storage, keys) }
  }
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
  if (kernel.short) {
    const short = bind(kernel.short)
    return (pass, length) => (length < kernel.minRows ? short : tiled)(pass, length)
  }
  if (!alternate) return tiled
  const subgroup = bind(alternate)
  return (pass, length, enabled) => (enabled ? subgroup : tiled)(pass, length)
}
