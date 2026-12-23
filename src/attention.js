import { context } from './gguf.js'

// step.x is the live row count for a slab. step.y is its absolute start.
function bindings(type) {
  return `
@group(0) @binding(0) var<uniform> step: vec2u;
@group(0) @binding(1) var<storage, read> q: array<${type}>;
@group(0) @binding(2) var<storage, read> keys: array<${type}>;
@group(0) @binding(3) var<storage, read> values: array<${type}>;
@group(0) @binding(4) var<storage, read_write> outVec: array<${type}>;`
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

// Four query rows share each 16-key panel. Recycle its storage for V.
// Each lane computes one score, then owns 4 or 8 output channels.
// In the combined arm each lane also publishes one exponential.
function blocked({ heads, kvHeads, headSize, kv }, combine) {
  const width = headSize / 4
  const vectors = Array.from({ length: width / 16 }, (_, i) => i)
  const each = fn => vectors.map(fn).join('\n')
  const load = source => `
    for (var i = lane; i < live * ${width}u; i += 64u) {
      panel[i] = ${source}[(base + i / ${width}u) * ${kv / 4}u + kv + i % ${width}u];
    }
    workgroupBarrier();`
  return `${bindings('vec4f')}
var<workgroup> panel: array<vec4f, ${16 * width}>;
var<workgroup> scores: array<f32, 64>;
${combine ? 'var<workgroup> weights: array<f32, 64>;' : ''}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let row = group.y * 4u + lane / 16u;
  let col = lane % 16u;
  let offset = lane - col;
  let head = (row * ${heads}u + group.x) * ${width}u;
  let kv = (group.x / ${heads / kvHeads}u) * ${width}u;
  let end = step.y + min(step.x, group.y * 4u + 4u);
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
        score += dot(q[head+j], panel[col*${width}u+j]);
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
    ${each(i => `outVec[head + col + ${16 * i}u] = result${i} / total;`)}
  }
}`
}

export function attentionPlan(name, config, limits) {
  if (!['shared', 'blocked', 'combined'].includes(name)) throw Error('Unknown attention plan')
  const { headSize } = config
  const simple = name === 'shared'
  const lanes = simple ? headSize : 64
  const bytes = simple ? (context + 32) * 4 : 16 * headSize * 4 + (name === 'combined' ? 512 : 256)
  if (![64, 128].includes(headSize) || limits.maxComputeWorkgroupStorageSize < bytes ||
      limits.maxComputeInvocationsPerWorkgroup < lanes || limits.maxComputeWorkgroupSizeX < lanes) return
  return { name, bytes, rows: simple ? 1 : 4,
    code: simple ? shared(config) : blocked(config, name === 'combined') }
}
