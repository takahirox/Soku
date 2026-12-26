import { policies } from './products.js'

// Each lane owns four adjacent channels and one or more tokens. All panel
// lengths divide the contracted dimension, so no lane skips either barrier.
export const projections = ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down']

export function geometry(rows = 16, channels = 32, depth = 32, interleave = false) {
  return { rows, channels, depth, interleave }
}

export function storage({ rows, channels, depth }, half) {
  return (rows + channels) * depth * (half ? 2 : 4)
}

export function supported(plan, { width, hidden, kv }, limits, features) {
  if (plan.tile !== 16 || ![64, 128, 256].includes(plan.capacity) || (plan.reuse && !plan.half) ||
      (plan.half && !features?.has('shader-f16'))) return false
  const precision = plan.precision
  if (precision && (!plan.half || plan.reuse || !plan.qkv || plan.ffn !== 'swiglu' ||
      (precision.policy !== undefined && (!policies.includes(precision.policy) || precision.products !== 'all')) ||
      (precision.products && !['qkv', 'ffn', 'down', 'all'].includes(precision.products)))) return false
  return projections.every(name => {
    const shape = plan.shapes[name]
    if (!shape) return false
    const { rows, channels, depth } = shape
    const n = name === 'ffn_down' ? hidden : width
    const m = ['attn_k', 'attn_v'].includes(name) ? kv :
      ['ffn_gate', 'ffn_up'].includes(name) ? hidden : width
    return [16, 32].includes(rows) && [16, 32, 64].includes(channels) &&
      [32, 64, 128].includes(depth) && !(n % depth || m % channels) &&
      storage(shape, plan.half) <= limits.maxComputeWorkgroupStorageSize
  })
}

export const convert = n => `
enable f16;
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> y: array<vec4h>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${n / 4}u) { return; }
  let j = id.y * ${n / 4}u + id.x;
  y[j] = vec4h(clamp(x[j], vec4f(-65504), vec4f(65504)));
}`

// Selected jointly with half staging. The FP32 control uses the original
// blocked schedule on every shape (docs/mixed.md).
export function tuned(width, half = true) {
  const small = width === 896
  const base = geometry()
  const narrow = geometry(16, 16, 64)
  const gate = small ? base : geometry(32, 32, 32)
  return {
    tile: 16, capacity: 64, half, reuse: false,
    shapes: {
      attn_q: narrow, attn_k: narrow, attn_v: narrow, attn_output: small ? base : narrow,
      ffn_gate: gate, ffn_up: gate, ffn_down: width === 1536 ? geometry(16, 16, 128) : narrow,
    },
  }
}

// The two FFN matrices share a single staged input panel.
export function pairStorage({ rows, channels, depth }, half) {
  return (rows + 2 * channels) * depth * (half ? 2 : 4)
}

export function canCombine({ qkv, ffn, reuse, shapes, half }, { width, kv }, limits) {
  if (!qkv && !ffn) return true
  if (reuse) return false
  // QKV uses separate outputs, three weights, input and three uniform biases.
  if (qkv && !(kv % shapes.attn_q.channels === 0 && limits.maxStorageBuffersPerShaderStage >= 7 &&
      limits.maxUniformBuffersPerShaderStage >= 3 && limits.maxUniformBufferBindingSize >= width * 4 &&
      limits.maxBindingsPerBindGroup >= 10)) return false
  return !ffn || (['joint', 'swiglu'].includes(ffn) &&
    limits.maxStorageBuffersPerShaderStage >= (ffn === 'joint' ? 5 : 4) &&
    pairStorage(shapes.ffn_gate, half) <= limits.maxComputeWorkgroupStorageSize)
}
