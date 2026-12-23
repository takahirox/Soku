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
  if (plan.tile !== 16 || plan.capacity !== 64 || (plan.reuse && !plan.half) ||
      (plan.half && !features?.has('shader-f16'))) return false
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
