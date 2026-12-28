import { ffnPrefix, useTile } from './tiles.js'
import { orders } from './ordering.js'

// The 3B pair uses 8 lanes along the row axis. A smaller tile would
// change the channel mapping or leave lanes idle even for a full tile.
export function gateResources({ panel, order, parts = 1, fma = false, tail = 'fixed' }, shape, n, m, capacity, limits) {
  const { rows, channels, depth } = shape
  if (order !== undefined && !orders.includes(order)) return
  if (panel !== undefined && (!fma || !['major', 'padded'].includes(panel))) return
  const padding = panel === 'padded' ? 4 : 0
  const panels = n / depth
  const scratchBytes = parts > 1 ? 8 * capacity * parts * m : 0
  if (rows !== 32 || channels !== 32 || depth !== 32 || ![64, 128, 256].includes(capacity) ||
      ![1, 2, 4].includes(parts) || !Number.isInteger(panels) || panels < parts || m % channels ||
      typeof fma !== 'boolean' || !['fixed', 'mask', 'prefix', 'adaptive'].includes(tail) ||
      !(limits.maxComputeWorkgroupSizeX >= 64 && limits.maxComputeInvocationsPerWorkgroup >= 64 &&
        limits.maxComputeWorkgroupStorageSize >= (rows + 2 * (channels + padding)) * depth * 2 &&
        limits.maxComputeWorkgroupsPerDimension >= Math.max(m / channels, capacity) &&
        limits.maxStorageBufferBindingSize >= scratchBytes && limits.maxBufferSize >= scratchBytes &&
        limits.maxBindingsPerBindGroup >= 5 && limits.maxStorageBuffersPerShaderStage >= 4 &&
        limits.maxUniformBuffersPerShaderStage >= 1 && limits.maxUniformBufferBindingSize >= 8)) return
  return { ...(panel && { panel }), ...(order && { order }), capacity, parts, fma, tail, panels, scratchBytes }
}

// One offset per shader. The step uniform is constant for the entire
// submission. A short tail starts after all complete 32-row tiles.
export function gateTiles(length, tail) {
  const full = Math.floor(length / 32)
  const remaining = length % 32
  const tiles = []
  if (full) tiles.push({ rows: 32, offset: 0, groups: full, live: full * 32, guarded: false })
  if (!remaining) return tiles
  if (tail !== 'prefix' && !(tail === 'adaptive' && remaining <= 16))
    return [{ rows: 32, offset: 0, groups: full + 1, live: length, guarded: true }]
  const rows = remaining <= 8 ? 8 : remaining <= 16 ? 16 : 32
  tiles.push({ rows, offset: full * 32, groups: 1, live: remaining, guarded: true })
  return tiles
}

function reduction(m, parts) {
  const stride = m / 4
  return `
enable f16;
struct Pair { gate: vec4f, up: vec4f }
@group(0) @binding(0) var<storage, read> partial: array<Pair>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4h>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${stride}u) { return; }
  let base = id.y * ${parts * stride}u + id.x;
  var gate = vec4f(0);
  var up = vec4f(0);
  for (var p = 0u; p < ${parts}u; p++) {
    let pair = partial[base + p * ${stride}u];
    gate += pair.gate;
    up += pair.up;
  }
  let value = gate / (1.0 + exp(-gate)) * up;
  output[id.y * ${stride}u + id.x] = vec4h(clamp(value, vec4f(-65504), vec4f(65504)));
}`
}

export function gateKernel(gpu, layout, n, m, shape, plan, bindings, scratch, step) {
  const { parts, tail } = plan
  const [input, gate, output, up] = bindings
  const buffers = parts > 1 ? [input, gate, scratch, up] : bindings
  const build = (rows, guarded, offset = 0) => {
    const mask = guarded && tail !== 'fixed' && !(tail === 'adaptive' && rows === 32)
    const schedule = { ...plan, guarded, offset, mask }
    const code = layout.combined(n, 'swiglu', { ...shape, rows }, true, 0,
      { norm: true, gate: true }, plan.fma, schedule)
    return gpu.kernel(guarded ? 'gate.tail' : 'batch.swiglu', code,
      guarded ? [...buffers, step] : buffers, m / shape.channels)
  }
  const large = tile => tile && gpu.kernel('batch.swiglu', layout.combined(n, 'swiglu', tile, true, 0,
    { norm: true, gate: true }, true, { lanes: tile.lanes, fma: true }), buffers, m / tile.channels)
  const wide = large(plan.tile), full = large(plan.full)
  // Specialize the row base at setup. A guarded tail may follow both a
  // wide prefix and an unguarded 32-row block (e.g. row 96 of 97).
  const kernels = new Map()
  const key = ({ rows, guarded, offset }) => offset * 128 + rows * 2 + Number(guarded)
  // Tail geometry changes at 1, 9 and 17 rows. Include complete blocks.
  for (let start = 0; start < plan.capacity; start += 32) for (const size of [1, 9, 17, 32]) {
    const length = start + size
    for (const t of narrowGateTiles(length, plan)) {
      if (!kernels.has(key(t))) kernels.set(key(t), build(t.rows, t.guarded, t.offset))
    }
  }
  const finish = parts > 1 && gpu.kernel('gate.reduce', reduction(m, parts), [scratch, output], Math.ceil(m / 256))
  return (pass, length) => {
    if (useTile(plan.full, length)) return full(pass, length / plan.full.rows)
    const prefix = ffnPrefix(plan, length)
    if (prefix) wide(pass, prefix / plan.tile.rows)
    if (prefix === length) return
    for (const t of narrowGateTiles(length, plan)) kernels.get(key(t))(pass, t.groups * parts)
    if (finish) finish(pass, length)
  }
}

export function narrowGateTiles(length, plan) {
  const prefix = ffnPrefix(plan, length)
  const tiles = gateTiles(length - prefix, plan.tail)
  for (const tile of tiles) tile.offset += prefix
  return tiles
}
