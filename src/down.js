import { ffnPrefix, useTile } from './tiles.js'
import { orders } from './ordering.js'

// Optional FFN down schedules. Split whole panels so the inner staging
// loops need no masking. The last panel of each range is exclusive.
export function downResources({ panel, order, parts = 1, lanes = 64, unroll = 1, tree = false, fma = false },
    { rows, channels, depth }, n, m, capacity, limits) {
  if (order !== undefined && !orders.includes(order)) return
  if (panel !== undefined && (!fma || !['major', 'padded'].includes(panel))) return
  const padding = panel === 'padded' ? 4 : 0
  const panels = n / depth
  const stride = lanes * 4 / channels
  const scratchBytes = parts > 1 ? capacity * parts * m * 4 : 0
  if (![1, 2, 4, 8].includes(parts) || parts > panels || !Number.isInteger(panels) ||
      ![64, 128].includes(lanes) || ![1, 2, 4].includes(unroll) ||
      typeof fma !== 'boolean' || typeof tree !== 'boolean' || (tree && parts < 4) ||
      ![16, 32].includes(rows) || ![16, 32, 64].includes(channels) || ![32, 64, 128].includes(depth) ||
      rows % stride || capacity % rows || m % channels ||
      !(limits.maxComputeInvocationsPerWorkgroup >= lanes && limits.maxComputeWorkgroupSizeX >= lanes &&
        limits.maxComputeWorkgroupStorageSize >= (rows + channels + padding) * depth * 2 &&
        limits.maxComputeWorkgroupsPerDimension >= Math.max(m / channels, capacity, parts * capacity / rows) &&
        limits.maxStorageBufferBindingSize >= scratchBytes && limits.maxBufferSize >= scratchBytes)) return
  return { ...(panel && { panel }), ...(order && { order }), scratchBytes, panels, parts, lanes, stride, unroll, tree, fma }
}

export function reduction(m, mode, { parts, tree }, lanes) {
  function sum(first, length, index = 'base') {
    if (length === 1) return `partial[${index} + ${first * m / 4}u]`
    const left = tree ? length / 2 : length - 1
    return `(${sum(first, left, index)} + ${sum(first + left, length - left, index)})`
  }
  // Each workgroup owns one live row. Keep its updated residuals in
  // lane-local vectors across the square reduction, without a storage read.
  if (lanes) {
    const width = m / 4
    if (mode !== 'add' || width % lanes) throw Error('Unsupported fused reduction')
    const each = fn => Array.from({ length: width / lanes }, (_, i) => fn(i)).join('\n')
    return `
enable f16;
@group(0) @binding(0) var<storage, read> partial: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> y: array<vec4f>;
@group(0) @binding(2) var<storage, read> w: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> norm: array<vec4h>;
var<workgroup> squares: array<f32, ${lanes}>;
@compute @workgroup_size(${lanes}) fn main(@builtin(workgroup_id) group: vec3u,
                                          @builtin(local_invocation_index) lane: u32) {
  let row = group.y * ${width}u;
  var acc = 0.0;
  ${each(i => `let col${i} = lane + ${i * lanes}u;
  let base${i} = group.y * ${parts * width}u + col${i};
  let x${i} = y[row + col${i}] + ${sum(0, parts, 'base' + i)};
  y[row + col${i}] = x${i};
  acc += dot(x${i}, x${i});`)}
  squares[lane] = acc;
  for (var stride = ${lanes / 2}u; stride > 0u; stride >>= 1u) {
    workgroupBarrier();
    if (lane < stride) { squares[lane] += squares[lane + stride]; }
  }
  workgroupBarrier();
  let factor = inverseSqrt(squares[0] / ${m}.0 + 1e-6);
  ${each(i => `norm[row + col${i}] = vec4h(clamp(x${i} * factor * w[col${i}], vec4f(-65504), vec4f(65504)));`)}
}`
  }
  return `
@group(0) @binding(0) var<storage, read> partial: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> y: array<vec4f>;
${mode === 'bias' ? '@group(0) @binding(2) var<storage, read> bias: array<vec4f>;' : ''}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${m / 4}u) { return; }
  let base = id.y * ${parts * m / 4}u + id.x;
  let total = ${sum(0, parts)};
  y[id.y * ${m / 4}u + id.x] ${mode === 'add' ? '+=' : '='} total${mode === 'bias' ? ' + bias[id.x]' : ''};
}`
}

// One scratch allocation serves every layer and slab. Dispatch ordering
// makes the complete partial array visible before the epilogue reads it.
export function downKernel(gpu, layout, n, m, mode, shape, packed, plan, bindings, scratch, next) {
  const split = plan.parts > 1
  const [input, weight, output, ...bias] = bindings
  const code = layout.panel(n, split ? 'write' : mode, shape, true, packed, false, plan)
  const partial = gpu.kernel('matmul.q4_0', code, split ? [input, weight, scratch] : bindings, m / shape.channels)
  const large = tile => tile && gpu.kernel('matmul.q4_0', layout.panel(n, 'write', tile, true, packed, false,
    { ...plan, lanes: tile.lanes, panels: tile.panels }), [input, weight, scratch], m / tile.channels)
  const wide = large(plan.tile), full = large(plan.full)
  // Both the input and [row, partition, channel] scratch index use
  // token. Rounding up by the narrow shape stays within capacity.
  const tails = new Map()
  if (plan.prefix) for (let offset = plan.tile.rows; offset < plan.capacity; offset += plan.tile.rows) {
    const code = layout.panel(n, 'write', shape, true, packed, false, { ...plan, offset })
    tails.set(offset, gpu.kernel('matmul.q4_0', code, [input, weight, scratch], m / shape.channels))
  }
  const finish = next ? gpu.kernel('down.norm', reduction(m, mode, plan, next.lanes),
    [scratch, output, next.weight, next.norm], 1) :
    split && gpu.kernel('down.reduce', reduction(m, mode, plan), [scratch, output, ...bias], Math.ceil(m / 256))
  return (pass, length) => {
    const prefix = ffnPrefix(plan, length)
    if (useTile(plan.full, length)) full(pass, length / plan.full.rows * plan.parts)
    else if (prefix) wide(pass, prefix / plan.tile.rows * plan.parts)
    if (prefix < length) (prefix ? tails.get(prefix) : partial)(pass, Math.ceil((length - prefix) / shape.rows) * plan.parts)
    if (finish) finish(pass, length)
  }
}
