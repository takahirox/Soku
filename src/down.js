// Optional FFN down schedules. Split whole panels so the inner staging
// loops need no masking. The last panel of each range is exclusive.
export function downResources({ parts = 1, lanes = 64, unroll = 1, tree = false, fma = false },
    { rows, channels, depth }, n, m, capacity, limits) {
  const panels = n / depth
  const stride = lanes * 4 / channels
  const scratchBytes = parts > 1 ? capacity * parts * m * 4 : 0
  if (![1, 2, 4, 8].includes(parts) || parts > panels || !Number.isInteger(panels) ||
      ![64, 128].includes(lanes) || ![1, 2, 4].includes(unroll) ||
      typeof fma !== 'boolean' || typeof tree !== 'boolean' || (tree && parts < 4) ||
      ![16, 32].includes(rows) || ![16, 32, 64].includes(channels) || ![32, 64, 128].includes(depth) ||
      rows % stride || capacity % rows || m % channels ||
      !(limits.maxComputeInvocationsPerWorkgroup >= lanes && limits.maxComputeWorkgroupSizeX >= lanes &&
        limits.maxComputeWorkgroupStorageSize >= (rows + channels) * depth * 2 &&
        limits.maxComputeWorkgroupsPerDimension >= Math.max(m / channels, capacity, parts * capacity / rows) &&
        limits.maxStorageBufferBindingSize >= scratchBytes && limits.maxBufferSize >= scratchBytes)) return
  return { scratchBytes, panels, parts, lanes, stride, unroll, tree, fma }
}

function reduction(m, mode, { parts, tree }) {
  function sum(first, length) {
    if (length === 1) return `partial[base + ${first * m / 4}u]`
    const left = tree ? length / 2 : length - 1
    return `(${sum(first, left)} + ${sum(first + left, length - left)})`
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
export function downKernel(gpu, layout, n, m, mode, shape, packed, plan, bindings, scratch) {
  const split = plan.parts > 1
  const [input, weight, output, ...bias] = bindings
  const code = layout.panel(n, split ? 'write' : mode, shape, true, packed, false, plan)
  const partial = gpu.kernel('matmul.q4_0', code, split ? [input, weight, scratch] : bindings, m / shape.channels)
  const finish = split && gpu.kernel('down.reduce', reduction(m, mode, plan), [scratch, output, ...bias], Math.ceil(m / 256))
  return (pass, length) => {
    partial(pass, Math.ceil(length / shape.rows) * plan.parts)
    if (finish) finish(pass, length)
  }
}
