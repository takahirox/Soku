// Extra full-tile pipelines share the selected buffers and epilogue.
// Only accept schedules that keep whole Q4 blocks and lane microtiles.
export function ffnTile(tile, pair, n, m, capacity, limits) {
  if (!tile) return
  const { rows, channels, depth, lanes } = tile
  const stride = 4 * lanes / channels
  const bytes = (rows + (pair ? 2 : 1) * channels) * depth * 2
  const panels = n / depth
  const parts = pair ? 1 : 8
  if (!((pair ? [64, 128] : [32, 64, 128]).includes(rows)) ||
      ![16, 32, 64].includes(channels) || ![32, 64].includes(depth) ||
      ![64, 128, 256].includes(lanes) || rows % stride || capacity % rows ||
      m % channels || !Number.isInteger(panels) || panels < parts ||
      !(limits.maxComputeWorkgroupStorageSize >= bytes && limits.maxComputeWorkgroupSizeX >= lanes &&
        limits.maxComputeInvocationsPerWorkgroup >= lanes &&
        limits.maxComputeWorkgroupsPerDimension >= Math.max(m / channels, parts * capacity / rows))) return
  return { rows, channels, depth, lanes, bytes, panels }
}

// Do not round a short slab up to the next large tile. In particular,
// the single last-layer query always takes the original path.
export function useTile(tile, length) {
  return tile && length % tile.rows === 0
}

// Full 128-row slabs and complete 64-row prefixes are independent
// experiments. The remaining rows use the original narrow pipelines.
export function ffnPrefix({ full, tile, prefix }, length) {
  if (useTile(full, length)) return length
  if (useTile(tile, length)) return length
  return prefix ? length - length % tile.rows : 0
}

export function projectionTile(tile, width, kv, capacity, limits) {
  if (!tile) return
  const { rows, channels, depth, lanes, fma } = tile
  const bytes = (rows + channels) * depth * 2
  if (![16, 32, 64].includes(rows) || ![16, 32, 64].includes(channels) ||
      ![32, 64].includes(depth) || ![64, 128, 256].includes(lanes) ||
      typeof fma !== 'boolean' || rows % (4 * lanes / channels) || capacity % rows ||
      width % depth || width % channels || kv % channels ||
      !(limits.maxComputeWorkgroupStorageSize >= bytes && limits.maxComputeWorkgroupSizeX >= lanes &&
        limits.maxComputeInvocationsPerWorkgroup >= lanes &&
        limits.maxComputeWorkgroupsPerDimension >= Math.max((width + 2 * kv) / channels, capacity / rows)) ||
      (kv && !(limits.maxUniformBuffersPerShaderStage >= 4 && limits.maxBindingsPerBindGroup >= 11))) return
  return { rows, channels, depth, lanes, fma, bytes }
}

// Only the wide QKV variant needs an additional live-length uniform.
// Output already carries it for the direct half-precision attention path.
export function projectionKernel(gpu, layout, width, kv, shape, bindings, kvOnly, step) {
  const code = kv ? layout.combined(width, 'qkv', shape, true, kv, { norm: true }, false,
    { ...shape, guarded: true, kvOnly }) : layout.panel(width, 'add', shape, true, true, false,
    { ...shape, guarded: true })
  const label = kv ? kvOnly ? 'batch.kv' : 'batch.qkv' : 'matmul.q4_0'
  const run = gpu.kernel(label, code, kv ? [...bindings, step] : bindings,
    ((kvOnly ? 0 : width) + 2 * kv) / shape.channels)
  return (pass, length) => run(pass, Math.ceil(length / shape.rows))
}
