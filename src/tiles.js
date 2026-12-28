// Extra full-tile pipelines share the selected buffers and epilogue.
// Only accept schedules that keep whole Q4 blocks and lane microtiles.
export function ffnTile(tile, pair, n, m, capacity, limits) {
  if (!tile) return
  const { rows, channels, depth, lanes } = tile
  const stride = 4 * lanes / channels
  const bytes = (rows + (pair ? 2 : 1) * channels) * depth * 2
  const panels = n / depth
  const parts = pair ? 1 : 8
  if (!(pair ? rows === 64 : [32, 64].includes(rows)) ||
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
