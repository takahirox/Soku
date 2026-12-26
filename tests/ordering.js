import { orders, remap } from '../src/ordering.js'

// Enumerate the intended order independently of the shader's inverse map.
export function coordinates(width, tiles, parts, order) {
  const ids = []
  if (order === 'original') return Array.from({ length: width * tiles * parts }, (_, i) => i)
  const band = { transpose: tiles, group2: 2, group4: 4 }[order]
  for (let p = 0; p < parts; p++)
    for (let first = 0; first < tiles; first += band)
      for (let x = 0; x < width; x++)
        for (let t = first; t < Math.min(tiles, first + band); t++)
          ids.push((t * parts + p) * width + x)
  return ids
}

export async function verifyOrdering(gpu) {
  const results = []
  for (const [width, tiles, parts] of [[1, 1, 1], [7, 3, 2], [3, 13, 4], [344, 7, 1], [64, 15, 8], [64, 16, 8]]) {
    const bytes = width * tiles * parts * 4
    const out = gpu.buffer('ids', bytes), read = gpu.staging(bytes)
    for (const order of orders) {
      const code = `
@group(0) @binding(0) var<storage, read_write> ids: array<u32>;
@compute @workgroup_size(1) fn main(@builtin(num_workgroups) groups: vec3u,
    @builtin(workgroup_id) physical: vec3u) {
  ${remap(order, parts)}
  ids[physical.y * groups.x + physical.x] = group.y * groups.x + group.x + 1u;
}`
      const run = gpu.kernel('coordinates', code, [out], width)
      const encoder = gpu.device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      run(pass, tiles * parts)
      pass.end()
      gpu.copyReadback(encoder, out, read)
      gpu.submit(encoder)
      const actual = await gpu.read(read, Uint32Array)
      const expected = coordinates(width, tiles, parts, order)
      if (!actual.every((v, i) => v === expected[i] + 1)) throw Error('Incorrect workgroup mapping')
      results.push({ order, width, tiles, parts, groups: expected.length })
    }
    out.destroy()
    read.destroy()
  }
  return results
}
