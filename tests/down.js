import { fullTiles } from '../bench/tiles/refine.js'
import { ffnTile } from '../src/tiles.js'
import { downTiles } from '../bench/tiles/wide.js'
import { verifyOrdering } from './ordering.js'
import { orders } from '../src/ordering.js'
import { verify as combined } from './combined.js'
import { screens } from '../bench/tiles/down.js'
import { connect } from '../src/gpu.js'
import { downKernel, downResources } from '../src/down.js'
import { geometry } from '../src/panels.js'
import { split, gguf } from '../src/q4.js'

function check(ok, reason) {
  if (!ok) throw Error(reason)
}

// The first K/32 channels select one block each. An all-ones input
// fingerprints missing or duplicate blocks independently of partition math.
async function exercise(gpu, records, n, m, packed) {
  const capacity = packed && !gpu.info.subgroups ? 128 : 64, blocks = n / 32
  const data = new DataView(new ArrayBuffer(m * blocks * 18))
  for (let col = 0; col < m; col++) for (let b = 0; b < blocks; b++) {
    const offset = (col * blocks + b) * 18
    const scale = col < blocks ? Number(col === b) : col === blocks ? 1 : ((b + col) % 13 - 6) / 317
    data.setFloat16(offset, scale, true)
    for (let i = 0; i < 16; i++) data.setUint8(offset + 2 + i, col <= blocks ? 0x99 : 31 * col + 13 * b + i * 23)
  }
  const Type = packed ? Float16Array : Float32Array
  const x = Type.from({ length: capacity * n }, (_, i) => Math.sin(i / 3) * 0.27)
  x.fill(1, 0, n)
  x.fill(0, n, 3 * n)
  x[n] = packed ? -65504 : -1e7
  x[2 * n] = 65504
  const y = Float32Array.from({ length: capacity * m }, (_, i) => Math.cos(i / 7))
  const expected = []
  for (const row of [0, 1, 2, 15, 16, 31, 32, 34, 63, 64, 94, 95, 96, 126, 127].filter(r => r < capacity)) {
    for (const col of new Set([0, 3, 15, 16, blocks - 1, blocks, blocks + 1, m - 1])) {
      let sum = 0
      for (let k = 0; k < n; k++) {
        const offset = (col * blocks + Math.floor(k / 32)) * 18
        const byte = data.getUint8(offset + 2 + k % 16)
        const code = (k % 32 < 16 ? byte & 15 : byte >> 4) - 8
        const weight = Math.f16round(code * data.getFloat16(offset, true))
        const a = Math.f16round(Math.max(-65504, Math.min(65504, x[row * n + k])))
        sum = Math.fround(sum + a * weight)
      }
      expected.push([row * m + col, sum])
    }
  }
  const buffer = a => gpu.buffer('test', a.byteLength, new Uint8Array(a.buffer))
  const input = buffer(x), bias = buffer(y.slice(0, m))
  const stage = gpu.staging(y.byteLength)
  const scratch = gpu.buffer('test partials', 8 * y.byteLength)
  const cases = gpu.info.subgroups ? [
    { shape: geometry(16, 32, 64), parts: 8, fma: true },
    { shape: geometry(32, 32, 64), parts: 8, fma: true },
    { shape: geometry(16, 16, 64) },
  ].map(entry => JSON.stringify(entry)) : new Set(Object.values(screens).flat().map(v => JSON.stringify(v)))
  if (!gpu.info.subgroups) for (const order of orders)
    cases.add(JSON.stringify({ shape: geometry(16, 32, 64), parts: 8, fma: true, order }))
  if (!gpu.info.subgroups) for (const panel of ['major', 'padded'])
    cases.add(JSON.stringify({ shape: geometry(16, 32, 64), parts: 8, fma: true, panel }))
  if (packed && !gpu.info.subgroups) for (const tile of [...Object.values(downTiles), ...Object.values(fullTiles)])
    cases.add(JSON.stringify({ shape: geometry(16, 32, 64), parts: 8, fma: true, tile, prefix: tile === downTiles.tall }))
  for (const layout of [gguf, split]) {
    const bytes = new Uint8Array(data.buffer)
    const weight = buffer(layout.pack ? layout.pack(bytes) : bytes)
    for (const entry of cases) {
      const { shape = geometry(16, 16, 64), ...down } = JSON.parse(entry)
      const plan = downResources(down, shape, n, m, capacity, gpu.device.limits)
      if (down.tile) {
        plan.tile = ffnTile(down.tile, false, n, m, capacity, gpu.device.limits)
        plan.prefix = down.prefix
        plan.capacity = capacity
        check(plan.tile, 'Unsupported test tile')
      }
      if (gpu.info.subgroups) plan.shuffle = true
      check(plan, 'Invalid test schedule ' + entry)
      for (const rows of down.prefix ? [65, 95, 96, 97, 127] : down.tile ? [35, 64, 128] : [35])
      for (const mode of ['write', 'bias', 'add']) {
        const output = buffer(y)
        const args = [input, weight, output]
        if (mode === 'bias') args.push(bias)
        const run = downKernel(gpu, layout, n, m, mode, shape, packed, plan, args, scratch)
        const encoder = gpu.device.createCommandEncoder()
        const pass = encoder.beginComputePass()
        run(pass, rows)
        pass.end()
        gpu.copyReadback(encoder, output, stage)
        gpu.submit(encoder)
        const values = await gpu.read(stage)
        check(values.every(Number.isFinite), 'Nonfinite output')
        const extra = i => mode === 'add' ? y[i] : mode === 'bias' ? y[i % m] : 0
        for (let i = 0; i < blocks; i++)
          check(values[i] === Math.fround(32 + extra(i)), 'Incorrect K coverage at block ' + i)
        check(values[blocks] === Math.fround(n + extra(blocks)), 'Lost accumulator precision')
        if (plan.parts > 1) check(values.subarray(rows * m).every((v, j) => v === y[rows * m + j]), 'Tail overwrite')
        let maxScaledError = 0
        for (const [i, sum] of expected) {
          if (i >= rows * m) continue
          const target = Math.fround(sum + extra(i))
          const error = Math.abs(values[i] - target) / (1 + Math.abs(target))
          check(error <= 2e-4, [entry, mode, n, i, values[i], target].join(' '))
          maxScaledError = Math.max(error, maxScaledError)
        }
        records.push({ n, m, rows, packed, layout: layout.pack ? 'split' : 'gguf', shape, down, mode, blocks, maxScaledError })
        output.destroy()
      }
    }
    weight.destroy()
  }
  for (const b of [input, bias, stage, scratch]) b.destroy()
}

export async function verify(api, shuffle = false) {
  const gpu = await connect(api, true, shuffle)
  const records = []
  try {
    check(gpu.info.fallback === false && gpu.info.shaderF16, 'Hardware shader-f16 required')
    await exercise(gpu, records, 11008, 2048, true)
    await exercise(gpu, records, 17 * 128, 128, false)
    return { adapter: gpu.info, records, ordering: !shuffle && await verifyOrdering(gpu), fused: !shuffle && (await combined(api, 'fma')).records }
  } finally { gpu.close() }
}
