import assert from 'node:assert/strict'
import { api } from '../src/native.js'
import { connect } from '../src/gpu.js'
import { models } from '../src/gguf.js'
import { gguf, split } from '../src/q4.js'
import { candidates } from '../bench/mixed/plans.js'
import { convert, storage } from '../src/panels.js'

const gpu = await connect(api, true)
const { device } = gpu
const buffer = a => gpu.buffer('test', a.byteLength, new Uint8Array(a.buffer))
const f = Math.fround
const h = Math.f16round
const rows = 35, capacity = 64
async function exercise(n, m, mode) {
  const data = new DataView(new ArrayBuffer(n * m / 32 * 18))
  for (let b = 0; b < n * m / 32; b++) {
    data.setFloat16(b * 18, ((b % 13) - 6) / 317, true)
    for (let j = 0; j < 16; j++) data.setUint8(b * 18 + j + 2, b * 19 + j * 23 + (b >>> 5))
  }
  const x = Float32Array.from({ length: n * capacity }, (_, i) => Math.sin(i / 3) * 0.27)
  // Sparse extreme rows isolate range handling without cancellation.
  x.fill(0, 0, n * 2)
  x[0] = 65504
  x[n] = -1e7
  const y = Float32Array.from({ length: capacity * m }, (_, i) => Math.cos(i / 7))
  const input = buffer(x), bias = buffer(y.slice(0, m))
  const packed = gpu.buffer('converted', x.byteLength / 2)
  const stage = gpu.staging(y.byteLength)
  for (const half of [false, true]) {
    if (half && !device.features.has('shader-f16')) continue
    const reference = []
    for (const row of [0, 1, 7, 16, 31, 34]) for (const col of [0, 3, 15, 16, 31, 32, m - 1]) {
      let sum = 0
      for (let k = 0; k < n; k++) {
        const base = Math.floor((col * n + k) / 32) * 18
        const byte = data.getUint8(base + 2 + k % 16)
        const w = ((k % 32 < 16 ? byte & 15 : byte >> 4) - 8) * data.getFloat16(base, true)
        const a = x[row * n + k]
        const product = half ? h(Math.max(-65504, Math.min(65504, a))) * h(w) : a * w
        sum = f(sum + f(product))
      }
      const i = row * m + col
      reference.push([i, f(sum + (mode === 'add' ? y[i] : mode === 'bias' ? y[col] : 0))])
    }
    let control
    for (const layout of [gguf, split]) {
      const bytes = new Uint8Array(data.buffer)
      const weight = buffer(layout.pack ? layout.pack(bytes) : bytes)
      for (const [name, shape] of Object.entries(candidates)) {
        if (storage(shape, half) > device.limits.maxComputeWorkgroupStorageSize) continue
        for (const reuse of half ? [false, true] : [false]) {
          const output = buffer(y)
          const encoder = device.createCommandEncoder()
          const pass = encoder.beginComputePass()
          if (reuse) gpu.kernel('convert', convert(n), [input, packed], Math.ceil(n / 256))(pass, rows)
          const args = [reuse ? packed : input, weight, output]
          if (mode === 'bias') args.push(bias)
          gpu.kernel(name, layout.panel(n, mode, shape, half, reuse), args, m / shape.channels)(
            pass, Math.ceil(rows / shape.rows))
          pass.end()
          gpu.copyReadback(encoder, output, stage)
          gpu.submit(encoder)
          const values = await gpu.read(stage)
          for (const [i, expected] of reference)
            assert.ok(Math.abs(values[i] - expected) <= 2e-4 * (1 + Math.abs(expected)),
              [n, m, name, half, reuse, i, values[i], expected].join(' '))
          control ??= values
          for (let i = 0; i < rows * m; i++)
            assert.ok(Math.abs(values[i] - control[i]) <= 2e-4 * (1 + Math.abs(control[i])))
          output.destroy()
        }
      }
      weight.destroy()
    }
  }
  for (const b of [stage, input, bias, packed]) b.destroy()
  console.log('Panels', n, m, mode, 'shader-f16', device.features.has('shader-f16'))
}

try {
  for (const { width, hidden, kv } of [models.q4_0, models['1.5b'], models['3b']]) {
    await exercise(width, width, 'bias')
    await exercise(width, kv, 'bias')
    await exercise(width, width, 'add')
    await exercise(width, hidden, 'write')
    await exercise(hidden, width, 'add')
  }
} finally { gpu.close() }
