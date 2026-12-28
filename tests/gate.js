import { fullTiles } from '../bench/tiles/refine.js'
import { ffnTile } from '../src/tiles.js'
import { gateTiles64 } from '../bench/tiles/wide.js'
import { orders } from '../src/ordering.js'
import { gateKernel, gateResources } from '../src/gate.js'
import { geometry } from '../src/panels.js'
import { split, gguf } from '../src/q4.js'
import { connect } from '../src/gpu.js'

function check(ok, message) {
  if (!ok) throw Error(message)
}

// Dyadic operands keep every partial exact, even with different K orders.
// Distinct signed scales for each block and matrix exercise both reductions.
export async function verify(api, shuffle = false) {
  const gpu = await connect(api, true, shuffle)
  try {
    check(gpu.info.shaderF16 && gpu.info.fallback === false, 'Hardware shader-f16 required')
    const { device } = gpu
    const records = []
    const shape = geometry(32, 32, 32)
    const buffer = (a, usage) => gpu.buffer('test', a.byteLength, new Uint8Array(a.buffer), usage)
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    const step = buffer(new Uint32Array(2), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    const capacity = shuffle ? 64 : 256
    const m = 64
    for (const blocks of [11, 64]) {
      const n = blocks * 32
      const x = Float16Array.from({ length: capacity * n }, (_, i) => ((i * 37 % 41) - 20) / 32)
      x.fill(1, 0, n)
      x.fill(0, n, 3 * n)
      x[n] = 65504
      x[2 * n] = -65504
      const matrices = [0, 1].map(side => {
        const w = new DataView(new ArrayBuffer(m * blocks * 18))
        for (let c = 0; c < m; c++) for (let b = 0; b < blocks; b++) {
          const offset = (c * blocks + b) * 18
          w.setFloat16(offset, c === 0 ? (b === 0 ? 2 : 0) : ((b * 3 + c + side * 5) % 11 - 5) / 256, true)
          for (let j = 0; j < 16; j++)
            w.setUint8(offset + 2 + j, c === 0 ? 0x99 : 41 * b + 13 * c + 73 * side + j * 29)
        }
        return w
      })
      const input = buffer(x, storage)
      const y = new Float16Array(capacity * m).fill(NaN)
      const output = buffer(y, storage), read = gpu.staging(y.byteLength)
      for (const parts of shuffle ? [1] : [1, 2, 4]) {
        const poison = new Float32Array(capacity * parts * m * 2).fill(NaN)
        const scratch = buffer(poison, storage), stage = gpu.staging(poison.byteLength)
        const expected = new Float32Array(poison.length)
        const result = new Float16Array(y.length)
        for (let row = 0; row < capacity; row++) for (let c = 0; c < m; c++) {
          const sums = [0, 0]
          for (const [side, w] of matrices.entries()) for (let k = 0; k < n; k++) {
            const b = Math.floor(k / 32), offset = (c * blocks + b) * 18
            const byte = w.getUint8(offset + 2 + k % 16)
            const term = ((k % 32 < 16 ? byte & 15 : byte >> 4) - 8) *
              w.getFloat16(offset, true) * x[row * n + k]
            const p = Math.ceil((b + 1) * parts / blocks) - 1
            expected[((row * parts + p) * m + c - c % 4) * 2 + side * 4 + c % 4] += term
            sums[side] += term
          }
          const [g, u] = sums
          result[row * m + c] = Math.max(-65504, Math.min(65504, g / (1 + Math.exp(-g)) * u))
        }
        for (const layout of [gguf, split]) {
          const [gate, up] = matrices.map(w => {
            const bytes = new Uint8Array(w.buffer)
            return buffer(layout.pack ? layout.pack(bytes) : bytes)
          })
          for (const fma of [false, true]) for (const tail of ['fixed', 'mask', 'prefix', 'adaptive'])
          for (const order of !shuffle && fma && tail === 'adaptive' ? orders : [undefined])
          for (const panel of !shuffle && parts === 1 && order === 'original' ? [undefined, 'major', 'padded'] : [undefined])
          for (const tile of !panel && parts === 1 && order === 'original' && blocks === 64 ?
            [undefined, ...Object.values(gateTiles64), ...Object.values(fullTiles)] : [undefined]) {
            if (shuffle && (!fma || tail !== 'adaptive')) continue
            const plan = gateResources({ parts, fma, tail, order, panel }, shape, n, m, capacity, device.limits)
            if (tile) {
              plan.tile = ffnTile(tile, true, n, m, capacity, device.limits)
              if (tile === gateTiles64.balanced) plan.prefix = true
              check(plan.tile, 'Unsupported test tile')
            }
            if (shuffle) plan.shuffle = true
            const run = gateKernel(gpu, layout, n, m, shape, plan, [input, gate, output, up], scratch, step)
            const lengths = [1, 2, 4, 8, 9, 16, 17, 31, 32, 33, 42, 49, 63, 64]
            if (order) lengths.push(65, 95, 96, 97, 127, 128, 129, 170, 201, 224, 225, 239, 255, 256)
            let maxError = 0
            for (const length of lengths) {
              device.queue.writeBuffer(step, 0, new Uint32Array([length, 192]))
              device.queue.writeBuffer(input, 0, x.slice().fill(NaN, length * n).buffer)
              device.queue.writeBuffer(output, 0, y.buffer)
              device.queue.writeBuffer(scratch, 0, poison)
              const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass()
              run(pass, length)
              pass.end()
              gpu.copyReadback(encoder, output, read)
              gpu.copyReadback(encoder, scratch, stage)
              gpu.submit(encoder)
              const actual = await gpu.read(read, Float16Array)
              const partial = await gpu.read(stage)
              const count = parts === 1 ? 0 : length * m * 2 * parts
              check(partial.every((v, i) => i < count ? v === expected[i] : Number.isNaN(v)), 'Incorrect partial or overwrite')
              check(actual.subarray(length * m).every(Number.isNaN), 'Tail overwrite')
              for (let i = 0; i < length * m; i++)
                maxError = Math.max(maxError, Math.abs(result[i] - actual[i]) / (1 + Math.abs(result[i])))
              check(maxError <= 0.001, 'Incorrect gate result ' + maxError)
            }
            records.push({ n, m, parts, layout: layout.pack ? 'split' : 'gguf', fma, tail, order, panel, tile, lengths, maxError })
          }
          gate.destroy()
          up.destroy()
        }
        scratch.destroy()
        stage.destroy()
      }
      for (const b of [input, output, read]) b.destroy()
    }
    return { adapter: gpu.info, records }
  } finally { gpu.close() }
}
