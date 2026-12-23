import { connect } from '../src/gpu.js'
import { context, models } from '../src/gguf.js'
import { attentionKernels, ropeTable } from '../src/kernels.js'

function compare(actual, expected, tolerance = 0) {
  if (actual.length !== expected.length) throw Error('Incomplete buffer')
  let max = 0
  for (let i = 0; i < actual.length; i++) {
    const delta = Math.abs(actual[i] - expected[i])
    if (!(delta <= tolerance * (1 + Math.abs(expected[i]))))
      throw Error(`Mismatch at ${i}: ${actual[i]} vs ${expected[i]}`)
    max = Math.max(max, delta)
  }
  return max
}

// Independent double-precision frequencies, indexing by absolute token
// and channel in each split head. Keep the original operator tolerance.
async function exercise(gpu, config) {
  const { headSize, heads, width, kv } = config
  const { device } = gpu
  const half = headSize / 2
  const expected = new Float32Array(context * headSize)
  for (let i = 0; i < expected.length; i += 2) {
    const angle = Math.floor(i / headSize) / 1e6 ** ((i % headSize) / headSize)
    expected[i] = Math.cos(angle)
    expected[i + 1] = Math.sin(angle)
  }
  function rotated(input, stride, start) {
    return input.map((value, i) => {
      const pos = start + Math.floor(i / stride)
      const pair = pos * headSize + 2 * (i % half)
      const other = i % headSize < half ? -input[i + half] : input[i - half]
      return value * expected[pair] + other * expected[pair + 1]
    })
  }
  async function read(buffer, run) {
    const stage = gpu.staging(buffer.size)
    const encoder = device.createCommandEncoder()
    if (run) {
      const pass = encoder.beginComputePass()
      run(pass)
      pass.end()
    }
    gpu.copyReadback(encoder, buffer, stage)
    gpu.submit(encoder)
    const result = await gpu.read(stage)
    stage.destroy()
    return result
  }
  const table = gpu.buffer('table', expected.byteLength)
  const build = gpu.kernel('init', ropeTable(config), [table], context)
  const errors = { coefficients: compare(await read(table, build), expected, 2e-4), q: 0, k: 0, v: 0, trig: 0 }
  const step = gpu.buffer('step', 8, null, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
  const allocation = data => gpu.buffer('input', data.byteLength, new Uint8Array(data.buffer))
  const paths = [false, true].map(lookup => ({
    lookup, keys: gpu.buffer('keys', context * kv * 4), values: gpu.buffer('values', context * kv * 4),
  }))
  const keys = new Float32Array(context * kv), values = new Float32Array(context * kv)
  // Include partial slabs, non-aligned starts and the last absolute row.
  const chunks = [33, 30, 1, 1, 64, 64, 32, 64, 64, 64, 63, 31, 1]
  let start = 0
  for (const rows of chunks) {
    const input = (stride, salt) => Float32Array.from({ length: stride * rows },
      (_, i) => ((i * salt + start) % 251 - 125) / 128)
    const q = input(width, 19), k = input(kv, 23), v = input(kv, 31)
    const query = rotated(q, width, start)
    keys.set(rotated(k, kv, start), start * kv)
    values.set(v, start * kv)
    device.queue.writeBuffer(step, 0, new Uint32Array([0, start]))
    let trig
    for (const path of paths) {
      const buffers = [allocation(q), allocation(k), allocation(v)]
      const bindings = [step, ...buffers, path.keys, path.values]
      if (path.lookup) bindings.push(table)
      const run = gpu.kernel('rotate', attentionKernels(config, path.lookup).rotate, bindings, heads)
      const result = [await read(buffers[0], pass => run(pass, rows)), await read(path.keys), await read(path.values)]
      for (const [index, name] of ['q', 'k', 'v'].entries()) {
        const ref = [query, keys, values][index]
        errors[name] = Math.max(errors[name], compare(result[index], ref, index === 2 ? 0 : 2e-4))
        if (trig) errors.trig = Math.max(errors.trig, compare(result[index], trig[index]))
      }
      trig = result
      for (const buffer of buffers) buffer.destroy()
    }
    start += rows
  }
  if (start !== context) throw Error('Incomplete context')
  return { config, chunks, errors }
}

export async function verify(api) {
  const gpu = await connect(api)
  try {
    if (gpu.info.fallback !== false) throw Error('Hardware adapter required')
    const cases = []
    for (const config of [models.q4_0, models['1.5b'], models['3b']]) cases.push(await exercise(gpu, config))
    return { adapter: gpu.info, cases }
  } finally { gpu.close() }
}
