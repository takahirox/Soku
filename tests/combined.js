import { projectionKernel } from '../src/tiles.js'
import { projectionTiles } from '../bench/tiles/refine.js'
import { probe } from './dot-probe.js'
import { policies } from '../src/products.js'
import { connect } from '../src/gpu.js'
import { models } from '../src/gguf.js'
import { gguf, split, tiledQ4 } from '../src/q4.js'
import { tuned } from '../src/panels.js'
import { narrow, dot4, normalized } from './products.js'
import { rms, rmsHalf, swiglu } from '../src/kernels.js'

function check(actual, expected, label) {
  if (!(Math.abs(actual - expected) <= 2e-4 * (1 + Math.abs(expected))))
    throw Error([label, actual, expected].join(' '))
}

// Read nibbles and binary16 scales directly from the original GGUF bytes.
function dot(data, x, n, row, col, half, products, error) {
  const inputs = [], weights = []
  let sum = 0
  for (let i = 0; i < n; i++) {
    const offset = Math.floor((col * n + i) / 32) * 18
    const pair = data.getUint8(offset + 2 + i % 16)
    const weight = ((i % 32 < 16 ? pair & 15 : pair >> 4) - 8) * data.getFloat16(offset, true)
    const a = x[row * n + i]
    inputs[i % 4] = half ? narrow(a) : a
    weights[i % 4] = half ? Math.f16round(weight) : weight
    if (error) error.mass += Math.abs(inputs[i % 4] * weights[i % 4])
    if (i % 4 === 3) sum = Math.fround(sum + dot4(inputs, weights, products))
  }
  return sum
}

async function exercise(gpu, { width: n, kv, hidden }, layout, half, products = false, depth, fma = false) {
  const { device } = gpu
  const rows = 35
  const { shapes } = tuned(n, half)
  const buffers = []
  function buffer(size, data, usage) {
    const b = gpu.buffer('combined', size, data, usage)
    buffers.push(b)
    return b
  }
  const x = Float32Array.from({ length: 64 * n }, (_, i) => Math.cos(i / 13) * 0.17)
  x.fill(0, 0, 4 * n)
  for (const [i, v] of [0, 1024, -1024, 0.001].entries()) x[i * n] = v
  const policy = typeof products === 'string' ? products : undefined
  const short = policy?.endsWith('short')
  const flexible = short || policy?.endsWith('direct')
  // Compare with widened products and an absolute forward error bound
  // for one multiply and (for short dot) up to three half additions.
  const exact = products && !flexible && policy !== 'reduce'
  let maxCpuDelta = 0
  const precision = { policy, norm: true, gate: true, products: products ? 'all' : undefined }
  const input = buffer(x.byteLength, new Uint8Array(x.buffer))
  async function evaluate(code, bindings, groups, count, type) {
    const out = bindings[2], stage = gpu.staging(out.size)
    const run = gpu.kernel('precision', code, bindings, groups)
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    run(pass, count)
    pass.end()
    gpu.copyReadback(encoder, out, stage)
    gpu.submit(encoder)
    const result = await gpu.read(stage, type)
    stage.destroy()
    return result
  }
  const upload = values => buffer(values.byteLength, new Uint8Array(values.buffer))
  const packed = half && upload(Float16Array.from(x, narrow))
  if (half) {
    const weights = new Float32Array(n).fill(1)
    weights.set([1e6, -1e6, 0, -0])
    const w = upload(weights)
    const full = await evaluate(rms, [input, w, buffer(x.byteLength)], 1, rows, Float32Array)
    const direct = await evaluate(rmsHalf, [input, w, buffer(x.byteLength / 2)], 1, rows, Float16Array)
    for (let i = 0; i < rows * n; i++)
      if (!Object.is(direct[i], narrow(full[i]))) throw Error('RMS operand ' + i)
    for (const r of [0, 1, 2, 3, 34]) {
      const ref = normalized(x.subarray(r * n, (r + 1) * n), weights)
      for (const i of [0, 1, 2, 3, 64, n - 1]) check(direct[r * n + i], ref[i], 'rms')
    }
  }
  function matrix(name, m, seed, biased = false) {
    const data = new DataView(new ArrayBuffer(n * m / 32 * 18))
    for (let b = 0; b < n * m / 32; b++) {
      data.setFloat16(18 * b, (b % 13 - 6) / 319, true)
      for (let i = 0; i < 16; i++) data.setUint8(18 * b + i + 2, b * 19 + i * 27 + (b >>> 4) + seed)
    }
    const bytes = new Uint8Array(data.buffer)
    const w = buffer(bytes.length, layout.pack ? layout.pack(bytes) : bytes)
    const bias = Float32Array.from({ length: m }, (_, i) => Math.sin(seed + i))
    const b = biased && buffer(bias.byteLength, new Uint8Array(bias.buffer),
      GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM)
    const shape = shapes[name]
    const out = buffer(64 * m * 4)
    const args = [input, w, out]
    if (biased) args.push(b)
    const run = gpu.kernel(name, layout.panel(n, biased ? 'bias' : 'write', shape, half, false, products), args, m / shape.channels)
    const cpu = (r, c, error) => dot(data, x, n, r, c, half, exact, error) + (biased ? bias[c] : 0)
    return { name, w, out, b, cpu, m, separate: pass => run(pass, Math.ceil(rows / shape.rows)) }
  }
  const q = matrix('attn_q', n, 1, true), k = matrix('attn_k', kv, 2, true)
  const v = matrix('attn_v', kv, 3, true), g = matrix('ffn_gate', hidden, 4), u = matrix('ffn_up', hidden, 5)
  const activation = gpu.kernel('swiglu', swiglu, [g.out, u.out], hidden / 64)
  const expected = new Map()
  let maxDelta = 0
  async function compare(mode, outputs, run, baseline = false) {
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    run(pass)
    pass.end()
    const stages = outputs.map(({ out }) => {
      const stage = gpu.staging(out.size)
      gpu.copyReadback(encoder, out, stage)
      return stage
    })
    gpu.submit(encoder)
    for (const [j, { name, m, cpu }] of outputs.entries()) {
      const values = await gpu.read(stages[j])
      stages[j].destroy()
      if (mode === 'guarded' && !values.subarray(rows * m).every(Number.isNaN)) throw Error('Padded QKV overwrite')
      const key = mode === 'swiglu' ? mode : name
      if (baseline) expected.set(key, values)
      const ref = expected.get(key)
      for (let i = 0; i < rows * m; i++) {
        check(values[i], ref[i], key)
        maxDelta = Math.max(maxDelta, Math.abs(values[i] - ref[i]))
      }
      for (const r of [0, 1, 2, 3, 15, 16, 31, 32, 34]) {
        for (const c of [0, 1, 15, 16, 63, 64, m / 2 - 1, m / 2, m - 1]) {
          const error = { mass: 0 }
          const a = cpu(r, c, error)
          const fused = key === 'swiglu'
          const b = fused ? u.cpu(r, c, error) : 1
          const expected = fused ? a / (1 + Math.exp(-a)) * b : a
          const actual = values[r * m + c]
          maxCpuDelta = Math.max(maxCpuDelta, Math.abs(actual - expected))
          if (!flexible) check(actual, expected, key)
          else {
            const delta = (short ? 0.004 : 0.001) * error.mass + n * 2 ** -23
            const bound = fused ? delta * (Math.abs(a) + 1.1 * (Math.abs(b) + delta)) : delta
            if (!(Math.abs(actual - expected) <= bound + 2e-4 * (1 + Math.abs(expected))))
              throw Error([policy, key, actual, expected, bound].join(' '))
          }
        }
      }
    }
  }
  const all = [q, k, v, g, u]
  await compare('separate', all, pass => all.forEach(p => p.separate(pass)), true)
  await compare('swiglu', [g], pass => activation(pass, rows), true)
  async function combined(mode, outputs, args, shape, m) {
    // Never let a missed write pass by reading the previous operator's output.
    for (const output of outputs) {
      const fresh = buffer(output.out.size, new Uint8Array(new Float32Array(64 * output.m).fill(NaN).buffer))
      args[args.indexOf(output.out)] = fresh
      output.out = fresh
    }
    const kernel = gpu.kernel(mode, layout.combined(n, mode, shape, half, kv, half ? { ...precision, gate: false } : {}, fma,
      gpu.info.subgroups && mode === 'qkv' ? { shuffle: true } : undefined), [packed || input, ...args], m / shape.channels)
    await compare(mode, outputs, pass => kernel(pass, Math.ceil(rows / shape.rows)))
  }
  await combined('qkv', [q, k, v], [q.w, q.out, k.w, v.w, k.out, v.out, q.b, k.b, v.b], shapes.attn_q, n + 2 * kv)
  if (half && n === 2048 && layout === split && !products && !fma && !gpu.info.subgroups) {
    const step = buffer(8, new Uint8Array(new Uint32Array([rows, 128]).buffer), GPUBufferUsage.UNIFORM)
    const poison = count => upload(new Float32Array(count * 64).fill(NaN))
    for (const tile of Object.values(projectionTiles)) for (const kvOnly of [false, true]) {
      for (const p of [q, k, v]) p.out = poison(p.m)
      const run = projectionKernel(gpu, layout, n, kv, tile,
        [packed, q.w, q.out, k.w, v.w, k.out, v.out, q.b, k.b, v.b], kvOnly, step)
      await compare('guarded', kvOnly ? [k, v] : [q, k, v], pass => run(pass, rows))
      if (kvOnly) {
        const stage = gpu.staging(q.out.size)
        const encoder = device.createCommandEncoder()
        gpu.copyReadback(encoder, q.out, stage)
        gpu.submit(encoder)
        if (!(await gpu.read(stage)).every(Number.isNaN)) throw Error('KV-only query overwrite')
        stage.destroy()
      }
    }
  }
  await combined('joint', [g, u], [g.w, g.out, u.w, u.out], shapes.ffn_gate, hidden)
  await combined('swiglu', [g], [g.w, g.out, u.w], shapes.ffn_gate, hidden)
  let extremes
  if (half && !fma) {
    const shape = shapes.ffn_gate
    const gate = buffer(64 * hidden * 2)
    const direct = await evaluate(layout.combined(n, 'swiglu', shape, true, kv, precision),
      [packed, g.w, gate, u.w], hidden / shape.channels, Math.ceil(rows / shape.rows), Float16Array)
    for (let i = 0; i < rows * hidden; i++)
      if (!Object.is(direct[i], narrow(expected.get('swiglu')[i]))) throw Error('SwiGLU operand ' + i)
    // Exercise the down shape, with one column per case and nonzero residual.
    const down = shapes.ffn_down
    const data = new DataView(new ArrayBuffer(n * hidden / 32 * 18))
    for (let b = 0; b < n * hidden / 32; b++) {
      const col = Math.floor(b * 32 / hidden) % 4
      const scales = policy === 'short' ? [0.125, 0.1875, 0.21875, 2 ** -11] :
        ['packed', 'direct'].includes(policy) ? [1, 0.75, -1, 2 ** -11] : [1, 0.75, 2, 2 ** -11]
      data.setFloat16(18 * b, scales[col], true)
      for (let i = 0; i < 16; i++) data.setUint8(18 * b + 2 + i, 0x99)
    }
    const bytes = new Uint8Array(data.buffer)
    const downLayout = depth ? tiledQ4(hidden, depth) : layout
    const weights = upload(downLayout.pack ? downLayout.pack(bytes) : bytes)
    const values = new Float16Array(64 * hidden)
    values.fill(1, 0, hidden)
    values[0] = 65504
    values[hidden] = 1 + 2 ** -10
    values[2 * hidden] = 2 ** -14
    values[34 * hidden] = -65504
    const output = await evaluate(downLayout.panel(hidden, 'add', down, true, true, products),
      [upload(values), weights, upload(new Float32Array(64 * n).fill(2 ** -24))],
      n / down.channels, Math.ceil(rows / down.rows), Float32Array)
    extremes = []
    for (const r of [0, 1, 2, 34]) for (let c = 0; c < 4; c++) {
      const ref = Math.fround(dot(data, values, hidden, r, c, true, exact) + 2 ** -24)
      if (flexible) {
        const actual = output[r * n + c]
        const rounded = Math.fround(dot(data, values, hidden, r, c, true, true) + 2 ** -24)
        if (short ? !(Math.abs(actual - ref) <= 0.004 * Math.abs(ref) + 2 ** -22) :
            actual !== ref && actual !== rounded) throw Error([policy, r, c, ref, actual].join(' '))
        extremes.push({ ref, rounded, actual })
        continue
      }
      if (output[r * n + c] !== ref) throw Error(['down', r, c, ref, output[r * n + c]].join(' '))
      extremes.push(ref)
    }
  }
  for (const b of buffers) b.destroy()
  return { n, kv, hidden, rows, half, products, extremes, maxCpuDelta, layout: depth ? 'tile16x' + depth * 32 : layout.pack ? 'split' : 'gguf', maxDelta }
}

export async function verify(api, arithmetic = false) {
  const gpu = await connect(api, true, arithmetic === 'subgroups')
  try {
    const records = []
    if (gpu.info.fallback !== false) throw Error('Hardware GPU required')
    if (arithmetic === 'fma' || arithmetic === 'subgroups') {
      for (const layout of [gguf, split])
        records.push(await exercise(gpu, models['3b'], layout, true, false, undefined, true))
      return { adapter: gpu.info, records }
    }
    if (arithmetic === 'reuse') {
      const config = models['3b']
      for (const depth of [1, 2]) for (const half of [false, true])
        records.push(await exercise(gpu, config, tiledQ4(config.width, depth), half, false, depth))
      return { adapter: gpu.info, records }
    }
    for (const variant of ['q4_0', '1.5b', '3b'])
      for (const layout of [gguf, split]) {
        if (arithmetic) {
          if (!gpu.info.shaderF16) throw Error('Half support required')
          for (const policy of [false, ...policies, 'checked-short'])
            records.push(await exercise(gpu, models[variant], layout, true, policy))
          continue
        }
        for (const half of gpu.info.shaderF16 ? [false, true] : [false])
          records.push(await exercise(gpu, models[variant], layout, half))
        if (gpu.info.shaderF16) records.push(await exercise(gpu, models[variant], layout, true, true))
      }
    return { adapter: gpu.info, records, probe: arithmetic ? await probe(gpu) : undefined }
  } finally { gpu.close() }
}
