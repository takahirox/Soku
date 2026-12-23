import { connect } from '../src/gpu.js'
import { models } from '../src/gguf.js'
import { gguf, split } from '../src/q4.js'
import { tuned } from '../src/panels.js'
import { swiglu } from '../src/kernels.js'

function check(actual, expected, label) {
  if (!(Math.abs(actual - expected) <= 2e-4 * (1 + Math.abs(expected))))
    throw Error([label, actual, expected].join(' '))
}

// Read nibbles and binary16 scales directly from the original GGUF bytes.
function dot(data, x, n, row, col, half) {
  let sum = 0
  for (let i = 0; i < n; i++) {
    const offset = Math.floor((col * n + i) / 32) * 18
    const pair = data.getUint8(offset + 2 + i % 16)
    const weight = ((i % 32 < 16 ? pair & 15 : pair >> 4) - 8) * data.getFloat16(offset, true)
    const a = x[row * n + i]
    sum += half ? Math.f16round(a) * Math.f16round(weight) : a * weight
  }
  return sum
}

async function exercise(gpu, { width: n, kv, hidden }, layout, half) {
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
  const input = buffer(x.byteLength, new Uint8Array(x.buffer))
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
    const run = gpu.kernel(name, layout.panel(n, biased ? 'bias' : 'write', shape, half), args, m / shape.channels)
    const cpu = (r, c) => dot(data, x, n, r, c, half) + (biased ? bias[c] : 0)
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
      const key = mode === 'swiglu' ? mode : name
      if (baseline) expected.set(key, values)
      const ref = expected.get(key)
      for (let i = 0; i < rows * m; i++) {
        check(values[i], ref[i], key)
        maxDelta = Math.max(maxDelta, Math.abs(values[i] - ref[i]))
      }
      for (const r of [0, 1, 2, 3, 15, 16, 31, 32, 34]) {
        for (const c of [0, 1, 15, 16, 63, 64, m / 2 - 1, m / 2, m - 1]) {
          const a = cpu(r, c)
          check(values[r * m + c], key === 'swiglu' ? a / (1 + Math.exp(-a)) * u.cpu(r, c) : a, key)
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
    const kernel = gpu.kernel(mode, layout.combined(n, mode, shape, half, kv), [input, ...args], m / shape.channels)
    await compare(mode, outputs, pass => kernel(pass, Math.ceil(rows / shape.rows)))
  }
  await combined('qkv', [q, k, v], [q.w, q.out, k.w, v.w, k.out, v.out, q.b, k.b, v.b], shapes.attn_q, n + 2 * kv)
  await combined('joint', [g, u], [g.w, g.out, u.w, u.out], shapes.ffn_gate, hidden)
  await combined('swiglu', [g], [g.w, g.out, u.w], shapes.ffn_gate, hidden)
  for (const b of buffers) b.destroy()
  return { n, kv, hidden, rows, half, layout: layout.pack ? 'split' : 'gguf', maxDelta }
}

export async function verify(api) {
  const gpu = await connect(api, true)
  try {
    const records = []
    if (gpu.info.fallback !== false) throw Error('Hardware GPU required')
    for (const variant of ['q4_0', '1.5b', '3b'])
      for (const layout of [gguf, split])
        for (const half of gpu.info.shaderF16 ? [false, true] : [false])
          records.push(await exercise(gpu, models[variant], layout, half))
    return { adapter: gpu.info, records }
  } finally { gpu.close() }
}
