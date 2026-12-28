import { connect } from '../src/gpu.js'
import { models } from '../src/gguf.js'
import { reduction } from '../src/down.js'
import { attentionKernels } from '../src/kernels.js'
import { attentionPlan, kvTiles } from '../src/attention.js'

const config = models['3b']
const { width, heads, headSize, kv } = config
const half = x => Math.f16round(Math.max(-65504, Math.min(65504, x)))
function check(ok, reason) {
  if (!ok) throw Error(reason)
}

export async function verify(api) {
  const gpu = await connect(api, true)
  const { device } = gpu
  const records = []
  const buffer = data => gpu.buffer('fixture', data.byteLength, new Uint8Array(data.buffer))
  async function run(encode, outputs) {
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    encode(pass)
    pass.end()
    const stages = outputs.map(([out]) => {
      const stage = gpu.staging(out.size)
      gpu.copyReadback(encoder, out, stage)
      return stage
    })
    gpu.submit(encoder)
    return Promise.all(stages.map((stage, i) => gpu.read(stage, outputs[i][1])))
  }
  try {
    check(gpu.info.shaderF16 && gpu.info.fallback === false, 'Expected hardware shader-f16')
    const parts = 8
    const partial = Float32Array.from({ length: 64 * width * parts }, (_, i) => ((i * 37) % 251 - 125) / 128)
    const scratch = buffer(partial)
    for (const lanes of [64, 128, 256]) {
      const x = Float32Array.from({ length: 64 * width }, (_, i) => i % 513 ? (i % 7) / 16 : -80000)
      const residual = buffer(x), norm = buffer(new Float16Array(x.length).fill(-13))
      const expected = new Float16Array(x.length).fill(-13)
      for (const rows of [64, 33, 1]) {
        const w = Float32Array.from({ length: width }, (_, i) => i ? (i % 17 - 8) * rows : 100000)
        const finish = gpu.kernel('down.norm', reduction(width, 'add', { parts }, lanes),
          [scratch, residual, buffer(w), norm], 1)
        const [actual, normalized] = await run(pass => finish(pass, rows), [[residual], [norm, Float16Array]])
        let max = 0
        for (let r = 0; r < rows; r++) {
          let squares = 0
          for (let c = 0; c < width; c++) {
            let sum = 0
            for (let k = 0; k < parts; k++) sum = Math.fround(sum + partial[(r * parts + k) * width + c])
            const i = r * width + c
            x[i] += sum
            squares += x[i] ** 2
          }
          for (let c = 0; c < width; c++) {
            const i = r * width + c
            expected[i] = half(x[i] / Math.sqrt(squares / width + 1e-6) * w[c])
            max = Math.max(max, Math.abs(normalized[i] - expected[i]) / (1 + Math.abs(expected[i])))
          }
        }
        check(actual.every((v, i) => v === x[i]), 'Incorrect FP32 residual')
        check(max < 0.001 && normalized.every((v, i) => i < width * rows || v === expected[i]), 'Norm or tail ' + max)
        expected.set(normalized)
        records.push({ lanes, rows, max })
      }
    }
    for (const cache of [false, true]) for (const output of [false, true]) {
      for (const name of output && !cache ? ['combined', ...Object.keys(kvTiles)] : ['combined'])
      for (const [start, rows] of [[0, 5], [17, 5], [507, 5], [31, 2], [63, 7], [511, 1]]) {
        const KV = cache ? Float16Array : Float32Array, Out = output ? Float16Array : Float32Array
        const step = gpu.buffer('step', 8, new Uint8Array(new Uint32Array([rows, start]).buffer), GPUBufferUsage.UNIFORM)
        const q = Float32Array.from({ length: 8 * width }, (_, i) => i < rows * width ? Math.sin(i) : NaN)
        const k = Float32Array.from({ length: rows * kv }, (_, i) => Math.cos(i / 3))
        const v = Float32Array.from({ length: rows * kv }, (_, i) => Math.sin(i / 5))
        v[0] = 90000
        v[1] = -90000
        if (!start) k[0] = -70000
        const prefix = KV.from({ length: 512 * kv }, (_, i) => i < start * kv ? Math.sin(i / 7) : NaN)
        const query = buffer(q), keys = buffer(prefix), values = buffer(prefix)
        const out = buffer(new Out(8 * width).fill(-13))
        const serial = buffer(new Float32Array(8 * width).fill(-13))
        const code = attentionKernels(config, false, cache)
        const rotate = gpu.kernel('rope', code.rotate, [step, query, buffer(k), buffer(v), keys, values], heads)
        const bindings = [step, query, keys, values]
        const tiled = attentionPlan(name, config, device.limits, { output, cache })
        const attend = gpu.kernel('attention', tiled.code, [...bindings, out], heads)
        const decode = gpu.kernel('attention', code.attention, [...bindings, serial], heads)
        const [K, V, Q, T, S] = await run(pass => {
          rotate(pass, rows)
          attend(pass, Math.ceil(rows / tiled.rows))
          decode(pass, rows)
        }, [[keys, KV], [values, KV], [query], [out, Out], [serial]])
        // Check the separated last-layer dispatches against both the full
        // graph and the independent trigonometric/cache reference below.
        const final = buffer(q.slice((rows - 1) * width, rows * width))
        const last = gpu.buffer('last', 8, new Uint8Array(new Uint32Array([1, start + rows - 1]).buffer), GPUBufferUsage.UNIFORM)
        const kk = buffer(prefix), vv = buffer(prefix)
        const write = gpu.kernel('rope.kv', attentionKernels(config, false, cache, 'kv').rotate,
          [step, buffer(k), buffer(v), kk, vv], config.kvHeads)
        const rotateQ = gpu.kernel('rope.q', attentionKernels(config, false, false, 'q').rotate, [last, final], heads)
        const [kOnly, vOnly, qOnly] = await run(pass => {
          write(pass, rows)
          rotateQ(pass)
        }, [[kk, KV], [vv, KV], [final]])
        check(kOnly.every((v, i) => Object.is(v, K[i])) && vOnly.every((v, i) => Object.is(v, V[i])) &&
          qOnly.every((v, i) => v === Q[(rows - 1) * width + i]), 'Separated rotation')
        let max = 0
        for (let i = 0; i < K.length; i++) {
          const j = i - start * kv
          if (j < 0 || j >= k.length) {
            check(Object.is(K[i], prefix[i]) && Object.is(V[i], prefix[i]), 'Inactive cache')
            continue
          }
          const lane = j % 64, low = j % 128 < 64
          const theta = Math.floor(i / kv) / 1e6 ** (lane / 64)
          const rotated = k[j] * Math.cos(theta) + (low ? -k[j+64] : k[j-64]) * Math.sin(theta)
          check(V[i] === (cache ? half(v[j]) : v[j]) &&
            Math.abs(K[i] - (cache ? half(rotated) : rotated)) < 0.001, 'Cache round trip ' + i)
        }
        for (let h = 0; h < rows * heads; h++) {
          const base = h * headSize, offset = Math.floor(h % heads / 8) * headSize
          const scores = Array.from({ length: start + Math.floor(h / heads) + 1 }, (_, t) => {
            let score = 0
            for (let c = 0; c < headSize; c++) score += Q[base+c] * K[t*kv+offset+c]
            return score / Math.sqrt(headSize)
          })
          const peak = Math.max(...scores), p = scores.map(x => Math.exp(x - peak))
          const total = p.reduce((a, b) => a + b)
          for (let c = 0; c < headSize; c++) {
            const y = p.reduce((a, b, t) => a + b * V[t*kv+offset+c], 0) / total
            const target = output ? half(y) : y
            max = Math.max(max, Math.abs(T[base+c] - target) / (1 + Math.abs(target)),
              Math.abs(S[base+c] - y) / (1 + Math.abs(y)))
          }
        }
        check(max <= 0.001 && T.subarray(rows * width).every(v => v === -13), 'Causal attention ' + name + ' ' + max)
        if (!start && output) check(T[0] === 65504 && T[1] === -65504, 'Saturation')
        records.push({ name, cache, output, start, rows, max })
      }
    }
    return { info: gpu.info, records }
  } finally { gpu.close() }
}
