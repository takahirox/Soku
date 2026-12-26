import { selection } from '../bench/decode/selection.js'
import { matvec } from '../src/kernels.js'
import { q6Output, unpack } from '../src/q6.js'
import { connect } from '../src/gpu.js'
import { rowsPerShard } from '../src/qwen.js'
import { vocab } from '../src/gguf.js'

// Encode from logical columns, independently of the GPU word decoder.
export function fixture(n, rows) {
  const bytes = new Uint8Array(n * rows / 256 * 210)
  const weights = new Float32Array(n * rows)
  const input = Float32Array.from({ length: n }, (_, i) => (i * 29 % 61 - 30) / 32)
  const dots = new Float64Array(rows)
  for (let b = 0; b < bytes.length / 210; b++) {
    const start = b * 210
    const bits = [0x2401, 0xa7ff, 0x0400, 0x8000, 0x1e55][b % 5]
    new Uint16Array(bytes.buffer, start + 208, 1)[0] = bits
    const d = new Float16Array(bytes.buffer, start + 208, 1)[0]
    for (let i = 0; i < 256; i++) {
      const q = (i * 37 + (i >> 5) * 13 + b * 17) & 63
      const scale = [-128, 127, -1, 1, 0, 45, -99][((i >> 4) + b) % 7]
      bytes[start + 192 + (i >> 4)] = scale
      const h = i >> 7
      bytes[start + h * 64 + i % 64] |= (q & 15) << ((i & 64) ? 4 : 0)
      bytes[start + 128 + h * 32 + i % 32] |= (q >> 4) << (2 * ((i >> 5) % 4))
      const j = b * 256 + i
      weights[j] = d * scale * (q - 32)
      dots[Math.floor(j / n)] += weights[j] * input[j % n]
    }
  }
  return { bytes, weights, input, dots }
}

export async function verify(api) {
  const gpu = await connect(api)
  const results = []
  const buffer = data => gpu.buffer('test', data.byteLength, new Uint8Array(data.buffer))
  async function read(out, runs) {
    const stage = gpu.staging(out.size)
    const encoder = gpu.device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    for (const run of runs) run(pass)
    pass.end()
    gpu.copyReadback(encoder, out, stage)
    gpu.submit(encoder)
    const values = await gpu.read(stage)
    stage.destroy()
    return values
  }
  try {
    if (gpu.info.fallback !== false) throw Error('Hardware required')
    for (const n of [1536, 2048]) {
      const { bytes, weights, input, dots } = fixture(n, 64)
      const x = buffer(input), out = gpu.buffer('unpacked', weights.byteLength)
      const probe = gpu.kernel('unpack', `${unpack}
        @group(0) @binding(0) var<storage, read_write> y: array<vec4f>;
        @compute @workgroup_size(16) fn main(@builtin(workgroup_id) g: vec3u,
          @builtin(local_invocation_index) s: u32) {
          let v = stripe(g.x, s);
          for (var p = 0u; p < 4u; p++) {
            y[g.x * 64u + s / 8u * 32u + p * 8u + s % 8u] = v[p];
          }
        }`, [out, buffer(bytes)], weights.length / 256)
      const decoded = await read(out, [probe])
      if (!decoded.every((v, i) => v === weights[i])) throw Error('Q6_K unpack mismatch')
      const shards = []
      for (let first = 0; first < vocab; first += rowsPerShard) {
        const count = Math.min(rowsPerShard, vocab - first)
        const data = new Uint8Array(count * n / 256 * 210)
        const shift = shards.length
        for (let i = 0; i < count; i++) {
          const row = (i + shift) % 64, stride = n / 256 * 210
          data.set(bytes.subarray(row * stride, (row + 1) * stride), i * stride)
        }
        shards.push({ first, count, w: buffer(data) })
      }
      for (const lanes of [0, 8, 16, 32]) {
        const y = buffer(new Float32Array(vocab).fill(NaN))
        const before = gpu.submissions
        gpu.q6Lanes = gpu.q6Fallback = undefined
        const runs = await q6Output(gpu, { n, parts: shards }, lanes || 8, layout =>
          shards.map(({ first, count, w }, i) => {
            if (!lanes && layout && i === 4) throw Error('Injected last shard failure')
            const code = layout ? layout.matvec(n) : matvec('q6_k', n)
            return gpu.kernel('head', code, [x, w, { buffer: y, offset: first * 4, size: count * 4 }],
              count / (layout?.rows ?? 1))
          }))
        if (gpu.submissions !== before || (lanes ? gpu.q6Lanes !== lanes :
          !gpu.q6Fallback?.includes('Injected') || gpu.q6Lanes)) throw Error('Invalid output graph')
        const actual = await read(y, runs)
        let max = 0
        for (let i = 0; i < vocab; i++)
          max = Math.max(max, Math.abs(actual[i] - dots[(i + Math.floor(i / rowsPerShard)) % 64]))
        if (!(max <= 0.002)) throw Error('Q6_K matvec error ' + max)
        results.push({ n, lanes, max, logits: actual.length, decoded: decoded.length })
      }
      for (const { w } of shards) w.destroy()
    }
    return { adapter: gpu.info, results, greedy: await selection(gpu, true) }
  } finally { gpu.close() }
}
