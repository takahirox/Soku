import { connect } from '../src/gpu.js'
import { subgroupRmsHalf } from '../src/kernels.js'
import { operators } from '../bench/attention/operators.js'
import { verify as gate } from './gate.js'
import { verify as down } from './down.js'
import { verify as combined } from './combined.js'

async function reductions(gpu) {
  const records = []
  const buffer = data => gpu.buffer('test', data.byteLength, new Uint8Array(data.buffer))
  async function read(code, bindings, rows, Type) {
    const stage = gpu.staging(bindings.at(-1).size)
    const run = gpu.kernel('probe', code, bindings, 1)
    const encoder = gpu.device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    run(pass, rows)
    pass.end()
    gpu.copyReadback(encoder, bindings.at(-1), stage)
    gpu.submit(encoder)
    return gpu.read(stage, Type)
  }
  for (const n of [16, 32, 47, 64]) {
    const values = await read(`enable subgroups;
      @group(0) @binding(0) var<storage, read_write> out: array<vec4u>;
      @compute @workgroup_size(${n}) fn main(@builtin(local_invocation_index) i: u32,
          @builtin(subgroup_id) id: u32, @builtin(subgroup_size) size: u32,
          @builtin(subgroup_invocation_id) lane: u32) {
        out[i] = vec4u(id, lane, size, subgroupAdd(1u));
      }`, [gpu.buffer('mapping', n * 16)], 1, Uint32Array)
    const mapping = Array.from({ length: n }, (_, i) => Array.from(values.slice(i * 4, i * 4 + 4)))
    for (const [id, lane, size, live] of mapping) {
      if (size < gpu.info.subgroupMinSize || size > gpu.info.subgroupMaxSize || lane >= live || live > size ||
          mapping.filter(([group]) => group === id).length !== live ||
          mapping.filter(([g, l]) => g === id && l === lane).length !== 1) throw Error('Invalid mapping')
    }
    records.push({ n, mapping })
  }
  const n = 2048, rows = 35
  const x = Float32Array.from({ length: n * rows }, (_, i) => Math.cos(i / 17) * (i % 23 - 11))
  x.fill(0, 0, 2 * n)
  x[n] = -1e15
  const w = Float32Array.from({ length: n }, (_, i) => i ? Math.sin(i) : 1e6)
  const values = await read(subgroupRmsHalf, [buffer(x), buffer(w), gpu.buffer('y', x.length * 2)], rows, Float16Array)
  let maxError = 0
  for (let r = 0; r < rows; r++) {
    const row = x.subarray(r * n, (r + 1) * n)
    const scale = 1 / Math.sqrt(row.reduce((sum, v) => sum + v * v, 0) / n + 1e-6)
    for (const [i, v] of row.entries()) {
      const expected = Math.min(65504, Math.max(-65504, v * scale * w[i]))
      maxError = Math.max(maxError, Math.abs(values[r * n + i] - expected) / (1 + Math.abs(expected)))
    }
  }
  if (!(maxError <= 0.0005)) throw Error('RMS error ' + maxError)
  return { records, n, rows, maxError }
}

export async function verify(api) {
  const gpu = await connect(api, true, true)
  const result = { adapter: gpu.info }
  try {
    if (gpu.info.fallback !== false) throw Error('Hardware required')
    if (!gpu.info.subgroups) return result
    result.rms = await reductions(gpu)
  } finally { gpu.close() }
  result.attention = await operators(api, true)
  result.gate = await gate(api, true)
  result.down = await down(api, true)
  result.qkv = await combined(api, 'subgroups')
  return result
}
