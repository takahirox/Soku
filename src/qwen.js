import { layers, width, hidden, kv, vocab, context } from './gguf.js'
import { selectQ4 } from './q4.js'
import * as wgsl from './kernels.js'

// Even the largest FP16 shard fits in 56 MiB. Shards also keep each
// one-workgroup-per-row dispatch within WebGPU's 65535 group limit.
const rowsPerShard = 32768

export async function prepare(gpu, tensors, status, q4 = selectQ4(gpu.info)) {
  const { device } = gpu
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  const weights = new Map()
  let uploaded = 0, scratch
  for (const { name, shape, data, format } of tensors.values()) {
    const rows = shape[1] ?? 1, stride = data.length / rows
    const layout = format === 'q4_0' ? q4 : null
    const parts = []
    for (let first = 0; first < rows; first += rowsPerShard) {
      const count = Math.min(rowsPerShard, rows - first)
      let bytes = data.subarray(first * stride, (first + count) * stride)
      if (layout?.pack) {
        // The embedding is the largest Q4 shard. buffer() copies synchronously.
        scratch ??= new Uint8Array(rowsPerShard * width / 32 * 18)
        bytes = layout.pack(bytes, scratch)
      }
      const buffer = gpu.buffer(name, bytes.length, bytes, GPUBufferUsage.STORAGE)
      parts.push({ buffer, first, count })
    }
    weights.set(name, { parts, format, layout, n: shape[0] })
    if (++uploaded % 32 === 0) {
      status(`Uploading tensors · ${uploaded} of ${tensors.size}`)
      await new Promise(resolve => setTimeout(resolve, 0))
    }
  }
  scratch = null
  const weightBytes = gpu.bytes
  status('Compiling WebGPU kernels')
  const vector = (name, n) => gpu.buffer(name, n * 4)
  const step = gpu.buffer('step', 8, null, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
  const x = vector('residual', width), norm = vector('normalized', width)
  const q = vector('query', width), k = vector('key', kv), v = vector('value', kv)
  const attn = vector('attention', width)
  const gate = vector('gate', hidden), up = vector('up', hidden)
  const logits = vector('logits', vocab), staging = gpu.staging(logits.size)
  const single = name => weights.get(name).parts[0].buffer

  const table = weights.get('token_embd.weight')
  const embed = table.parts.map(({ buffer }) => gpu.kernel('embedding.' + table.format,
    table.layout ? table.layout.embedding(width) : wgsl.embedding(table.format, width),
    [step, buffer, x], width / 64))
  const body = [], head = []
  function normalize(list, name) {
    list.push(gpu.kernel('rms', wgsl.rms, [x, single(name + '.weight'), norm], 1))
  }
  function project(list, name, input, output, mode = 'write') {
    const { n, format, parts, layout } = weights.get(name + '.weight')
    for (const { buffer, first, count } of parts) {
      const bindings = [input, buffer, { buffer: output, offset: first * 4, size: count * 4 }]
      if (mode === 'bias') bindings.push(single(name + '.bias'))
      const code = layout ? layout.matvec(n, mode) : wgsl.matvec(format, n, mode)
      list.push(gpu.kernel('matvec.' + format, code, bindings, layout ? count / 8 : count))
    }
  }
  for (let i = 0; i < layers; i++) {
    const prefix = 'blk.' + i + '.'
    const keys = vector(prefix + 'keys', kv * context)
    const values = vector(prefix + 'values', kv * context)
    normalize(body, prefix + 'attn_norm')
    project(body, prefix + 'attn_q', norm, q, 'bias')
    project(body, prefix + 'attn_k', norm, k, 'bias')
    project(body, prefix + 'attn_v', norm, v, 'bias')
    body.push(gpu.kernel('rope', wgsl.rotate, [step, q, k, v, keys, values], 14))
    body.push(gpu.kernel('attention', wgsl.attention, [step, q, keys, values, attn], 14))
    project(body, prefix + 'attn_output', attn, x, 'add')
    normalize(body, prefix + 'ffn_norm')
    project(body, prefix + 'ffn_gate', norm, gate)
    project(body, prefix + 'ffn_up', norm, up)
    body.push(gpu.kernel('swiglu', wgsl.swiglu, [gate, up], hidden / 64))
    project(body, prefix + 'ffn_down', gate, x, 'add')
  }
  normalize(head, 'output_norm')
  project(head, 'output', norm, logits)
  const validation = await device.popErrorScope()
  const allocation = await device.popErrorScope()
  if (validation || allocation) throw Error('WebGPU setup failed: ' + (validation ?? allocation).message)
  gpu.check()

  // Position zero starts a new sequence. Each step overwrites its cache
  // slot before attention and can only read the current sequence's prefix.
  async function forward(id, position, predict) {
    gpu.check()
    if (position >= context || id < 0 || id >= vocab) throw Error('Token or position out of range')
    const encoder = device.createCommandEncoder()
    device.queue.writeBuffer(step, 0, new Uint32Array([id % rowsPerShard, position]))
    const pass = encoder.beginComputePass()
    embed[Math.floor(id / rowsPerShard)](pass)
    for (const run of body) run(pass)
    if (predict) for (const run of head) run(pass)
    pass.end()
    if (predict) encoder.copyBufferToBuffer(logits, 0, staging, 0, logits.size)
    device.queue.submit([encoder.finish()])
    if (predict) return gpu.read(staging)
    if (position % 8 === 7) await device.queue.onSubmittedWorkDone()
  }
  return { forward, weightBytes, weightLayout: table.layout?.pack ? 'split' : 'gguf' }
}
