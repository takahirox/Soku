// Only the benchmark bundle redirects model.js's prepare import here.
// Delegate all allocations, sharding, setup and dispatch to the shared core.
import { prepare as original } from '../src/qwen.js'
import * as wgsl from '../src/kernels.js'
import * as layout from './layout.js'

let experiment
export function select(variant) {
  experiment = { variant, repackMs: 0, scratchBytes: 0, micro: new Map() }
  return experiment
}

const cases = new Map([
  ['blk.0.attn_k.weight', 'k'], ['blk.0.attn_q.weight', 'q'],
  ['blk.0.ffn_gate.weight', 'gate'], ['blk.0.ffn_down.weight', 'down'],
  ['token_embd.weight', 'embedding'], ['output.weight', 'output'],
])

export async function prepare(gpu, tensors, status) {
  const stats = experiment
  const split = stats.variant === 'split'
  const replacements = new Map()
  if (stats.variant !== 'baseline') {
    replacements.set(wgsl.embedding('q4_0', 896), layout.embedding(896, split))
    for (const [n, mode] of [[896, 'write'], [896, 'bias'], [896, 'add'], [4864, 'add']])
      replacements.set(wgsl.matvec('q4_0', n, mode), layout.matvec(n, mode, split))
  }

  let scratch, uploaded = 0, replaced = 0
  const { buffer, kernel } = gpu
  gpu.buffer = (name, size, data, usage) => {
    if (split && data && tensors.get(name)?.format === 'q4_0') {
      const start = performance.now()
      // Reuse one maximum-size Q4 shard. buffer() copies before returning.
      scratch ??= new Uint8Array(32768 * 896 / 32 * 18)
      stats.scratchBytes = scratch.length
      data = layout.splitQ4(data, scratch)
      stats.repackMs += performance.now() - start
      uploaded++
    }
    return buffer.call(gpu, name, size, data, usage)
  }
  gpu.kernel = (label, source, bindings, groups) => {
    if (stats.variant !== 'baseline' && label.endsWith('.q4_0')) {
      source = replacements.get(source)
      if (!source) throw Error('Unknown Q4 kernel: ' + label)
      if (label === 'matvec.q4_0') groups /= 8
      if (!Number.isInteger(groups)) throw Error('Partial row group')
      replaced++
    }
    const run = kernel.call(gpu, label, source, bindings, groups)
    const name = cases.get(bindings[1].label)
    if (name) {
      const key = name === 'embedding' || name === 'output'
        ? name + (bindings[1].size === (name === 'embedding' ? 504 : 952) * 32768 ? 'Full' : 'Tail')
        : name
      if (!stats.micro.has(key)) stats.micro.set(key, run)
      if (name === 'embedding') stats.step = bindings[0]
    }
    return run
  }
  const start = performance.now()
  let compiled
  try {
    const model = await original(gpu, tensors, message => {
      if (message === 'Compiling WebGPU kernels') compiled = performance.now()
      status(message)
    })
    stats.setupMs = performance.now() - compiled
    stats.uploadMs = compiled - start - stats.repackMs
    if (uploaded !== (split ? 173 : 0) || replaced !== (stats.variant === 'baseline' ? 0 : 173) ||
        stats.micro.size !== 8 || !compiled) throw Error('Unexpected model or kernel coverage')
    return model
  } finally {
    scratch = null
    gpu.buffer = buffer
    gpu.kernel = kernel
  }
}
