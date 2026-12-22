// Only the benchmark bundle redirects model.js's prepare import here.
// Delegate all allocations, sharding, setup and dispatch to the shared core.
import { prepare as original } from '../src/qwen.js'
import { split } from '../src/q4.js'
import { control } from './control.js'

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
  let uploaded = 0, projections = 0
  const measured = {
    ...split,
    pack(bytes, scratch) {
      const start = performance.now()
      const data = split.pack(bytes, scratch)
      stats.repackMs += performance.now() - start
      stats.scratchBytes = scratch.length
      uploaded++
      return data
    },
  }
  const layout = { baseline: null, split: measured, control }[stats.variant]
  const { kernel } = gpu
  gpu.kernel = (label, source, bindings, groups) => {
    if (label.endsWith('.q4_0')) projections++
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
    }, { q4: layout, fusion: false }) // Keep the isolated gate projection in the layout benchmark.
    stats.setupMs = performance.now() - compiled
    stats.uploadMs = compiled - start - stats.repackMs
    if (uploaded !== (layout?.pack ? 173 : 0) || projections !== 173 ||
        stats.micro.size !== 8 || !compiled) throw Error('Unexpected model or kernel coverage')
    return model
  } finally {
    gpu.kernel = kernel
  }
}
