// Only the benchmark bundle redirects model.js here. Use the actual graph
// bindings for isolated timing, including the same output as ffn_down.
import { prepare as original } from '../../src/qwen.js'
import { gguf, split } from '../../src/q4.js'
import { hidden, width, layers } from '../../src/gguf.js'
import { check } from '../decode/selection.js'

let experiment
export function select(layout, arm, integrated) {
  experiment = { layout, arm, integrated, runs: [] }
  return experiment
}

export async function prepare(gpu, tensors, status) {
  const stats = experiment
  const { layout, arm, integrated, runs } = stats
  const fused = arm === 'fused'
  const { kernel, buffer } = gpu
  let compiled, up = false, count = 0
  gpu.buffer = function (name, size, data, usage) {
    if (name === 'up') up = true
    if (name !== 'normalized') return buffer.call(this, name, size, data, usage)
    stats.input = buffer.call(this, name, size, data,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
    return stats.input
  }
  gpu.kernel = function (label, code, bindings, groups) {
    const combined = label === 'ffn.swiglu'
    const projection = label === 'matvec.q4_0' && /\.ffn_(gate|up)\.weight$/.test(bindings[1].label)
    if (combined) {
      const prefix = 'blk.' + count++ + '.ffn_'
      check(bindings.length === 4 && bindings[0] === stats.input && bindings[1].label === prefix + 'gate.weight' &&
        bindings[2].label === 'gate' && bindings[3].label === prefix + 'up.weight' && groups === hidden / 8,
        'Unexpected fused bindings')
      if (arm === 'failure' && count === layers) throw Error('Injected last binding failure')
    }
    // Change only gate/up to the word kernel for the matched GGUF control.
    if (projection && arm === 'matched') {
      code = gguf.matvec(width)
      groups = hidden / 8
    }
    if (label === 'matvec.q8_0' && gpu.info.fallback === false)
      check(groups * 8 === bindings[2].size / 4, 'Q8 word projection unavailable')
    const run = kernel.call(this, label, code, bindings, groups)
    if (combined || projection || label === 'swiglu') runs.push(run)
    return run
  }
  try {
    const fusion = fused && integrated ? undefined : fused || arm === 'failure'
    const model = await original(gpu, tensors, message => {
      if (message === 'Compiling WebGPU kernels') compiled = performance.now()
      status(message)
    }, layout === 'split' ? split : null, undefined, fusion)
    stats.setupMs = performance.now() - compiled
    check(up !== fused && count === (fused || arm === 'failure' ? layers : 0), 'Unexpected fusion setup')
    if (arm === 'failure') check(!gpu.pipelines.has((layout === 'split' ? split : gguf).fused(width)), 'Rollback failed')
    else check(runs.length === layers * (fused ? 1 : 3), 'Subgraph coverage mismatch')
    return model
  } finally {
    gpu.kernel = kernel
    gpu.buffer = buffer
  }
}
