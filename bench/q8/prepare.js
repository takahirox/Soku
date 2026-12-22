// Only the benchmark bundle redirects model.js here. Capture the five
// production bindings for isolated timing without a second GPU weight copy.
import { prepare as original } from '../../src/qwen.js'
import { split } from '../../src/q4.js'
import { layout } from './layout.js'
import { check } from '../decode/selection.js'

let experiment
export function select(q4, arm) {
  experiment = { q4, arm, repackMs: 0, q4RepackMs: 0, scratchBytes: 0, runs: [], alternate: [] }
  return experiment
}

export async function prepare(gpu, tensors, status) {
  const stats = experiment
  const { q4, arm } = stats
  function measure(candidate, key) {
    if (!candidate?.pack) return candidate
    return { ...candidate, pack(bytes, scratch) {
      stats.scratchBytes = scratch.length
      const start = performance.now()
      const result = candidate.pack(bytes, scratch)
      stats[key] += performance.now() - start
      return result
    } }
  }
  const q8 = arm === 'C' ? layout(true) : arm === 'A' ? null : undefined
  const weights = q4 === 'split' ? split : null
  const { kernel } = gpu
  const shards = []
  gpu.kernel = function (label, source, bindings, groups) {
    const run = kernel.call(this, label, source, bindings, groups)
    if (label === 'matvec.q8_0') {
      stats.runs.push(run)
      shards.push(bindings)
      const { offset, size } = bindings[2]
      check(bindings[1].label === 'output.weight' && offset === (shards.length - 1) * 32768 * 4 &&
        size === (shards.length === 5 ? 20864 : 32768) * 4 && groups * (arm === 'A' ? 1 : 8) === size / 4,
      'Q8 projection mismatch')
    }
    return run
  }
  const start = performance.now()
  let compiled
  try {
    // B uses the production default. Group counts above detect a silent fallback.
    const model = await original(gpu, tensors, message => {
      if (message === 'Compiling WebGPU kernels') compiled = performance.now()
      status(message)
    }, { q4: measure(weights, 'q4RepackMs'), q8: measure(q8, 'repackMs') })
    stats.setupMs = performance.now() - compiled
    stats.uploadMs = compiled - start - stats.q4RepackMs - stats.repackMs
    check(shards.length === 5 && compiled, 'Missing Q8 output')
    stats.prepareAlternate = () => {
      if (arm === 'A') return
      const other = layout(arm === 'C', 16)
      for (const bindings of shards)
        stats.alternate.push(gpu.kernel('alternate', other.matvec(896), bindings, bindings[2].size / 4 / other.rows))
    }
    return model
  } finally { gpu.kernel = kernel }
}
