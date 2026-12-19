import { load, generate } from '../src/model.js'
import { select } from './prepare.js'
import oracle from '../tests/oracle.json' with { type: 'json' }

const settings = { selection: 'cpu', prefill: 'serial', temperature: 0, seed: 42, maxNewTokens: 16 }
const continuation = oracle.q4_0.steps.map(([id]) => id)
const prompts = { short: oracle.q4_0, long: oracle.repeatedTags }

async function generation(model, fixture, fixed) {
  // Still read and sample every set of logits. For the fixed case only,
  // override the next feedback ID and continue even on an EOS prediction.
  const prefix = fixture.promptIds.length
  const target = fixed ? {
    ...model, tokens: { ...model.tokens, eos: new Set() },
    forward: (id, position, predict) =>
      model.forward(position < prefix ? id : continuation[position - prefix], position, predict),
  } : model
  let text = ''
  const start = performance.now()
  const result = await generate(target, { ...settings, prompt: fixture.prompt }, s => { text += s })
  const totalMs = performance.now() - start
  const { promptIds, ids, reason, ttftMs, decodeTokensPerSecond, dispatches } = result
  if (String(promptIds) !== String(fixture.promptIds)) throw Error('Prompt mismatch')
  if (fixture === prompts.short && String(ids.slice(0, 3)) !== String(continuation.slice(0, 3)))
    throw Error('Reference decision mismatch')
  if (!fixed && !text.trim()) throw Error('Empty generation')
  const steps = Object.values(dispatches).reduce((a, b) => a + b, 0)
  return { ids, text, reason, generated: ids.length, dispatches: steps, ttftMs, decodeTokensPerSecond, totalMs }
}

async function measure(gpu, stats) {
  const { device } = gpu
  device.queue.writeBuffer(stats.step, 0, new Uint32Array([0, 0]))
  const times = {}
  for (const [name, run] of stats.micro) {
    const count = name.startsWith('output') ? 32 : 256
    async function batch() {
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      for (let i = 0; i < count; i++) run(pass)
      pass.end()
      const command = encoder.finish()
      const start = performance.now()
      device.queue.submit([command])
      await device.queue.onSubmittedWorkDone()
      return (performance.now() - start) * 1000 / count
    }
    await batch()
    times[name] = await batch()
    gpu.check()
  }
  return times
}

export async function run(api, read, variant) {
  const stats = select(variant)
  const start = performance.now()
  const model = await load(api, read, undefined, { expectedVariant: 'q4_0' })
  const { gpu, info } = model
  try {
    await gpu.device.queue.onSubmittedWorkDone()
    const loadMs = performance.now() - start
    if (info.adapter.fallback !== false || /swiftshader|llvmpipe|software/i.test(JSON.stringify(info.adapter)))
      throw Error('Hardware required: ' + JSON.stringify(info.adapter))
    const { repackMs, scratchBytes, uploadMs, setupMs } = stats
    const { adapter, context, sha256, weightBytes, gpuBufferBytes } = info
    const generationRuns = {}
    for (const [name, fixture] of Object.entries(prompts)) {
      generationRuns[name] = await generation(model, fixture, false)
      generationRuns[name + 'Fixed'] = await generation(model, fixture, true)
    }
    const microUs = await measure(gpu, stats)
    return {
      config: { adapter, sha256, context, settings, continuation, short: prompts.short.promptIds,
        long: prompts.long.promptIds },
      load: { loadMs, repackMs, uploadMs, setupMs, scratchBytes, weightBytes,
        steadyBytes: gpuBufferBytes, peakBytes: gpu.bytes },
      generation: generationRuns, microUs,
    }
  } finally {
    stats.micro.clear()
    stats.step = null
    gpu.close()
  }
}
