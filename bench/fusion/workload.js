import { load } from '../../src/model.js'
import { layers, width, hidden } from '../../src/gguf.js'
import { chunkRows } from '../../src/qwen.js'
import oracle from '../../tests/oracle.json' with { type: 'json' }
import { trial, hardware, reference, fixtures, settings, continuation } from '../decode/workload.js'
import { check } from '../decode/selection.js'
import { select } from './prepare.js'

const cases = [['short', 'serial'], ['long', 'batch']]
const same = (a, b) => a.reason === b.reason && a.text === b.text && String(a.ids) === String(b.ids)
const total = counts => Object.values(counts).reduce((a, b) => a + b, 0)
const repeats = 8

async function generation(model, arm, fixed) {
  const results = {}
  for (const [name, prefill] of cases) {
    const result = results[name] = await trial(model, name, 'default', prefill, { fixed })
    const { predictions, prefillDispatches, prefillSubmissions } = result
    // Oracle replay continues counting on the GPU after generation.
    const counts = result.dispatches = { ...model.gpu.dispatches }
    const batch = prefill === 'batch' ? prefillSubmissions : 0
    const single = predictions - 1 + prefillSubmissions - batch
    const fused = arm === 'fused'
    check((counts['ffn.swiglu'] ?? 0) === layers * (fused ? single : 0) &&
      (counts.swiglu ?? 0) === layers * (batch + (fused ? 0 : single)) &&
      counts['matvec.q8_0'] === predictions * 5, 'Wrong graph')
    const decode = total(counts) - prefillDispatches
    check(decode === (predictions - 1) * (fused ? 249 : 297), 'Decode dispatch count')
    if (predictions > 1) result.dispatchesPerDecode = decode / (predictions - 1)
    if (name === 'short') check(String(result.ids.slice(0, 3)) === String(continuation.slice(0, 3)), 'Wrong prefix')
  }
  return results
}

async function verifyModel(model, arm, baseline) {
  const checks = await generation(model, arm, false)
  for (const [name, prefill] of cases) {
    const item = checks[name]
    let maxError = 0
    item.referenceIds = await reference(model, fixtures[name], prefill, (logits, step) => {
      const ref = baseline[name + step] ??= logits
      for (let j = 0; j < logits.length; j++) {
        const error = Math.abs(logits[j] - ref[j])
        if (!(error <= 2e-4 * (1 + Math.abs(ref[j])))) throw Error('Logit mismatch ' + [name, step, j])
        maxError = Math.max(maxError, error)
      }
    })
    item.maxError = maxError
    item.seeded = await trial(model, name, 'default', prefill, { temperature: 0.8 })
    baseline[name] ??= item
    check(same(item, baseline[name]) && same(item.seeded, baseline[name].seeded), 'Sequence mismatch ' + name)
  }
  for (const [name] of cases) {
    const { dispatches, prefillDispatches, predictions, dispatchesPerDecode = 0 } = checks[name]
    check(total(dispatches) === prefillDispatches + (predictions - 1) * dispatchesPerDecode,
      'Saved dispatch count changed during verification for ' + arm + ' ' + name)
  }
  return checks
}

// Time the complete 24-layer sweep on resident weights through queue
// completion. Supply the same normalized vector in every arm and layer.
async function micro(gpu, { input, runs }) {
  const { device } = gpu
  const x = Float32Array.from({ length: width }, (_, i) => Math.sin(i * 0.83))
  device.queue.writeBuffer(input, 0, x)
  await device.queue.onSubmittedWorkDone()
  async function sweep() {
    gpu.dispatches = {}
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    for (let i = 0; i < repeats; i++) for (const run of runs) run(pass)
    pass.end()
    const command = encoder.finish()
    const start = performance.now()
    device.queue.submit([command])
    await device.queue.onSubmittedWorkDone()
    const microUs = (performance.now() - start) * 1000 / (repeats * layers)
    gpu.check()
    check(total(gpu.dispatches) === repeats * runs.length, 'Missing micro dispatch')
    return { microUs, dispatches: gpu.dispatches, submissions: 1 }
  }
  await sweep()
  return sweep()
}

function summarize(rounds, arms) {
  function stats(get, higher = false) {
    const result = {}
    for (const arm of arms) {
      const values = rounds.map(r => get(r[arm])).sort((a, b) => a - b)
      check(values.length === 7 && values.every(v => Number.isFinite(v) && v >= 0), 'Invalid samples')
      const wins = rounds.filter(r => higher ? get(r.fused) > get(r[arm]) : get(r.fused) < get(r[arm])).length
      result[arm] = { min: values[0], median: values[3], max: values[6], fusedWins: arm === 'fused' ? undefined : wins }
    }
    return result
  }
  const summary = { microUs: stats(r => r.micro.microUs), load: {} }
  for (const key of Object.keys(rounds[0].unfused.load)) summary.load[key] = stats(r => r.load[key])
  for (const [name] of cases) {
    const metrics = summary[name] = {}
    for (const key of ['decodeTokensPerSecond', 'ttftMs', 'totalMs'])
      metrics[key] = stats(r => r.results[name][key], key === 'decodeTokensPerSecond')
  }
  return summary
}

export async function run(api, read, verify, variant, layout, integrated) {
  const arms = layout === 'split' ? ['unfused', 'fused'] : ['unfused', 'matched', 'fused']
  const baseline = {}
  let config
  async function sample(arm, fixed) {
    const stats = select(layout, arm, integrated)
    const start = performance.now()
    const model = await load(api, read, undefined, { expectedVariant: variant })
    const { gpu, info } = model
    try {
      await gpu.device.queue.onSubmittedWorkDone()
      const loadMs = performance.now() - start
      const { adapter, sha256, weightLayout, weightBytes, gpuBufferBytes } = info
      const current = { adapter, sha256, weightLayout, weightBytes }
      config ??= current
      check(weightLayout === layout && weightBytes === 422782464 &&
        JSON.stringify(config) === JSON.stringify(current), 'Hardware or model changed')
      baseline.bytes ??= gpuBufferBytes
      check(baseline.bytes - gpuBufferBytes === (arm === 'fused' ? hidden * 4 : 0), 'Unexpected scratch allocation')
      if (verify) return await verifyModel(model, arm, baseline)
      hardware(adapter)
      const before = performance.now()
      check(await model.greedy(), 'GPU selection unavailable')
      const selectorMs = performance.now() - before
      await generation(model, arm, fixed)
      const results = await generation(model, arm, fixed)
      return { results, micro: await micro(gpu, stats), load: { loadMs, setupMs: stats.setupMs,
        selectorMs, batchMs: gpu.batchSetupMs, gpuBufferBytes, peakGpuBytes: gpu.bytes } }
    } finally { gpu.close() }
  }
  const metadata = { settings, integrated, chunkRows, oracle: oracle.revision, continuation,
    micro: { repeats, layers, width, hidden, timing: 'host submit through queue completion per layer, us' },
    prompts: Object.fromEntries(cases.map(([name]) => [name, fixtures[name].promptIds])) }
  if (verify) {
    const checks = {}
    for (const arm of [...arms, 'failure']) checks[arm] = await sample(arm, false)
    return { config, metadata, checks }
  }
  async function collect(fixed) {
    const rounds = []
    for (let i = 0; i <= 7; i++) {
      const order = arms.slice()
      if (i % 2) order.reverse()
      if (arms.length === 3) order.splice(i % 3, 0, ...order.splice(1, 1))
      const round = { order }
      for (const arm of order) round[arm] = await sample(arm, fixed)
      rounds.push(round)
    }
    const warmup = rounds.shift()
    const equivalent = [warmup, ...rounds].every(round => arms.every(arm => cases.every(([name]) => {
      const result = round[arm].results[name]
      return result.ids.length === settings.maxNewTokens && same(result, warmup.unfused.results[name])
    })))
    return { warmup, rounds, equivalent }
  }
  const greedy = await collect(false)
  const fixed = greedy.equivalent ? undefined : await collect(true)
  return { config, metadata, greedy, fixed, summary: summarize((fixed ?? greedy).rounds, arms) }
}
