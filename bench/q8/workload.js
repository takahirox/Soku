import { load } from '../../src/model.js'
import { chunkRows } from '../../src/qwen.js'
import oracle from '../../tests/oracle.json' with { type: 'json' }
import { trial, hardware, reference, fixtures, settings, continuation } from '../decode/workload.js'
import { check } from '../decode/selection.js'
import { select } from './prepare.js'
import { summarize } from './report.js'

const cases = [['short', 'serial'], ['long', 'batch']]
const arms = ['A', 'B', 'C']
const same = (a, b) => a.reason === b.reason && a.text === b.text && String(a.ids) === String(b.ids)

async function verifyModel(model, baseline, arm) {
  const checks = {}
  for (const [name, prefill] of cases) {
    let maxError = 0
    const ids = await reference(model, fixtures[name], prefill, (logits, i) => {
      if (arm === 'A') baseline[name + i] = logits
      const ref = baseline[name + i]
      for (let j = 0; j < logits.length; j++) {
        const error = Math.abs(logits[j] - ref[j])
        if (!(error <= 2e-4 * (1 + Math.abs(ref[j])))) throw Error('Logit mismatch ' + [name, i, j])
        maxError = Math.max(maxError, error)
      }
    })
    const greedy = await trial(model, name, 'default', prefill)
    check(same(greedy, await trial(model, name, 'cpu', prefill)), 'GPU selection mismatch')
    const seeded = await trial(model, name, 'default', prefill, { temperature: 0.8 })
    check(same(seeded, await trial(model, name, 'cpu', prefill, { temperature: 0.8 })), 'Seeded mismatch')
    if (arm === 'A') baseline[name] = { greedy, seeded }
    checks[name] = { ids, maxError, greedy, seeded, matchesGreedy: same(greedy, baseline[name].greedy),
      matchesSeeded: same(seeded, baseline[name].seeded) }
    check(checks[name].matchesSeeded, 'Investigate seeded divergence ' + name)
  }
  return checks
}

// Submit a pre-encoded batch, waiting for all 32 repetitions. Host time
// includes queue and synchronization overhead, without logit readback.
async function micro(gpu, runs) {
  const { device } = gpu
  const times = {}
  for (const [name, kernels] of [['full', [runs[0]]], ['tail', [runs[4]]], ['vocab', runs]]) {
    for (let i = 0; i < 2; i++) {
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      for (let j = 0; j < 32; j++) for (const run of kernels) run(pass)
      pass.end()
      const command = encoder.finish()
      const start = performance.now()
      device.queue.submit([command])
      await device.queue.onSubmittedWorkDone()
      times[name] = (performance.now() - start) * 1000 / 32
      gpu.check()
    }
  }
  return times
}

async function generation(model, fixed, reverse) {
  const samples = {}
  for (const [name, prefill] of cases) {
    const pair = samples[name] = {}
    for (const mode of reverse ? ['cpu', 'default'] : ['default', 'cpu']) {
      const result = pair[mode] = await trial(model, name, mode, prefill, { fixed })
      check(result.predictions > 0 && model.gpu.dispatches['matvec.q8_0'] === result.predictions * 5,
        'Missing Q8 dispatch')
      if (name === 'short') check(String(result.ids.slice(0, 3)) === String(continuation.slice(0, 3)), 'Wrong prefix')
    }
    check(same(pair.default, pair.cpu), 'GPU and CPU disagree')
  }
  return samples
}

export async function run(api, read, verify, variant, layout) {
  const baseline = {}
  let config
  async function sample(arm, index, fixed) {
    const stats = select(layout, arm)
    const start = performance.now()
    let fileBytes
    const model = await load(api, read, undefined, { expectedVariant: variant,
      onVerified(bytes) { fileBytes = bytes.length } })
    const { gpu, info } = model
    try {
      await gpu.device.queue.onSubmittedWorkDone()
      const loadMs = performance.now() - start
      const { adapter, sha256, weightLayout, weightBytes, gpuBufferBytes } = info
      check(weightLayout === layout && weightBytes === 422782464, 'Unexpected Q4 weights')
      const current = { adapter, sha256, weightLayout, weightBytes, gpuBufferBytes, fileBytes }
      config ??= current
      check(JSON.stringify(config) === JSON.stringify(current), 'Hardware or model changed')
      if (verify) return await verifyModel(model, baseline, arm)
      hardware(adapter)
      const { repackMs, q4RepackMs, scratchBytes, uploadMs, setupMs } = stats
      const before = performance.now()
      check(await model.greedy(), 'Selector unavailable')
      const selectorMs = performance.now() - before
      const reverse = index % 2 === 1
      await generation(model, fixed, !reverse)
      const result = await generation(model, fixed, reverse)
      const microUs = await micro(gpu, stats.runs)
      stats.prepareAlternate()
      const alternateUs = stats.alternate.length ? await micro(gpu, stats.alternate) : undefined
      return { load: { loadMs, repackMs, q4RepackMs, uploadMs, setupMs, selectorMs,
        batchMs: gpu.batchSetupMs, scratchBytes, estimatedHostBytes: fileBytes + scratchBytes,
        peakGpuBytes: gpu.bytes }, microUs, alternateUs, [fixed ? 'fixed' : 'greedy']: result }
    } finally { gpu.close() }
  }

  const metadata = { settings, chunkRows, oracle: oracle.revision, continuation,
    prompts: Object.fromEntries(cases.map(([name]) => [name, fixtures[name].promptIds])) }
  if (verify) {
    const checks = {}
    for (const arm of arms) checks[arm] = await sample(arm)
    return { config, metadata, checks }
  }
  async function collect(fixed) {
    const rounds = []
    for (let i = 0; i <= 7; i++) {
      const order = arms.slice(i % arms.length).concat(arms.slice(0, i % arms.length))
      if (i % 2) order.reverse()
      const round = { order }
      for (const arm of order) round[arm] = await sample(arm, i, fixed)
      rounds.push(round)
    }
    return { warmup: rounds.shift(), rounds }
  }
  const greedy = await collect(false)
  const changed = [greedy.warmup, ...greedy.rounds].some(round => arms.some(arm =>
    cases.some(([name]) => {
      const result = round[arm].greedy[name].default
      return result.ids.length !== 17 || !same(result, greedy.warmup.A.greedy[name].default)
    })))
  const fixed = changed ? await collect(true) : undefined
  return { config, metadata, greedy, fixed, summary: summarize((fixed ?? greedy).rounds, arms, changed) }
}
