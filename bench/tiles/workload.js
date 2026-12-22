import { load, generate } from '../../src/model.js'
import { tileStorage } from '../../src/qwen.js'

function check(ok, message) {
  if (!ok) throw Error(message)
}

// Enable optional timestamps solely in the experiment. Every arm uses the
// same device descriptor and only isolated passes actually write timestamps.
async function open(api, read, variant, plan) {
  const adapter = await api.requestAdapter({ powerPreference: 'high-performance' })
  const requiredFeatures = adapter.features.has('timestamp-query') ? ['timestamp-query'] : []
  const instrumented = { requestAdapter: () => ({
    info: adapter.info, requestDevice: options => adapter.requestDevice({ ...options, requiredFeatures }),
  }) }
  const start = performance.now()
  let setup
  const model = await load(instrumented, read, message => {
    if (message.startsWith('Compiling')) setup = performance.now()
  }, { expectedVariant: variant, prefillPlan: plan })
  const { gpu, info } = model
  await gpu.device.queue.onSubmittedWorkDone()
  check(info.adapter.fallback === false && model.prefill, 'Hardware Q4 batching required')
  const ready = performance.now()
  const projections = {}
  const kernel = gpu.kernel.bind(gpu)
  gpu.kernel = (label, code, bindings, groups) => {
    const run = kernel(label, code, bindings, groups)
    if (label === 'matmul.q4_0' && bindings[1].label.startsWith('blk.0.'))
      projections[bindings[1].label.split('.')[2]] = run
    return run
  }
  return { model, projections, info: { ...info, readyMs: ready - start, setupMs: ready - setup } }
}

async function isolate({ model: { gpu }, projections }) {
  const { device, batchPlan: { tile } } = gpu
  const timestamps = device.features.has('timestamp-query')
  const querySet = timestamps && device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = timestamps && device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = timestamps && gpu.staging(16)
  const repeats = 16
  const samples = {}
  for (const name of ['attn_q', 'attn_k', 'attn_output', 'ffn_gate', 'ffn_down']) {
    const times = []
    for (let i = 0; i < 8; i++) {
      await device.queue.onSubmittedWorkDone()
      const start = performance.now()
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass(timestamps ? {
        timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
      } : {})
      for (let j = 0; j < repeats; j++) projections[name](pass, 32 / tile)
      pass.end()
      if (timestamps) {
        encoder.resolveQuerySet(querySet, 0, 2, resolve, 0)
        gpu.copyReadback(encoder, resolve, stage)
      }
      gpu.submit(encoder)
      let elapsed
      if (timestamps) {
        const [a, b] = await gpu.read(stage, BigUint64Array)
        elapsed = Number(b - a) / 1e6
      } else {
        await device.queue.onSubmittedWorkDone()
        elapsed = performance.now() - start
      }
      gpu.check()
      check(elapsed > 0, 'Invalid projection timing')
      times.push(elapsed / repeats)
    }
    samples[name] = { warmup: times.shift(), times, ...stats(times) }
  }
  return { timer: timestamps ? 'timestamp-query' : 'host', repeats, rows: 32, samples }
}

async function stop(model, prompt) {
  const controller = new AbortController()
  const { gpu } = model
  const submit = gpu.submit
  let start
  gpu.submit = encoder => {
    submit.call(gpu, encoder)
    start = performance.now()
    controller.abort()
  }
  try {
    const result = await generate(model, { prompt, maxNewTokens: 17 },
      () => { throw Error('Output after stop') }, controller.signal)
    await gpu.device.queue.onSubmittedWorkDone()
    check(result.reason === 'stopped' && result.submissions === 1, 'Stop failed')
    return performance.now() - start
  } finally { gpu.submit = submit }
}

function stats(values) {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return { min: sorted[0], median: (sorted[mid] + sorted[sorted.length - 1 - mid]) / 2, max: sorted.at(-1) }
}

export async function run(api, read, { variant, fixtures, arms, schedule }) {
  const records = [], models = {}, configs = {}, answers = {}, summary = {}
  const names = Object.keys(arms)
  async function trial(arm, workload, round) {
    const { model } = models[arm]
    const { prompt, promptIds, budget } = fixtures[workload]
    const start = performance.now()
    const result = await generate(model, { prompt, maxNewTokens: budget }, () => {})
    const totalMs = performance.now() - start
    const { ids, dispatches, batchPlan, batchFallback, prefillFallback, prefillMs, ttftMs,
      prefillSubmissions, prefillDispatches, submissions, gpuBufferBytes } = result
    const decodeMs = (budget - 1) * 1000 / result.decodeTokensPerSecond
    check(String(result.promptIds) === String(promptIds) && ids.length === budget &&
      String(answers[workload] ??= ids) === String(ids), 'Unmatched IDs for ' + workload + ' ' + arm)
    const plan = arms[arm]
    check(!batchFallback && !prefillFallback && batchPlan &&
      (!plan || (batchPlan.tile === plan.tile && batchPlan.chunk === plan.capacity)) &&
      prefillSubmissions === Math.ceil(promptIds.length / batchPlan.chunk) &&
      dispatches['matmul.q4_0'] === prefillSubmissions * model.info.config.layers * 7 &&
      dispatches['greedy.final'] === budget, 'Unexpected path ' + JSON.stringify(result.batchPlan))
    records.push({ arm, workload, round, ids, batchPlan, batchFallback, prefillFallback, ttftMs, prefillMs,
      decodeMs, totalMs, prefillSubmissions, prefillDispatches, submissions, dispatches: { ...dispatches }, gpuBufferBytes,
      workgroupBytes: tileStorage(batchPlan.tile), batchSetupMs: round === 'first' ? model.gpu.batchSetupMs : 0 })
  }
  try {
    for (const arm of names) {
      const current = models[arm] = await open(api, read, variant, arms[arm])
      configs[arm] = current.info
      await trial(arm, 'long', 'first')
      for (const workload in fixtures) await trial(arm, workload, 'warmup')
    }
    for (const [round, order] of schedule.entries())
      for (const workload in fixtures)
        for (const arm of order) await trial(arm, workload, round)
    for (const arm of names) {
      const current = models[arm]
      const stopMs = []
      for (let i = 0; i < 3; i++) stopMs.push(await stop(current.model, fixtures.near.prompt))
      await trial(arm, 'short', 'reset')
      configs[arm].stop = { stopMs, ...stats(stopMs) }
      configs[arm].operators = await isolate(current)
      summary[arm] = {}
      for (const workload in fixtures) {
        const rows = name => records.filter(r => r.arm === name && r.workload === workload && Number.isInteger(r.round))
        const paired = rows(arm), baseline = rows('A')
        const metrics = {}
        for (const key of ['ttftMs', 'prefillMs', 'decodeMs', 'totalMs']) {
          const deltas = paired.map((r, i) => r[key] - baseline[i][key])
          metrics[key] = { ...stats(paired.map(r => r[key])), delta: stats(deltas), wins: deltas.filter(d => d < 0).length }
        }
        summary[arm][workload] = metrics
      }
    }
    return { configs, records, summary }
  } finally {
    for (const { model } of Object.values(models)) model.gpu.close()
  }
}
