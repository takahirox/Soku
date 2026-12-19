import { generate, load, sampler } from '../../src/model.js'
import { chunkRows } from '../../src/qwen.js'
import { vocab } from '../../src/gguf.js'
import { select } from './prepare.js'
import oracle from '../../tests/oracle.json' with { type: 'json' }

const prompts = {
  short: oracle.q4_0.prompt,
  long: oracle.repeatedTags.prompt,
  near: oracle.repeatedTags.prompt + '<tool_call></tool_call>\n'.repeat(85),
}
const settings = { selection: 'cpu', temperature: 0, seed: 42, maxNewTokens: 16 }
const continuation = oracle.q4_0.steps.map(([id]) => id)
const greedy = sampler(0, 42)
function check(condition, message) {
  if (!condition) throw Error(message)
}
function decisions(ids, fixture) {
  for (const [i, [id, margin]] of fixture.steps.entries()) {
    if (margin > 1) check(ids[i] === id, 'Oracle mismatch at ' + i)
    if (ids[i] !== id) break // Later oracle decisions need an identical prefix.
  }
}

async function stop(model, prefill) {
  const controller = new AbortController()
  const { gpu } = model
  const submit = gpu.submit
  let start
  gpu.submit = encoder => {
    submit.call(gpu, encoder)
    // Request stop with the first command already in flight.
    start = performance.now()
    controller.abort()
  }
  try {
    const result = await generate(model, { prompt: prompts.near, prefill, ...settings },
      () => { throw Error('Unexpected output after stop') }, controller.signal)
    await gpu.device.queue.onSubmittedWorkDone()
    check(result.reason === 'stopped' && !result.generated && result.submissions === 1, 'Stop failed')
    return performance.now() - start
  } finally {
    gpu.submit = submit
  }
}

async function verifyFallback(model, config) {
  // Leave a different prefix in KV and fail after allocating the slab and
  // compiling the projections, just before the first gather is bound.
  await trial(model, config, 'short', 'serial')
  const { gpu } = model
  const { kernel, bytes, pipelines } = gpu
  gpu.kernel = function (label, ...args) {
    if (label === 'gather.q4_0') throw Error('injected gather failure')
    return kernel.call(this, label, ...args)
  }
  try {
    const result = await generate(model, { ...settings, prompt: prompts.long }, () => {})
    check(result.prefill === 'serial' && result.prefillFallback?.includes('injected gather failure') &&
      result.prefillSubmissions === config.prompts.long.length && !result.dispatches['matmul.q4_0'] &&
      gpu.bytes === bytes && gpu.pipelines === pipelines, 'Batch setup rollback failed')
    return result.ids
  } finally {
    gpu.kernel = kernel
  }
}

async function verifyModel(model, config) {
  const { tokens, forward, prefill } = model
  for (const [ids, chunk] of [[[]], [[1.5]], [[-1]], [[vocab]], [Array(513).fill(0)],
    [[0], 0], [[0], chunkRows+1]]) {
    let rejected = false
    try { await prefill(ids, undefined, chunk) } catch (e) { rejected = /range|length/.test(e.message) }
    check(rejected, 'Invalid prefill accepted')
  }
  const fallbackIds = await verifyFallback(model, config)
  const cases = {}
  for (const [name, ids] of Object.entries({ ...config.prompts, japanese: oracle.japanese.promptIds,
    single: [0], max: [...config.prompts.near, ...config.prompts.short.slice(0, 31)] })) {
    const reference = [], predictions = []
    let logits
    for (let i = 0; i < ids.length; i++) logits = await forward(ids[i], i, i === ids.length-1)
    for (let i = 0; i < Math.min(16, 512 - ids.length); i++) {
      if (i) logits = await forward(predictions[i-1], ids.length+i-1, true)
      reference.push(logits)
      predictions.push(greedy(logits))
      if (tokens.eos.has(predictions.at(-1))) break
    }
    if (name === 'short') {
      decisions(predictions, oracle.q4_0)
      check(predictions.length === 16 && !tokens.eos.has(predictions.at(-1)), 'Expected 16 new IDs')
    }
    if (name === 'japanese') {
      decisions(predictions, oracle.japanese)
      check(tokens.eos.has(predictions.at(-1)), 'Expected EOS')
    }
    const errors = {}
    for (const size of [13, chunkRows]) {
      let max = 0
      const first = await prefill(ids, undefined, size)
      for (let i = 0; i < predictions.length; i++) {
        const actual = i ? await forward(predictions[i-1], ids.length+i-1, true) : first
        check(actual.length === vocab && greedy(actual) === predictions[i], name + ' greedy mismatch')
        // Same f32 reduction tree. Allow the operator tolerance for contraction
        // and transcendentals, with an absolute floor for near-zero logits.
        for (let j = 0; j < vocab; j++) {
          const ref = reference[i][j], delta = Math.abs(actual[j] - ref)
          if (!(delta <= 2e-4 * (1 + Math.abs(ref)))) throw Error(`${name} logit [${i},${j}] error ${delta}`)
          max = Math.max(max, delta)
        }
      }
      errors[size] = max
    }
    cases[name] = { promptTokens: ids.length, predictions, maxAbsoluteError: errors }
  }
  check(String(fallbackIds) === String(cases.long.predictions), 'Fallback decode mismatch')
  for (const [name, steps] of [['long', oracle.repeatedTags.steps], ['near', oracle.nearSteps]]) {
    const ids = config.prompts[name]
    const auto = cases[name].auto = await trial(model, config, name, 'auto')
    check(String(auto.ids) === String(cases[name].predictions), name + ' automatic decode mismatch')
    // Feed the reference IDs even after low-margin differences so every
    // high-margin decision is checked at the exact llama.cpp prefix.
    let logits = await prefill(ids)
    for (const [i, [id, margin]] of steps.entries()) {
      if (i) logits = await forward(steps[i-1][0], ids.length+i-1, true)
      const predicted = greedy(logits)
      if (margin > 1) check(predicted === id, name + ' oracle mismatch at ' + i)
    }
  }
  const stopMs = await stop(model, 'auto')
  const fresh = cases.short.auto = await trial(model, config, 'short', 'auto')
  check(String(fresh.ids) === String(cases.short.predictions), 'Fresh prompt mismatch')
  const japanese = await generate(model, { ...settings, prompt: oracle.japanese.prompt, prefill: 'batch' }, () => {})
  check(japanese.reason === 'eos' && String(japanese.ids) === String(cases.japanese.predictions.slice(0,-1)),
    'EOS generation mismatch')
  return { config, stopMs, fallbackIds, cases, summary: Object.fromEntries(Object.entries(cases)
    .map(([name, entry]) => [name, entry.maxAbsoluteError])) }
}

export async function run(api, read, verify, layout) {
  select(layout)
  let model, config
  async function open() {
    const start = performance.now()
    let setup
    model = await load(api, read, message => {
      if (message === 'Compiling WebGPU kernels') setup = performance.now()
    }, { expectedVariant: 'q4_0' })
    await model.gpu.device.queue.onSubmittedWorkDone()
    const end = performance.now()
    const { adapter, sha256, weightBytes, weightLayout, context, gpuBufferBytes } = model.info
    check(weightLayout === layout, 'Wrong weight layout')
    check(adapter.fallback === false && !/swiftshader|llvmpipe|software/i.test(JSON.stringify(adapter)),
      'Hardware required')
    const ids = Object.fromEntries(Object.entries(prompts).map(([k, p]) => [k, model.tokens.encode(p)]))
    check(String(ids.short) === String(oracle.q4_0.promptIds) &&
      String(ids.long) === String(oracle.repeatedTags.promptIds) && ids.near.length === 480, 'Prompt mismatch')
    const current = { adapter, sha256, weightBytes, weightLayout, context, prompts: ids, settings, continuation, chunkRows }
    config ??= current
    check(JSON.stringify(config) === JSON.stringify(current), 'Configuration changed')
    return { loadMs: end - start, setupMs: end - setup, gpuBufferBytes }
  }
  try {
    const initial = await open()
    if (verify) return await verifyModel(model, config)
    return await measure(config, initial, () => model, open)
  } finally {
    model?.gpu.close()
  }
}

async function trial(model, config, name, prefill, fixed = false) {
  const promptIds = config.prompts[name]
  const n = promptIds.length
  const target = fixed ? {
    ...model, tokens: { ...model.tokens, eos: new Set() },
    forward: (id, pos, predict) => model.forward(pos < n ? id : continuation[pos - n], pos, predict),
  } : model
  let text = ''
  const start = performance.now()
  const result = await generate(target, { ...settings, prompt: prompts[name], prefill }, s => { text += s })
  const totalMs = performance.now() - start
  const { ids, reason, generated, tokenizationMs, prefillMs, prefillDispatches, prefillSubmissions,
    ttftMs, decodeTokensPerSecond, dispatches, submissions, gpuBufferBytes } = result
  const expected = prefill === 'auto' ? (n >= 225 ? 'batch' : 'serial') : prefill
  check(String(result.promptIds) === String(promptIds) && expected === result.prefill, 'Wrong input or path')
  if (name === 'short') decisions(ids, oracle.q4_0)
  if (result.prefill === 'batch') {
    const chunks = Math.ceil(n / chunkRows)
    check(prefillSubmissions === chunks && dispatches['matmul.q4_0'] === chunks * 24 * 7 &&
      dispatches['gather.q4_0'] === chunks * 5, 'Unexpected batch graph')
  } else check(prefillSubmissions === n && !dispatches['matmul.q4_0'], 'Unexpected serial graph')
  return { promptTokens: n, prefill: result.prefill, ids, text, reason, generated, tokenizationMs, prefillMs, prefillDispatches,
    prefillSubmissions, promptTokensPerSecond: n * 1000 / prefillMs, ttftMs, decodeTokensPerSecond,
    // Direct oracle calls after a trial keep incrementing the live counters.
    dispatches: { ...dispatches }, submissions, gpuBufferBytes, totalMs }
}

function summarize(pairs) {
  function stats(path, key) {
    const values = pairs.map(p => p[path][key]).sort((a, b) => a - b)
    check(values.every(v => Number.isFinite(v) && v > 0), 'Invalid timing ' + key)
    return { min: values[0], median: values[3], max: values[6] }
  }
  const summary = {}
  for (const key of ['ttftMs', 'prefillMs', 'promptTokensPerSecond', 'decodeTokensPerSecond']) {
    const serial = stats('serial', key), batch = stats('batch', key)
    const wins = pairs.filter(p => key.endsWith('Ms') ? p.batch[key] < p.serial[key] :
      p.batch[key] > p.serial[key]).length
    summary[key] = { serial, batch, wins, ratio: batch.median / serial.median }
  }
  return summary
}

async function measure(config, initial, current, open) {
  const firstUse = {}, cases = {}, summary = {}
  let load = initial
  for (const name of Object.keys(prompts)) {
    firstUse[name] = {}
    for (const mode of ['serial', 'batch']) {
      if (!load) {
        current().gpu.close()
        load = await open()
      }
      const model = current()
      const generation = await trial(model, config, name, mode)
      firstUse[name][mode] = { ...load, generation, batchSetupMs: model.gpu.batchSetupMs ?? 0,
        peakBytes: model.gpu.bytes, addedBytes: model.gpu.bytes - load.gpuBufferBytes }
      load = null
    }
  }
  const model = current()
  for (const name of Object.keys(prompts)) {
    console.log('Measuring ' + name)
    async function collect(fixed) {
      const pairs = []
      let warmup
      for (let i = 0; i <= 7; i++) {
        const order = i % 2 ? ['serial', 'batch'] : ['batch', 'serial']
        const pair = { order }
        for (const mode of order) pair[mode] = await trial(model, config, name, mode, fixed)
        if (i) pairs.push(pair)
        else warmup = pair
      }
      return { warmup, pairs }
    }
    const greedy = await collect(false)
    const data = cases[name] = { greedy }
    const mismatch = [greedy.warmup, ...greedy.pairs].some(({ serial, batch }) =>
      serial.generated !== 16 || batch.generated !== 16 || String(serial.ids) !== String(batch.ids))
    if (mismatch) {
      data.reason = 'Early EOS or divergent greedy IDs, replaying the counting continuation'
      data.fixed = await collect(true)
    }
    summary[name] = summarize((data.fixed ?? greedy).pairs)
  }
  const stopMs = {}
  for (const mode of ['serial', 'batch']) stopMs[mode] = await stop(model, mode)
  return { config, firstUse, cases, stopMs, summary }
}
