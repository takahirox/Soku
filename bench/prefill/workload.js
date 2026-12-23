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
const settings = { temperature: 0, seed: 42, maxNewTokens: 16 }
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

async function stop(model, prefill, prompt = prompts.near) {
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
    const result = await generate(model, { prompt, prefill, ...settings },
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
  await trial(model, fixture(model.tokens, 32), 'serial')
  const { gpu } = model
  const { kernel, bytes, pipelines } = gpu
  gpu.kernel = function (label, ...args) {
    if (label === 'gather.q4_0') throw Error('injected gather failure')
    return kernel.call(this, label, ...args)
  }
  try {
    const result = await generate(model, { ...settings, prompt: prompts.short }, () => {})
    check(result.prefill === 'serial' && result.prefillFallback?.includes('injected gather failure') &&
      result.prefillSubmissions === config.prompts.short.length && !result.dispatches['matmul.q4_0'] &&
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
    single: [0], boundary: fixture(tokens, 32).ids,
    max: [...config.prompts.near, ...config.prompts.short.slice(0, 31)] })) {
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
    for (const size of [13, 32, chunkRows]) {
      let max = 0
      const first = await prefill(ids, undefined, size)
      for (let i = 0; i < predictions.length; i++) {
        const actual = i ? await forward(predictions[i-1], ids.length+i-1, true) : first
        check(actual.length === vocab && greedy(actual) === predictions[i], name + ' greedy mismatch')
        // Allow the existing operator tolerance for FP32 reduction order, contraction
        // and transcendentals, with an absolute floor for near-zero logits.
        for (let j = 0; j < vocab; j++) {
          const ref = reference[i][j], delta = Math.abs(actual[j] - ref)
          if (!Number.isFinite(ref) || !(delta <= 2e-4 * (1 + Math.abs(ref))))
            throw Error(`${name} logit [${i},${j}] error ${delta}`)
          max = Math.max(max, delta)
        }
      }
      errors[size] = max
    }
    cases[name] = { promptTokens: ids.length, predictions, maxAbsoluteError: errors }
  }
  check(String(fallbackIds) === String(cases.short.predictions), 'Fallback decode mismatch')
  for (const [name, steps] of [['short', oracle.q4_0.steps], ['long', oracle.repeatedTags.steps],
    ['near', oracle.nearSteps]]) {
    const ids = config.prompts[name]
    const auto = cases[name].auto = await trial(model, fixture(model.tokens, ids.length))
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
  for (const n of [15, 16, 32]) {
    const input = fixture(tokens, n)
    const serial = await trial(model, input, 'serial')
    const auto = await trial(model, input)
    check(String(serial.ids) === String(auto.ids), 'Boundary mismatch at ' + n)
    cases[n] = { serial, auto }
  }
  const stopMs = await stop(model, 'auto')
  const fresh = cases.short.reset = await trial(model, fixture(model.tokens, 42))
  check(String(fresh.ids) === String(cases.short.predictions), 'Fresh prompt mismatch')
  const japanese = await generate(model, { ...settings, prompt: oracle.japanese.prompt, prefill: 'batch' }, () => {})
  check(japanese.reason === 'eos' && String(japanese.ids) === String(cases.japanese.predictions.slice(0,-1)),
    'EOS generation mismatch')
  return { config, stopMs, fallbackIds, cases, summary: Object.fromEntries(Object.entries(cases)
    .map(([name, entry]) => [name, entry.maxAbsoluteError ?? entry.auto.prefill])) }
}

export async function run(api, read, verify, layout, profile) {
  select(layout)
  let model, config
  async function open() {
    const start = performance.now()
    let setup
    model = await load(api, read, message => {
      if (message === 'Compiling WebGPU kernels') setup = performance.now()
    }, { expectedVariant: 'q4_0', prefillPlan: { tile: 16, capacity: 64 } })
    await model.gpu.device.queue.onSubmittedWorkDone()
    const end = performance.now()
    const { adapter, sha256, weightBytes, weightLayout, context, gpuBufferBytes } = model.info
    check(weightLayout === layout, 'Wrong weight layout')
    check(adapter.fallback === false && !/swiftshader|llvmpipe|software/i.test(JSON.stringify(adapter)),
      'Hardware required')
    const ids = Object.fromEntries(Object.entries(prompts).map(([k, p]) => [k, model.tokens.encode(p)]))
    check(String(ids.short) === String(oracle.q4_0.promptIds) &&
      String(ids.long) === String(oracle.repeatedTags.promptIds) && ids.near.length === 480, 'Prompt mismatch')
    const current = { adapter, sha256, weightBytes, weightLayout, context, prompts: ids, settings, chunkRows }
    config ??= current
    check(JSON.stringify(config) === JSON.stringify(current), 'Configuration changed')
    return { loadMs: end - start, setupMs: end - setup, baseBytes: gpuBufferBytes }
  }
  try {
    const initial = await open()
    if (verify) return await verifyModel(model, config)
    return await measure(config, initial, () => model, open, profile)
  } finally {
    model?.gpu.close()
  }
}

function fixture(tokens, n) {
  // Smaller than any valid chat request. Exercise real IDs for "1,2,3,..."
  // through generate with only the tokenizer replaced in the benchmark.
  if (n < 30) return { raw: true, ids: Array.from({ length: n }, (_, i) => i % 2 ? 11 : 16 + i / 2) }
  const prompt = ({ 30: 'Hello', 32: 'Hello there!', 225: prompts.long, 480: prompts.near })[n]
    ?? 'Hi '.repeat(n - 42) + prompts.short
  const ids = tokens.encode(prompt)
  check(ids.length === n, 'Unexpected formatted length ' + ids.length)
  return { prompt, ids }
}

// Observe synchronous compilation and binding on pipeline cache misses.
// Deferred driver work is still charged to TTFT. Don't fence the timed path.
function observe(gpu) {
  const { kernel, submit } = gpu
  const stats = { pipelines: 0, pipelineMs: 0 }
  gpu.kernel = function (label, code, ...args) {
    if (this.pipelines.has(code)) return kernel.call(this, label, code, ...args)
    const start = performance.now()
    const result = kernel.call(this, label, code, ...args)
    stats.pipelineMs += performance.now() - start
    stats.pipelines++
    return result
  }
  gpu.submit = function (encoder) {
    const start = performance.now()
    submit.call(this, encoder)
    stats.firstSubmitMs = performance.now() - start
    this.submit = submit
  }
  const previous = gpu.batchSetupMs
  return () => {
    Object.assign(gpu, { kernel, submit })
    return { ...stats, batchSetupMs: previous == null ? gpu.batchSetupMs ?? 0 : 0 }
  }
}

const automatic = n => n >= 16 ? 'batch' : 'serial'

async function trial(model, input, mode) {
  const { ids: promptIds, prompt = 'raw' } = input
  const n = promptIds.length
  const target = input.raw ? { ...model, tokens: { ...model.tokens, encode: () => promptIds } } : model
  const finish = observe(model.gpu)
  let text = ''
  const deliveryMs = []
  const start = performance.now()
  const result = await generate(target, { ...settings, prompt, prefill: mode }, (piece, id) => {
    if (id != null) deliveryMs.push(performance.now() - start)
    text += piece
  })
  const totalMs = performance.now() - start
  const stats = finish()
  const { ids, reason, tokenizationMs, prefillMs, prefillDispatches, prefillSubmissions,
    ttftMs, decodeTokensPerSecond, dispatches, submissions, gpuBufferBytes, prefill } = result
  const predictions = ids.length + Number(reason === 'eos')
  const expected = mode ?? automatic(n)
  check(String(result.promptIds) === String(promptIds) && expected === prefill && !result.prefillFallback,
    'Wrong input or path at ' + n)
  if (prompt === prompts.short) decisions(ids, oracle.q4_0)
  const batch = prefill === 'batch'
  const chunks = batch ? Math.ceil(n / chunkRows) : n
  check(prefillSubmissions === chunks && submissions === chunks + predictions - 1 &&
    // Five gathers or one embedding, 24 layer bodies and one norm,
    // five output shards and two selection dispatches at the end.
    prefillDispatches === chunks * (batch ? 5 + 24 * 12 : 1 + 24 * 10) + 8 &&
    (dispatches['matmul.q4_0'] ?? 0) === (batch ? chunks * 24 * 7 : 0) &&
    (dispatches['gather.q4_0'] ?? 0) === (batch ? chunks * 5 : 0) &&
    dispatches['greedy.tiles'] === predictions && dispatches['greedy.final'] === predictions,
    'Unexpected dispatch or submission count at ' + n)
  return { mode: mode ?? 'default', prefill, ids, text, reason, tokenizationMs, prefillMs,
    prefillDispatches, prefillSubmissions, ttftMs, decodeTokensPerSecond, dispatches: { ...dispatches },
    submissions, gpuBufferBytes, totalMs, deliveryMs, ...stats }
}

function summarize(pairs, phase) {
  const summary = {}
  for (const key of ['ttftMs', 'prefillMs', 'decodeTokensPerSecond', 'totalMs', 'batchSetupMs',
    'pipelineMs', 'firstSubmitMs', ...(phase === 'fresh' ? ['loadMs', 'setupMs', 'loadToIdMs', 'endToEndMs'] : [])]) {
    function stats(path) {
      const sorted = pairs.map(p => p[path][phase][key]).sort((a, b) => a - b)
      check(sorted.every(Number.isFinite), 'Invalid timing ' + key)
      return { min: sorted[0], median: sorted[Math.floor(sorted.length / 2)], max: sorted.at(-1) }
    }
    const wins = pairs.filter(p => key.endsWith('Ms') ? p.batch[phase][key] < p.serial[phase][key] :
      p.batch[phase][key] > p.serial[phase][key]).length
    summary[key] = { serial: stats('serial'), batch: stats('batch'), wins }
  }
  return summary
}

async function measure(config, initial, current, open, profile) {
  const cases = {}, summary = {}
  let load = initial
  const lengths = {
    probe: [42, 8, 16, 30, 1, 2, 4],
    repeat: [42, 8, 15, 16, 30, 32, 64, 128],
    prefill: [42, 1, 4, 7, 8, 15, 16, 30, 32, 64, 128, 224, 225, 480],
  }[profile]
  for (const n of lengths) {
    const input = fixture(current().tokens, n)
    const pairs = []
    cases[n] = { input, pairs }
    let reference
    for (let i = 0; i < 7; i++) {
      const order = i % 2 ? ['serial', 'batch'] : ['batch', 'serial']
      const pair = { order }
      for (const path of order) {
        if (!load) {
          current().gpu.close()
          load = await open()
        }
        const model = current()
        const mode = profile !== 'probe' && path === automatic(n) ? undefined : path
        const first = await trial(model, input, mode)
        const warm = await trial(model, input, mode)
        const fresh = { ...load, ...first,
          loadToIdMs: load.loadMs + first.ttftMs, endToEndMs: load.loadMs + first.totalMs }
        for (const result of [fresh, warm]) {
          reference ??= result
          check(result.reason === 'length' && result.ids.length === settings.maxNewTokens &&
            String(result.ids) === String(reference.ids) && result.text === reference.text,
            'Early EOS or divergent output at ' + n)
        }
        check(!warm.pipelines && warm.gpuBufferBytes === first.gpuBufferBytes, 'Unexpected rebuild')
        pair[path] = { fresh, warm }
        load = null
      }
      pairs.push(pair)
    }
    const fresh = summarize(pairs, 'fresh'), warm = summarize(pairs, 'warm')
    summary[n] = { fresh, warm }
    console.log(n + ' IDs, fresh / warm TTFT ms ' + JSON.stringify([fresh.ttftMs, warm.ttftMs]))
  }
  const stopMs = {}
  for (const mode of ['serial', 'batch']) {
    stopMs[mode] = { short: await stop(current(), mode, prompts.short), near: await stop(current(), mode) }
  }
  return { config: { ...config, lengths, profile }, cases, stopMs, summary }
}
