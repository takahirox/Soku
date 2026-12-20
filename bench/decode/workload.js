import { generate, load, sampler } from '../../src/model.js'
import { vocab } from '../../src/gguf.js'
import { connect } from '../../src/gpu.js'
import { chunkRows } from '../../src/qwen.js'
import { select } from '../prefill/prepare.js'
import oracle from '../../tests/oracle.json' with { type: 'json' }
import { check, selection } from './selection.js'

const settings = { temperature: 0, seed: 42, maxNewTokens: 17 }
const fixtures = { short: oracle.q4_0, long: oracle.repeatedTags, japanese: oracle.japanese }
const continuation = oracle.q4_0.steps.map(([id]) => id)
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b)

export async function tail(api, verify) {
  const gpu = await connect(api)
  try {
    if (!verify) hardware(gpu.info)
    return { adapter: gpu.info, result: await selection(gpu, verify) }
  } finally { gpu.close() }
}

function hardware(adapter) {
  check(adapter.fallback === false && !/swiftshader|llvmpipe|software/i.test(JSON.stringify(adapter)),
    'Hardware WebGPU required')
}

async function trial(model, name, mode, prefill, { temperature = 0, fixed = false, fallback = false } = {}) {
  const { prompt, promptIds } = fixtures[name]
  const n = promptIds.length
  const target = fixed ? {
    ...model, tokens: { ...model.tokens, eos: new Set() },
    forward: (id, pos, ...args) => model.forward(pos < n ? id : continuation[pos - n], pos, ...args),
  } : model
  const trace = model.gpu.trace = { copies: [], maps: [] }
  let text = ''
  const streamed = []
  const start = performance.now()
  const options = { ...settings, prompt, prefill, temperature }
  if (mode !== 'default') options.selection = mode
  const result = await generate(target, options,
    (s, id) => {
      text += s
      if (id != null) streamed.push(id)
    })
  const totalMs = performance.now() - start
  model.gpu.trace = undefined
  const { ids, reason, ttftMs, decodeTokensPerSecond, submissions, prefillSubmissions,
    gpuBufferBytes, dispatches } = result
  const predictions = ids.length + Number(reason === 'eos')
  const gpu = mode !== 'cpu' && !temperature && !fallback
  const bytes = gpu ? 8 : vocab * 4
  check(result.prefill === prefill && same(result.promptIds, promptIds) && same(ids, streamed),
    'Prompt, prefill or streaming mismatch')
  check(prefillSubmissions === (prefill === 'batch' ? Math.ceil(n / chunkRows) : n) &&
    submissions === prefillSubmissions + predictions - 1, 'Submission count mismatch')
  check(trace.maps.length === predictions && same(trace.maps, trace.copies) &&
    trace.maps.every(size => size === bytes), 'Unexpected readback ' + JSON.stringify(trace))
  for (const key of ['greedy.tiles', 'greedy.final'])
    check((dispatches[key] ?? 0) === (gpu ? predictions : 0), 'Unexpected dispatch ' + key)
  return { ids, reason, text, prefill, prefillDispatches: result.prefillDispatches, predictions, ...trace,
    submissions, prefillSubmissions, gpuBufferBytes, ttftMs, decodeTokensPerSecond, totalMs }
}

function match(a, b) {
  check(same(a.ids, b.ids) && a.text === b.text && a.reason === b.reason, 'Sequence or stream mismatch')
}

// Always supply llama.cpp's prefix, even if a low-margin decision differs.
async function reference(model, fixture, prefill, inspect) {
  const { promptIds, steps } = fixture
  const cpu = sampler(0, 42)
  const runs = []
  const selector = await model.greedy()
  check(selector, 'Selector unavailable for reference replay')
  for (const output of [undefined, selector]) {
    const ids = []
    let value
    if (prefill === 'batch') value = await model.prefill(promptIds, undefined, chunkRows, output)
    else for (const [i, id] of promptIds.entries())
      value = await model.forward(id, i, i === promptIds.length - 1, output)
    for (const [i, [id, margin]] of steps.entries()) {
      if (i) value = await model.forward(steps[i-1][0], promptIds.length + i - 1, true, output)
      if (!output) check(value instanceof Float32Array && value.length === vocab, 'Raw logits missing')
      if (!output) inspect?.(value, i)
      const predicted = output ? value : cpu(value)
      if (margin > 1) check(predicted === id, 'Oracle mismatch at ' + i)
      ids.push(predicted)
    }
    runs.push(ids)
  }
  check(same(...runs), 'Reference prefix mismatch')
  return runs[0]
}

async function verifyModel(model) {
  const { gpu, info } = model
  const q4 = info.variant === 'q4_0'
  const { kernel, bytes, pipelines } = gpu
  gpu.kernel = function (name, ...args) {
    if (name === 'greedy.final') throw Error('Injected setup failure')
    return kernel.call(this, name, ...args)
  }
  const fallback = await trial(model, 'short', 'default', 'serial', { fallback: true })
  gpu.kernel = kernel
  check(bytes === gpu.bytes && pipelines === gpu.pipelines, 'Setup rollback failed')
  const cases = {}
  for (const prefill of q4 ? ['serial', 'batch'] : ['serial']) {
    const runs = cases[prefill] = {}
    for (const name of ['short', 'long', 'japanese']) {
      const cpu = await trial(model, name, 'cpu', prefill)
      const implicit = await trial(model, name, 'default', prefill)
      const candidate = await trial(model, name, 'gpu', prefill)
      match(cpu, implicit)
      match(cpu, candidate)
      if (name === 'short') {
        match(cpu, fallback)
        check(cpu.reason === 'length' && cpu.ids.length === settings.maxNewTokens && cpu.text.includes('1, 2'),
          'Expected English counting stream')
      }
      if (name === 'japanese') {
        check(/[\p{Script=Han}\p{Script=Hiragana}]/u.test(cpu.text), 'Expected Japanese stream')
        check(cpu.reason === 'eos', 'Expected Japanese EOS')
      }
      const fixture = q4 ? fixtures[name] : name === 'short' ? oracle.fp16 : null
      runs[name] = { cpu, default: implicit, gpu: candidate,
        referenceIds: fixture && await reference(model, fixture, prefill) }
    }
    const stochastic = {}
    for (const mode of ['cpu', 'default', 'gpu'])
      stochastic[mode] = await trial(model, 'short', mode, prefill, { temperature: 0.8 })
    match(stochastic.cpu, stochastic.default)
    match(stochastic.cpu, stochastic.gpu)
    runs.stochastic = stochastic

    // Cancel while the first decode prediction is being submitted.
    const controller = new AbortController()
    const submit = gpu.submit
    gpu.submit = function (encoder) {
      submit.call(this, encoder)
      if (this.dispatches['greedy.final'] === 2) controller.abort()
    }
    try {
      const result = await generate(model, { ...settings, prompt: fixtures.short.prompt, prefill },
        () => {}, controller.signal)
      check(result.reason === 'stopped' && result.generated === 1, 'Cancellation failed')
      runs.stoppedIds = result.ids
    } finally { gpu.submit = submit }
    runs.reset = await trial(model, 'short', 'default', prefill)
    match(runs.short.cpu, runs.reset)
  }
  return { fallback, cases }
}

function summarize(pairs) {
  const summary = {}
  for (const metric of ['decodeTokensPerSecond', 'ttftMs', 'totalMs']) {
    function stats(mode) {
      const values = pairs.map(p => p[mode][metric]).sort((a, b) => a - b)
      check(values.every(v => Number.isFinite(v) && v > 0), 'Invalid metric ' + metric)
      return { min: values[0], median: values[3], max: values[6] }
    }
    const cpu = stats('cpu'), gpu = stats('gpu')
    const wins = pairs.filter(p => metric.endsWith('Ms') ? p.gpu[metric] < p.cpu[metric] :
      p.gpu[metric] > p.cpu[metric]).length
    summary[metric] = { cpu, gpu, wins, ratio: gpu.median / cpu.median }
  }
  return summary
}

async function measure(model) {
  const cases = {}
  for (const [name, prefill] of [['short', 'serial'], ['long', 'batch']]) {
    async function collect(fixed) {
      const pairs = []
      let warmup
      for (let i = 0; i <= 7; i++) {
        const order = i % 2 ? ['cpu', 'gpu'] : ['gpu', 'cpu']
        const pair = { order }
        for (const mode of order) pair[mode] = await trial(model, name, mode, prefill, { fixed })
        match(pair.cpu, pair.gpu)
        if (i) {
          match(pair.cpu, warmup.cpu)
          pairs.push(pair)
        } else warmup = pair
      }
      return { warmup, pairs, summary: warmup.cpu.ids.length > 1 && summarize(pairs) }
    }
    const greedy = await collect(false)
    cases[name] = { greedy }
    if (greedy.warmup.cpu.reason === 'eos') cases[name].fixed = await collect(true)
  }
  return cases
}

export async function run(api, read, verify, variant, layout) {
  select(layout)
  const start = performance.now()
  let setup
  const model = await load(api, read, message => {
    if (message === 'Compiling WebGPU kernels') setup = performance.now()
  }, { expectedVariant: variant })
  const { gpu, info } = model
  try {
    await gpu.device.queue.onSubmittedWorkDone()
    const end = performance.now()
    check(info.weightLayout === layout, 'Layout mismatch')
    const config = { ...info, settings, oracle: oracle.revision, chunkRows, continuation,
      prompts: Object.fromEntries(Object.entries(fixtures).map(([key, f]) => [key, f.promptIds])) }
    if (verify) return { config, ...await verifyModel(model) }
    hardware(info.adapter)
    const firstCPU = await trial(model, 'short', 'cpu', 'serial')
    const before = performance.now()
    check(await model.greedy(), 'Selector setup failed')
    const selectionSetupMs = performance.now() - before
    const firstGPU = await trial(model, 'short', 'gpu', 'serial')
    match(firstCPU, firstGPU)
    const cases = await measure(model)
    return { config, loadThroughQueueMs: end - start, setupMs: end - setup, selectionSetupMs,
      batchSetupMs: gpu.batchSetupMs, firstCPU, firstGPU, cases }
  } finally { gpu.close() }
}

export { hardware, trial, reference, fixtures, settings, continuation }
