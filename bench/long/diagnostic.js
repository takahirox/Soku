import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { checkpoints } from '../../src/artifacts.js'
import { observation, validateBackend } from './checks.js'
import { schedule } from './schedule.js'
import mlc from './mlc.json' with { type: 'json' }

function verifySession(trace, runs) {
  const { variant, context, revision, system } = runs[0]
  const { size, files } = checkpoints[variant]
  const paired = trace.command[4] === 'paired'
  const args = paired ? ['paired', 'diagnostic'] : ['dawn,chrome']
  assert.deepEqual(trace.command, ['bench:long', '--', size, String(context), ...args])
  if (paired) assert.equal(trace.excluded, true)
  const expected = paired ? schedule(size, context) : [{ engine: 'dawn' }, { engine: 'chrome' }]
  assert.equal(runs.length, expected.length)
  // Check against the independent llama.cpp tokenization, even if all
  // engines happen to agree on the same wrong prompt or output budget.
  const path = new URL('../../docs/evidence/long/3edb661/tokens-' + size + '.json', import.meta.url)
  const oracle = JSON.parse(readFileSync(path))
  assert.equal(oracle.system.oracle, 'bb4caa754')
  assert.equal(oracle.result.matched, 8)
  assert.ok([512, 4096, 8192].includes(context))
  const inputs = oracle.inputs.filter(({ length, budget }) =>
    context === 8192 ? [42, 7936].includes(length) : length + budget <= context)

  const times = trace.samples.map(([utc]) => Date.parse(utc))
  for (const [i, [, runner, other]] of trace.samples.entries()) {
    assert.ok([runner, other].every(ms => Number.isFinite(ms) && ms >= 0))
    if (i) assert.ok(times[i] > times[i - 1] && times[i] - times[i - 1] < 4000, 'Gap in GPU trace')
  }
  assert.equal(system.chip, 'Apple M4 Max')
  assert.equal(system.memory, '68719476736')
  assert.match(system.power, /AC Power/)
  assert.match(revision, /^[0-9a-f]{40}$/)
  const pins = list => list.map(({ name, bytes, sha256 }) => ({ name, bytes, sha256 }))
  const chrome = runs.find(r => r.engine === 'chrome').system.chrome
  assert.ok(chrome)
  let end = times[2]
  for (const [i, run] of runs.entries()) {
    for (const key of ['slot', 'engine', 'block']) assert.equal(run[key], expected[i][key])
    assert.equal(run.mode, paired ? 'diagnostic' : 'benchmark')
    assert.equal(run.variant, variant)
    assert.equal(run.context, context)
    assert.equal(run.revision, revision)
    assert.deepEqual(run.inputs, inputs)
    for (const key of ['chip', 'memory', 'os', 'node', 'dawn', 'power']) assert.equal(run.system[key], system[key])
    if (run.engine !== 'dawn') assert.equal(run.system.chrome, chrome)
    assert.deepEqual(pins(run.verified), pins(files))
    const start = Date.parse(run.date)
    assert.ok(start >= end && start < Date.parse(run.completedAt), 'Overlapping or incomplete load')
    end = Date.parse(run.completedAt)
    assert.ok(end <= times.at(-1), 'Incomplete GPU trace')
    assert.ok(run.system.thermal && run.thermalEnd)
    assert.ok(!run.error, run.error)
  }
  return { paired, inputs, size }
}

function measurements(run, inputs, outputs, plans) {
  const { engine, context, variant, result, block } = run
  const competitor = ['wllama', 'webllm'].includes(engine)
  if (competitor) assert.equal(result.length, 1)
  const entry = competitor ? result[0] : { ...result, name: engine }
  assert.equal(entry.name, engine)
  assert.ok(!entry.error, entry.error)
  validateBackend(entry, variant, context)
  const { info } = entry
  if (engine === 'wllama') {
    assert.equal(run.versions['@wllama/wllama'], '4.1.0')
    assert.equal(info.n_layer, variant === '7b' ? 28 : 48)
    assert.equal(info.n_batch, 512)
    assert.equal(info.settings.n_ctx, context)
    const { n_parallel, flash_attn, cache_type_k, cache_type_v, warmup } = info.settings
    assert.deepEqual([n_parallel, flash_attn, cache_type_k, cache_type_v, warmup], [1, false, 'f16', 'f16', false])
  } else if (engine === 'webllm') {
    assert.equal(run.versions['@mlc-ai/web-llm'], '0.2.89')
    assert.equal(entry.profile, 'temporary disk')
    assert.equal(info.temperature, 0)
    assert.equal(info.repetition_penalty, 1)
    assert.equal(info.top_p, 0.00001)
    assert.equal(info.cacheBackend, 'opfs')
    for (const [key, hash] of Object.entries(mlc.hashes)) assert.equal(run.artifacts[key].sha256, hash)
  } else {
    assert.deepEqual(result.timers.map(t => t.length), inputs.map(t => t.length))
    for (const t of result.timers) {
      assert.ok(t.slabs.every(ms => ms > 0))
      assert.equal(t.ms, t.slabs.reduce((sum, ms) => sum + ms, 0))
    }
  }
  const trials = competitor ? entry.observations.map(t => observation(engine, t)) : result.trials
  const order = [inputs[0]]
  if (block !== 2) order.push(...inputs)
  if (block !== 1) order.push(...inputs.toReversed())
  assert.equal(trials.length, order.length)
  const warm = new Map(inputs.map(i => [i.length, []]))
  for (const [i, t] of trials.entries()) {
    const { length, sha256, budget } = order[i]
    if (competitor) {
      assert.equal(t.sequence, i)
      assert.equal(t.warmup, i === 0)
      assert.equal(Number(t.workload), length)
      assert.equal(t.promptHash, sha256)
      assert.equal(t.usage.prompt_tokens, length)
      assert.equal(t.usage.completion_tokens, budget)
    } else {
      assert.equal(t.round, i === 0 ? 0 : block ?? Math.ceil(i / inputs.length))
      assert.equal(t.promptTokens, length)
      if (block) assert.equal(createHash('sha256').update(JSON.stringify(t.promptIds)).digest('hex'), sha256)
      assert.equal(t.generated, budget)
      assert.equal(t.budget, budget)
      assert.ok(t.batchPlan && !t.batchFallback && t.gpuBufferBytes > 0)
      const plan = [t.batchPlan, t.gpuBufferBytes, result.q6Lanes]
      if (!plans.has(engine)) plans.set(engine, plan)
      assert.deepEqual(plan, plans.get(engine))
    }
    assert.ok(t.submissions > 0 && t.text.trim() && !t.text.includes('\ufffd'))
    assert.equal(t.reason, 'length')
    assert.equal(t.ids.length, budget)
    assert.ok(t.ids.every(id => Number.isInteger(id) && id >= 0 && id < 152064))
    if (engine !== 'wllama') assert.ok(t.ttftMs <= t.totalMs)
    const key = (competitor ? engine : 'soku') + length
    if (!outputs.has(key)) outputs.set(key, t.ids)
    assert.deepEqual(t.ids, outputs.get(key), 'Unstable generation for ' + key)
    if (i) warm.get(length).push(t)
  }
  const load = competitor ? entry.loadMs : info.loadMs
  const measured = load + trials.reduce((sum, t) => sum + t.totalMs, 0)
  assert.ok(measured <= Date.parse(run.completedAt) - Date.parse(run.date) + 1, 'Truncated load interval')
  return { warm, timers: result.timers, first: trials[0], load,
    verify: info.verifyMs?.reduce((sum, ms) => sum + ms, 0), upload: info.upload?.uploadMs, setup: info.setupMs }
}

function values(numbers) {
  assert.ok(numbers.length && numbers.every(x => Number.isFinite(x) && x > 0))
  return numbers.map(x => x.toFixed(1)).join(' / ')
}

const row = cells => '| ' + cells.join(' | ') + ' |'
const clear = reading => reading.includes('No thermal warning') && reading.includes('No performance warning')

function conditions(trace, run) {
  // Include both boundary intervals. Adjacent slots can share a sample.
  const samples = trace.samples.filter(([utc], i) => i && Date.parse(utc) > Date.parse(run.date) &&
    Date.parse(trace.samples[i - 1][0]) < Date.parse(run.completedAt))
  const outside = samples.map(s => s[2])
  const { trials, host } = run.result
  const bytes = trials ? trials[0].gpuBufferBytes :
    run.result[0].devices.reduce((sum, d) => sum + d.requestedBytes, 0)
  const status = [run.system.thermal, run.thermalEnd].map(s => clear(s) ? 'clear' : 'check raw')
  return row([run.block ?? '—', run.slot ?? run.engine, run.date.slice(11, 19),
    outside.filter(ms => ms > 150).length + '/' + outside.length,
    (outside.reduce((sum, ms) => sum + ms, 0) / outside.length).toFixed(1),
    status.join(' / '), bytes, host?.maxSample ?? '—'])
}

export function diagnostic(trace, records) {
  const runs = records.toSorted((a, b) => Date.parse(a.date) - Date.parse(b.date))
  const { paired, inputs, size } = verifySession(trace, runs)
  const { context, revision } = runs[0]
  const outside = trace.samples.map(s => s[2])
  const warnings = runs.flatMap(r => [r.system.thermal, r.thermalEnd])
    .filter(s => !clear(s))
  const groups = new Map(), outputs = new Map(), plans = new Map()
  for (const run of runs) {
    const slot = run.slot ?? run.engine
    if (!groups.has(slot)) groups.set(slot, [])
    groups.get(slot).push(measurements(run, inputs, outputs, plans))
  }

  const cold = ['| Engine | Load ms | Verify ms | Upload ms | Setup ms | First TTFT ms | First total ms |',
    '|---|---:|---:|---:|---:|---:|---:|']
  const warm = ['| Engine | Input | Output | TTFT ms | GPU prefill ms | GPU IDs/s | Decode IDs/s | Total ms |',
    '|---|---:|---:|---:|---:|---:|---:|---:|']
  for (const [slot, loads] of groups) {
    const soku = loads[0].timers !== undefined
    const name = slot === 'control' ? 'chrome control' : slot
    const phases = ['verify', 'upload', 'setup'].map(k => soku ? values(loads.map(l => l[k])) : '—')
    const ttft = trials => slot === 'wllama' ? '—' : values(trials.map(t => t.ttftMs))
    cold.push(row([name, values(loads.map(l => l.load)), ...phases, ttft(loads.map(l => l.first)),
      values(loads.map(l => l.first.totalMs))]))
    for (const { length, budget } of inputs) {
      const trials = loads.flatMap(l => l.warm.get(length))
      assert.equal(trials.length, 2)
      const gpu = soku && loads.map(l => l.timers.find(t => t.length === length).ms)
      warm.push(row([name, length, budget, ttft(trials), gpu ? values(gpu) : '—',
        gpu ? values(gpu.map(ms => length * 1000 / ms)) : '—',
        values(trials.map(t => t.decodeTokensPerSecond)), values(trials.map(t => t.totalMs))]))
    }
  }
  return [
    `## ${size}B at ${context} capacity — diagnostic under contention`, '',
    `Excluded from qualified comparisons. Measured at \`${revision}\`.`,
    `Outside GPU time was ${Math.min(...outside)}–${Math.max(...outside)} ms per interval, with ${outside.filter(x => x > 150).length}/${outside.length} above 150 ms.`,
    `Thermal or performance warnings or unclear readings occurred at ${warnings.length}/${runs.length * 2} endpoints.`, '',
    paired ? 'Values show block 1 / block 2 with fresh loads. The control repeats Chrome independently.' :
      'Historical single loads. Warm pairs show forward / reverse requests. Prompt IDs were checked at runtime only.',
    '', '### Serial load order and conditions', '',
    '| Block | Slot | Start UTC | Above 150 ms | Mean outside ms | Thermal start / end | Requested GPU bytes | Host sample bytes |',
    '|---:|---|---|---:|---:|---|---:|---:|', ...runs.map(run => conditions(trace, run)),
    '', '### Local load and first request (42 + 17)', '', ...cold, '', '### Warm requests', '', ...warm,
  ].join('\n')
}
