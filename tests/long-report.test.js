import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync, readdirSync } from 'node:fs'
import test from 'node:test'
import { render } from '../bench/long/report.js'
import { checkpoints, sizes, variantFor } from '../src/artifacts.js'

const directory = 'docs/evidence/long/'
const read = name => JSON.parse(readFileSync(directory + name))
const archive = readdirSync(directory).filter(name => name.startsWith('long-')).map(read)
const digest = ids => createHash('sha256').update(JSON.stringify(ids)).digest('hex')

for (const size of sizes) {
  test(size + 'B long-context archive matches across backends and excludes noisy timing', () => {
    const variant = variantFor(size)
    const records = archive.filter(r => r.variant === variant && r.mode === 'benchmark' && r.context === 4096)
    const by = engine => records.find(r => r.engine === engine)
    const trace = read(({ '7': 'retry-7', '1.5': 'control-1.5' }[size] ?? 'quiet-' + size) + '.json')
    const report = render(trace, records)
    assert.match(report, /Excluded by activity/)
    const { inputs } = by('chrome')
    assert.deepEqual(inputs.map(i => i.length), [42, 225, 480, 512, 1024, 2048, 3840])
    const pins = checkpoints[variant].files.map(f => f.sha256)
    for (const { result } of [by('chrome'), by('dawn')]) {
      assert.equal(result.info.context, 4096)
      assert.deepEqual([result.info.sha256].flat(), pins)
      assert.equal(result.info.adapter.fallback, false)
      assert.equal(result.trials.length, 15)
      assert.equal(result.timers.length, 7)
      assert.ok(result.timers.every(t => t.ms > 0))
      for (const t of result.trials) {
        assert.equal(t.generated, t.promptTokens >= 512 ? 128 : 17)
        assert.equal(t.reason, 'length')
        assert.ok(t.submissions && t.batchPlan && t.gpuBufferBytes > 0)
      }
    }
    const sequences = engine => by(engine).result.trials.map(t => [t.promptTokens, t.ids])
    assert.deepEqual(sequences('chrome'), sequences('dawn'))
    if (pins.length < 2) return
    const wllama = by('competitors').result.find(r => r.name === 'wllama')
    assert.equal(wllama.info.n_ctx, 4096)
    assert.equal(wllama.inferenceRequests, 0)
    assert.equal(wllama.observations.length, 15)
    assert.ok(wllama.devices.some(d => d.isFallbackAdapter === false && d.submissions > 0))
    for (const o of wllama.observations) {
      const input = inputs.find(i => i.length === Number(o.workload))
      assert.equal(digest(o.promptIds), input.sha256)
      assert.equal(o.timings.cache_n, 0)
      assert.equal(o.usage.prompt_tokens_details.cached_tokens, 0)
      assert.equal(o.timings.prompt_n, input.length)
      assert.equal(o.ids.length, input.budget)
      assert.equal(o.reason, 'length')
      assert.deepEqual(o.replay.ids, o.ids)
    }
    const tokens = archive.find(r => r.variant === variant && r.engine === 'tokens')
    assert.equal(tokens.system.oracle, 'bb4caa754')
    assert.equal(tokens.result.matched, 8)
    assert.deepEqual(tokens.inputs.slice(0, 7), inputs)
    const checks = archive.filter(r => r.variant === variant && r.mode === 'verify' && ['dawn', 'chrome'].includes(r.engine))
    assert.equal(checks.length, 4)
    for (const { result, error } of checks) {
      assert.equal(error, undefined)
      const { decisions, cached, reset } = result.correctness
      assert.equal(decisions.length, 8)
      assert.ok(decisions.every(d => d.id === d.greedy && d.rms <= 0.5 && d.max <= 3))
      assert.ok(cached.rms <= 0.1 && reset.rms <= 0.1)
    }
    for (const run of checks.filter(r => r.context === 8192))
      assert.deepEqual(run.inputs.at(-1), tokens.inputs.at(-1))
    const long = checks.filter(r => r.context === 8192).map(r => r.result.trials.at(-1))
    assert.equal(long.length, 2)
    assert.equal(long[0].promptTokens, 7936)
    assert.equal(long[0].generated, 128)
    assert.deepEqual(long[0].ids, long[1].ids)
  })
}

test('temporary profile completed both 7B hardware comparisons at the requested budgets', () => {
  const run = read('profile/long-7-4096-competitors-2026-12-29T01-25-16.577Z.json')
  const trace = read('profile/profile-trials-7.json')
  assert.match(render(trace, [run]), /Excluded by activity/)
  assert.deepEqual(run.result.map(r => r.name), ['wllama', 'webllm'])
  for (const { info, devices, inferenceRequests, observations, name } of run.result) {
    assert.equal(info.n_ctx ?? info.context_window_size, 4096)
    assert.ok(devices.some(d => d.isFallbackAdapter === false && d.submissions > 0))
    assert.equal(inferenceRequests, 0)
    assert.equal(observations.length, 15)
    for (const o of observations) {
      const input = run.inputs.find(i => i.length === Number(o.workload))
      assert.equal(digest(o.promptIds), input.sha256)
      assert.equal(o.ids.length, input.budget)
      assert.equal(o.reason, 'length')
      assert.ok(o.submissions > 0)
      assert.deepEqual(name === 'wllama' ? o.replay.ids : o.streamed, o.ids)
    }
  }
})

test('the quiet prefix of the archived 3B Dawn session cannot qualify its timings', () => {
  const run = archive.find(r => r.variant === '3b' && r.engine === 'dawn' && r.mode === 'benchmark')
  const trace = read('quiet-3.json')
  trace.samples = trace.samples.slice(0, 23)
  const begin = Date.parse(run.date)
  assert.equal(Date.parse(trace.samples.at(-1)[0]) - begin, 488)
  // Neither a legacy record nor even the earliest possible completion
  // (load alone) fits inside this truncated trace.
  const loadEnd = new Date(begin + run.result.info.loadMs).toISOString()
  for (const record of [run, { ...run, completedAt: loadEnd }]) {
    const report = render(trace, [record])
    assert.match(report, /Excluded by activity/)
    assert.doesNotMatch(report, /Load and first request|3854\.8/)
  }
})

test('a qualifying timing report separates first use and rejects mismatched repeats', () => {
  const trace = { command: ['bench:long', '--', '7', '4096', 'chrome'],
    samples: [0, 1, 2, 3, 4, 5].map(i => [new Date(i * 2000).toISOString(), 0, 0]) }
  const thermal = 'No thermal warning. No performance warning.'
  const trial = { promptTokens: 42, ids: [1, 2], reason: 'length', submissions: 2, ttftMs: 5,
    decodeTokensPerSecond: 50, totalMs: 25 }
  const run = {
    variant: '7b', context: 4096, mode: 'benchmark', date: new Date(7000).toISOString(),
    completedAt: new Date(9500).toISOString(),
    system: { thermal }, thermalEnd: thermal, engine: 'chrome', inputs: [{ length: 42, budget: 2 }],
    result: {
      info: { context: 4096, sha256: checkpoints['7b'].files.map(f => f.sha256), adapter: { fallback: false },
        loadMs: 200, verifyMs: [20, 30], setupMs: 120, upload: { uploadMs: 60 } },
      timers: [{ length: 42, ms: 3 }],
      trials: [{ ...trial, round: 0, ttftMs: 30, totalMs: 50 }, { ...trial, round: 1 }, { ...trial, round: 2 }],
    },
  }
  const report = render(trace, [run])
  assert.match(report, /200.0 \| 50.0 \| 60.0 \| 120.0 \| 42 \| 30.0 \| 50.0/)
  assert.match(report, /42 \| 2 \| 5.0 \| 3.0 \| 14000.0 \| 50.0 \| 25.0/)
  for (const completedAt of [undefined, 'invalid', run.date, new Date(10001).toISOString()])
    assert.match(render(trace, [{ ...run, completedAt }]), /Excluded by activity/)
  const gap = { ...trace, samples: trace.samples.filter((_, i) => i !== 4) }
  assert.match(render(gap, [run]), /Excluded by activity/)
  const missing = { ...trace, samples: trace.samples.map((row, i) => i === 4 ? [row[0]] : row) }
  assert.match(render(missing, [run]), /Excluded by activity/)
  assert.match(render(trace, [{ ...run, date: new Date(3000).toISOString() }]), /Excluded by activity/)
  run.result.trials[2].ids = [1, 3]
  assert.match(render(trace, [run]), /Unmatched trial/)
  run.thermalEnd = 'Performance warning'
  assert.doesNotMatch(render(trace, [run]), /200\.0/)
})
