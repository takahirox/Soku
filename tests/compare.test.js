import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import { test } from 'node:test'
import { history, render } from '../bench/compare/report.js'
import { analyze, fixtures, metrics, protocol, scalingProtocol, schedule, summarize, validate, workloads } from '../bench/compare/protocol.js'

test('each isolated load warms every fixture then randomizes balanced rounds', () => {
  assert.deepEqual(workloads.map(key => fixtures[key].promptIds.length), [42, 225, 42])
  assert.deepEqual(workloads.map(key => fixtures[key].budget), [17, 17, 49])
  const order = schedule(protocol.trials / 2, () => 0.75)
  assert.equal(order.length, 18)
  for (let i = 0; i < order.length; i += 3) {
    const round = order.slice(i, i + 3)
    assert.deepEqual(round.map(r => r.workload).sort(), [...workloads].sort())
    assert.ok(round.every(r => r.warmup === (i < 6)))
  }
})

const ids = Array(17).fill(1)
const sample = {
  workload: 'short', promptIds: fixtures.short.promptIds, ids, streamed: ids,
  text: '1, 2', reason: 'length', submissions: 17, reads: 17, totalMs: 300,
  throughFirstId: 1, readsThroughFirstId: 1, textMs: [130, 250, 280],
  idMs: Array.from({ length: 17 }, (_, i) => 110 + i * 10),
}

test('ID delivery, visible text and completion have distinct boundaries', () => {
  const measure = patch => metrics('transformers', { ...sample, ...patch })
  assert.deepEqual(measure(), { firstId: 110, firstText: 130, total: 300, decode: 100,
    prefill: null, nativeDecode: null, submissions: 17, reads: 17, throughFirstId: 1, readsThroughFirstId: 1 })
  for (const patch of [{ ids: [1] }, { ids: Array(17).fill(151645) }, { reason: 'eos' }, { streamed: [1] },
    { idMs: [110, 270] }, { idMs: Array(17).fill(110) }, { textMs: [109, 280] }, { textMs: [120, 100, 280] },
    { textMs: [NaN] }, { textMs: [301] }, { textMs: [] }, { promptIds: [1] }, { submissions: 0 },
    { text: '' }, { totalMs: NaN }, { totalMs: 260 }, { throughFirstId: 17 }]) assert.throws(() => measure(patch))
  const rows = [6, 3, 9, 1, 8, 5, 10].map(decode => ({ decode, prefill: null }))
  assert.deepEqual(summarize(rows), { decode: { median: 6, min: 1, max: 10 }, prefill: null })
})

test('17 text deltas with a buffered final 0.07 ms interval yield no ID rate', () => {
  const textMs = [...sample.idMs.slice(0, 16), 260.07]
  const raw = { ...sample, streamed: [], idMs: [], textMs, throughFirstId: null, readsThroughFirstId: null,
    replay: { ids, reason: sample.reason, text: sample.text },
    usage: { prompt_tokens: 42, completion_tokens: 17, total_tokens: 59, prompt_tokens_details: { cached_tokens: 0 } },
    timings: { prompt_n: 42, cache_n: 0, predicted_n: 17, prompt_ms: 90, predicted_ms: 16000 / 110, predicted_per_second: 110 } }
  const measure = patch => metrics('wllama', { ...raw, ...patch })
  assert.equal(measure().decode, null)
  assert.equal(measure().firstId, null)
  assert.equal(measure().firstText, 110)
  assert.equal(measure({ textMs: [270] }).nativeDecode, 110)
  for (const patch of [{ idMs: textMs, streamed: ids }, { replay: { ...raw.replay, ids: [1] } },
    { usage: { ...raw.usage, completion_tokens: 16 } }, { timings: { ...raw.timings, cache_n: 1 } },
    { timings: { ...raw.timings, predicted_n: 16 } }]) assert.throws(() => measure(patch))
})

const archives = readdirSync(history).filter(file => file.endsWith('.json')).sort()
const read = (file = '2026-12-21T06-57-44.428Z.json') => JSON.parse(readFileSync(history + '/' + file))

test('Series 2 table reproduces from pinned raw timings and independent median ratios', () => {
  for (const path of archives) {
    const run = read(path)
    if (Array.isArray(run)) render(run)
    else if (run.protocol.series === protocol.series) validate(run)
  }
  const data = read()
  const table = render(data)
  const current = read(archives.at(-1))
  assert.equal(render(current), readFileSync('docs/benchmarks.md', 'utf8'))
  if (Array.isArray(current)) assert.equal(table, readFileSync('docs/benchmarks-series-2.md', 'utf8'))
  const [soku] = data.engines
  const median = rows => (rows.sort((a, b) => a - b)[3] + rows[4]) / 2
  const trials = (engine, key) => engine.loads.flatMap(load =>
    load.observations.filter(o => o.workload === key && !o.warmup))
  const speed = rows => median(rows.map(o => 1000 * (o.ids.length - 1) / (o.idMs.at(-1) - o.idMs[0])))
  const elapsed = rows => median(rows.map(o => o.totalMs))
  for (const key of workloads) {
    const base = trials(soku, key)
    const label = fixtures[key].promptIds.length + ' → ' + fixtures[key].budget
    const lines = table.split('## Native counters')[0].split('\n').filter(line => line.startsWith('| ' + label + ' |'))
    for (const [index, engine] of data.engines.entries()) {
      if (!engine.summary[key]?.total) continue
      const rows = trials(engine, key)
      const cells = lines[index].split(' | ')
      assert.equal(cells[4].split(' ')[0], engine.name === 'wllama' ? 'N/A' : speed(rows).toFixed(1))
      assert.equal(cells[5], engine.name === 'wllama' ? 'N/A' : (speed(rows) / speed(base)).toFixed(2) + '×')
      assert.equal(cells[7], (elapsed(base) / elapsed(rows)).toFixed(2) + '× |')
    }
  }
  soku.loads[0].observations[0].totalMs *= 10
  assert.equal(render(data), table)
  soku.summary.short.decode.median++
  assert.throws(() => render(data))
})

test('invalid or CPU-only competitors get no ratios, GGUF failures block publication', () => {
  const data = read()
  const [soku, wllama, mlc, onnx] = data.engines
  const refresh = engine => { engine.summary = analyze(engine, data.versions) }
  mlc.loads[0].devices[0].isFallbackAdapter = true
  refresh(mlc)
  assert.match(mlc.summary.unsupported, /Hardware/)
  onnx.loads[0].observations[0].reason = 'eos'
  refresh(onnx)
  const table = render(data)
  const lines = table.split('## Native counters')[0].split('\n').filter(line => /^\| \d+ → \d+ \| (WebLLM|Transformers.js)/.test(line))
  assert.equal(lines.filter(line => !line.includes('×')).length, 4)
  const info = wllama.loads[0].info
  info.logs = info.logs.filter(line => !line.includes('offloaded'))
  refresh(wllama)
  assert.match(wllama.summary.unsupported, /offload/)
  assert.throws(() => render(data), /Missing GGUF/)
  soku.loads[0].observations.pop()
  assert.throws(() => render(data))
})

test('report rejects changed pins, order, warmup flags and differing GGUF sequences', () => {
  const data = read()
  data.system.reference.chrome = 'other'
  assert.throws(() => render(data))
  const changed = read()
  const [soku] = changed.engines
  for (const load of soku.loads) for (const o of load.observations) o.streamed[0] = o.ids[0] = 123
  assert.throws(() => render(changed), /Different GGUF/)
  const bad = read()
  bad.order[1].reverse()
  assert.throws(() => render(bad))
  const warm = read()
  warm.engines[0].loads[0].observations[0].warmup = false
  assert.throws(() => render(warm))
})

test('configuration audit records offload, valid GGUF answers and the ONNX echo failure', () => {
  const control = file => JSON.parse(readFileSync('docs/evidence/compare-controls/' + file))
  const audit = control('audit-2026-12-21T05-31-56.498Z.json')
  const resident = control('resident-2026-12-21T05-33-46.512Z.json')
  assert.deepEqual(audit.system.reference, resident.system.reference)
  const wllama = audit.engines.filter(e => e.name === 'wllama')
  assert.deepEqual(wllama.map(e => [e.config.flash_attn, e.loads[0].info.threads]),
    [true, false].flatMap(auto => [1, 4, 8].map(threads => [auto, threads])))
  for (const data of [audit, resident]) {
    const soku = data.engines.find(e => e.name === 'soku')
    for (const engine of data.engines) {
      assert.deepEqual(analyze(engine, data.versions), engine.summary)
      if (engine.config.dtype === 'q4f16') {
        assert.match(engine.summary.short.excluded, /EOS/)
        for (const o of engine.loads[0].observations.filter(o => o.workload !== 'long')) {
          assert.equal(o.text, fixtures.short.prompt)
          assert.equal(o.ids.at(-1), 151645)
        }
        continue
      }
      for (const key of workloads) assert.ok(engine.summary[key]?.total)
      if (engine.name === 'wllama') for (const o of engine.loads[0].observations)
        assert.deepEqual(o.ids, soku.loads[0].observations.find(r => r.workload === o.workload).ids)
    }
  }
})

test('Series 3 requires the declared prompt, sampled ID times and balanced model set', () => {
  const settings = scalingProtocol('1.5')
  const long = { ...sample, workload: 'long', promptIds: settings.fixtures.long.promptIds }
  assert.equal(metrics('transformers', long, settings).decode, 100)
  assert.throws(() => metrics('transformers', { ...long, promptIds: fixtures.long.promptIds }, settings))
  assert.throws(() => metrics('transformers', { ...long, reason: 'eos' }, settings))
  assert.throws(() => metrics('transformers', { ...long, idMs: [] }, settings))
  assert.throws(() => render([{ protocol: settings }]))
  assert.throws(() => render({ protocol: settings }), /complete set/)
})

test('Series 3 ratios use measured ID intervals and matching models, never failed runs', () => {
  const records = read('2026-12-22T06-17-11.165Z.json')
  const table = render(records)
  assert.deepEqual(records.map(r => r.protocol.size), ['0.5', '1.5', '3'])
  const medianRate = engine => {
    const rates = engine.loads.flatMap(load => load.observations
      .filter(o => !o.warmup && o.workload === 'short')
      .map(o => 16000 / (o.idMs.at(-1) - o.idMs[0]))).sort((a, b) => a - b)
    assert.equal(rates.length, 8)
    return (rates[3] + rates[4]) / 2
  }
  const base = medianRate(records[0].engines[0])
  for (const { protocol, engines: [soku, wllama, webllm] } of records) {
    const rate = medianRate(soku)
    assert.ok(table.includes(protocol.size + 'B ' + (rate / medianRate(webllm)).toFixed(2) + '×'))
    assert.equal(wllama.summary.short.decode, null)
    if (protocol.size === '0.5') continue
    const rows = table.split('\n').filter(line => line.startsWith('| ' + protocol.size + 'B | 42 → 17 |'))
    assert.equal(rows[0].split(' | ')[5], (rate / base).toFixed(2) + '×')
    assert.ok(!rows[3].includes('×'))
  }
  const [, medium, large] = records
  assert.equal(medium.engines[3].loads[0].info.dtype, 'q4f16')
  assert.match(medium.engines[3].loads[0].initialError, /bad_alloc/)
  assert.ok(large.engines[3].summary.unsupported)
  const changed = structuredClone(records)
  changed[1].system.revision = 'f'.repeat(40)
  assert.throws(() => render(changed), /one revision/)
  large.engines[3].loads[0] = {}
  assert.throws(() => render(records))
})
