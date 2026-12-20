import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import { test } from 'node:test'
import { history, render } from '../bench/compare/report.js'
import { analyze, engines, fixtures, metrics, schedule, summarize, workloads } from '../bench/compare/protocol.js'

test('comparison warms both oracle fixtures then shuffles balanced rounds', () => {
  assert.deepEqual(workloads.map(key => fixtures[key].promptIds.length), [42, 225])
  const order = schedule(() => 0.75)
  const pairs = engines.flatMap(name => workloads.map(workload => ({ name, workload })))
  assert.deepEqual(order.slice(0, 8), pairs)
  assert.equal(order.length, 64)
  assert.notDeepEqual(order.slice(8, 16), pairs)
  for (let i = 8; i < order.length; i += 8)
    for (const pair of pairs) assert.equal(order.slice(i, i + 8)
      .filter(p => p.name === pair.name && p.workload === pair.workload).length, 1)
})

test('decode spans emitted token intervals, excluding prefill and completion overhead', () => {
  const sample = {
    workload: 'short', promptIds: fixtures.short.promptIds, ids: Array(17).fill(1),
    text: '1, 2', reason: 'length', submissions: 1, totalMs: 300, prefillMs: 100,
    arrivalsMs: Array.from({ length: 17 }, (_, i) => 110 + i * 10),
  }
  assert.deepEqual(metrics('soku', sample), { ttft: 110, total: 300, prefill: 420, decode: 100 })
  for (const patch of [{ ids: [1] }, { ids: Array(17).fill(151645) }, { reason: 'eos' },
    { arrivalsMs: [110, 270] }, { promptIds: [1] }, { submissions: 0 }, { text: '' }, { totalMs: NaN }])
    assert.throws(() => metrics('soku', { ...sample, ...patch }))
  const rows = [6, 3, 9, 1, 8, 5, 10].map(decode => ({ decode, prefill: null }))
  assert.deepEqual(summarize(rows), { decode: { median: 6, min: 1, max: 10 }, prefill: null })
})

const latest = readdirSync(history).filter(file => file.endsWith('.json')).sort().at(-1)
const read = () => JSON.parse(readFileSync(history + '/' + latest))

test('latest table reproduces from pinned raw timings, excluding warmups', () => {
  const data = read()
  const table = render(data)
  assert.equal(table, readFileSync('docs/benchmarks.md', 'utf8'))
  const soku = data.engines.find(engine => engine.name === 'soku')
  const median = rows => rows.sort((a, b) => a - b)[3]
  const trials = (engine, key) => engine.observations.filter(o => o.workload === key).slice(1)
  const speed = rows => median(rows.map(o => 16000 / (o.arrivalsMs[16] - o.arrivalsMs[0])))
  const elapsed = rows => median(rows.map(o => o.totalMs))
  for (const key of workloads) {
    const base = trials(soku, key)
    for (const [index, engine] of data.engines.entries()) {
      if (!engine.summary[key]?.decode) continue
      const rows = trials(engine, key)
      const cells = table.split('\n').filter(line => line.startsWith('| ' + fixtures[key].promptIds.length + ' |'))[index]
        .split(' | ')
      assert.equal(cells[4].split(' ')[0], speed(rows).toFixed(1))
      assert.equal(cells[5], (speed(rows) / speed(base)).toFixed(2) + '×')
      assert.equal(cells[7], (elapsed(base) / elapsed(rows)).toFixed(2) + '× |')
    }
  }
  soku.observations[0].totalMs *= 10
  assert.equal(render(data), table)
  soku.summary.short.decode.median++
  assert.throws(() => render(data))
})

test('exclude software, missing offload, cache reuse and mismatched workloads', () => {
  const data = read()
  const soku = data.engines.find(engine => engine.name === 'soku')
  const wllama = data.engines.find(engine => engine.name === 'wllama')
  const check = engine => analyze(engine, data.versions)
  soku.devices[0].isFallbackAdapter = true
  assert.match(check(soku).unsupported, /Hardware/)
  soku.devices[0].isFallbackAdapter = false
  soku.observations.pop()
  assert.throws(() => render(data))
  if (wllama.summary.short?.decode) {
    wllama.observations[0].timings.cache_n = 1
    assert.match(check(wllama).short.excluded, /cache/)
    wllama.info.logs = []
    assert.match(check(wllama).unsupported, /offload/)
  }
})

test('report rejects incomplete comparisons and changed pins', () => {
  const data = read()
  data.system.reference.chrome = 'other'
  assert.throws(() => render(data))
  const blocked = read()
  for (const engine of blocked.engines.slice(1)) {
    engine.error = 'Device lost'
    engine.summary = analyze(engine, blocked.versions)
  }
  assert.throws(() => render(blocked), /No external GPU comparison/)
})
