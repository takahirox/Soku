import assert from 'node:assert/strict'
import { test } from 'node:test'
import { engines, fixtures, metrics, schedule, summarize, workloads } from '../bench/compare/protocol.js'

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
