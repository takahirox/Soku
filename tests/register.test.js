import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { report } from '../bench/long/tuning-report.js'
import { checkpoints } from '../src/artifacts.js'
import { models } from '../src/gguf.js'

const archive = 'docs/evidence/long/register/'
const read = path => JSON.parse(readFileSync(archive + path + '.json'))

for (const size of [7, 14]) for (const capacity of [4096, 8192]) {
  test(size + 'B ' + capacity + ' long teacher and free continuations record every precision gate', () => {
    const name = size + 'b'
    const { layers, kv } = models[name]
    const savings = layers * kv * capacity * 4
    let baseline
    for (const engine of ['chrome', 'dawn']) {
      const record = read(size + '-check' + capacity / 1024 + '/' + engine)
      assert.equal(record.system.oracle, 'bb4caa754')
      assert.equal(record.context, capacity)
      assert.equal(record.inputs.at(-1).length, capacity - 256)
      assert.deepEqual(record.result.sha256, checkpoints[name].files.map(f => f.sha256))
      const { runs } = record.result
      assert.deepEqual(runs.map(r => r.arm), ['control', 'cache', 'reg4x16', 'reg4x16half'])
      baseline ??= runs[0]
      assert.equal(baseline.free.length, 256)
      for (const r of runs) {
        assert.equal(r.adapter.fallback, false)
        assert.equal(r.bytes, baseline.bytes - (r.plan.epilogue.cache ? savings : 0))
        assert.deepEqual(r.free, baseline.free)
        assert.equal(r.short.decisions.length, 8)
        assert.equal(r.long.decisions.length, 256)
        for (const d of [...r.short.decisions, ...r.long.decisions]) {
          assert.ok(Number.isFinite(d.rms) && d.rms <= 0.5 && Number.isFinite(d.max) && d.max <= 3)
          if (d.margin > 1) assert.equal(d.greedy, d.id)
        }
        assert.ok(r.short.cached.rms <= 0.1)
        assert.ok(Number.isFinite(r.short.reset.rms))
        assert.equal(r.short.reset.rms > 0.1, size === 14 && r.arm === 'reg4x16half')
      }
      assert.equal(record.error, size === 14 ? 'Reset/cache drift' : undefined)
    }
    const dir = size + '-' + capacity + '/'
    const trace = read(dir + 'trace')
    const results = ['chrome', 'dawn'].map(engine => report(trace, read(dir + engine)))
    assert.equal(results.join('\n'), readFileSync(archive + dir + 'table.md', 'utf8'))
  })
}

test('independent timing blocks need complete ordered rounds, matching revisions and per-round coverage', () => {
  const record = read('7-8192/dawn')
  const sessions = record.result.orders.map((order, i) => {
    const trace = read('7-8192/trace')
    trace.command.push(String(i))
    const runs = record.result.runs.filter(r => r.round === i)
    return [trace, { ...record, date: runs[0].date, completedAt: runs.at(-1).completedAt,
      result: { ...record.result, orders: [order], runs } }]
  })
  const render = blocks => report(...blocks[0], blocks)
  assert.match(render(sessions), /matrix · quiet/)
  assert.throws(() => render(sessions.slice(0, 2)))
  assert.throws(() => render([sessions[0], sessions[2], sessions[1]]))
  sessions[2][0].excluded = true
  assert.match(render(sessions), /excluded diagnostic/)
  sessions[1][1].revision = 'different'
  assert.throws(() => render(sessions))
})
