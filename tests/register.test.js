import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import test from 'node:test'
import { observation, validateBackend } from '../bench/long/checks.js'
import mlc from '../bench/long/mlc.json' with { type: 'json' }
import { quiet } from '../bench/long/report.js'
import { report } from '../bench/long/tuning-report.js'
import { checkpoints } from '../src/artifacts.js'
import { models } from '../src/gguf.js'

const archive = 'docs/evidence/long/register/'
const read = path => JSON.parse(readFileSync(archive + path + '.json'))

const repeatRevision = '510580b0555d6f9aec3284919badb28af66a2c9a'

for (const size of [7, 14]) for (const engine of ['chrome', 'dawn']) {
  for (const [capacity, mode] of [[4096, 'controls'], [4096, 'matrix'], [8192, 'matrix']]) {
    const session = [size, capacity, engine, mode].join('-')
    test(session + ' reproduces the repeat table from three qualifying rounds', () => {
      const dir = 'repeat/' + session + '/'
      const rounds = []
      const attempts = readdirSync(archive + dir).filter(name => /^\d+-\d+$/.test(name))
      for (const attempt of attempts.sort()) {
        const trace = read(dir + attempt + '/trace')
        const entry = read(dir + attempt + '/' + engine)
        assert.deepEqual([entry.revision, entry.variant, entry.context, entry.engine, entry.mode],
          [repeatRevision, size + 'b', capacity, engine, mode])
        assert.equal(trace.excluded, false)
        assert.equal(trace.command.at(-1), attempt.split('-')[0])
        assert.equal(trace.command.at(-1), String(rounds.length))
        if (quiet(trace, entry)) rounds.push([trace, entry])
      }
      assert.equal(rounds.length, 3)
      assert.deepEqual(rounds[0][1].result.orders[0], ['control', 'cache', 'reg4x16', 'reg4x16half'])
      const table = report(...rounds[0], rounds)
      assert.match(table, / · quiet\n/)
      assert.equal(table, readFileSync(archive + dir + 'table.md', 'utf8'))
    })
  }
}

for (const capacity of [4096, 8192]) {
  test('7B WebLLM ' + capacity + ' repeat qualifies with matching pins and three warm requests', () => {
    const dir = 'repeat/7-' + capacity + '-webllm-benchmark/0-1/'
    const entry = read(dir + 'webllm')
    const trace = read(dir + 'trace')
    assert.equal(entry.error, undefined)
    assert.equal(entry.revision, repeatRevision)
    assert.deepEqual(trace.command, ['bench:long', '--', '7', String(capacity), 'webllm'])
    assert.ok(quiet(trace, entry))
    assert.equal(entry.system.chip, 'Apple M4 Max')
    assert.match(entry.system.power, /AC Power/)
    for (const status of [entry.system.thermal, entry.thermalEnd]) {
      assert.match(status, /No thermal warning/)
      assert.match(status, /No performance warning/)
    }
    assert.equal(entry.versions['@mlc-ai/web-llm'], '0.2.89')
    for (const [file, hash] of Object.entries(mlc.hashes)) assert.equal(entry.artifacts[file].sha256, hash)
    const [backend] = entry.result
    assert.equal(backend.name, 'webllm')
    assert.equal(backend.info.temperature, 0)
    validateBackend(backend, '7b', capacity)
    const input = read('7-' + capacity + '/chrome').inputs.at(-1)
    const trials = backend.observations.filter(t => !t.warmup)
    assert.equal(trials.length, 3)
    for (const trial of trials) {
      const result = observation('webllm', trial)
      assert.equal(result.promptHash, input.sha256)
      assert.equal(result.ids.length, 128)
      assert.deepEqual(result.ids, trials[0].ids)
      assert.equal(result.reason, 'length')
      assert.ok(result.submissions > 0 && result.ttftMs > 0 && result.decodeTokensPerSecond > 0)
    }
  })
}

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
