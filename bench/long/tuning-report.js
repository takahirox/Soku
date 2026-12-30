import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { checkpoints } from '../../src/artifacts.js'
import { plans, schedule } from './plans.js'
import { quiet } from './report.js'

const read = path => JSON.parse(readFileSync(path))
const median = xs => [...xs].sort((a, b) => a - b)[1]
const decimal = x => x.toFixed(2)

// A complete round may also run in its own monitored process. Require
// independent coverage and thermal checks for each of the three blocks.
export function report(trace, entry, rounds) {
  const { context, engine, variant, revision, mode, system, result } = entry
  const { size, files } = checkpoints[variant]
  const sessions = rounds ?? [[trace, entry]]
  if (rounds) assert.equal(rounds.length, 3)
  const names = result.orders[0]
  const { sha256 } = result
  const orders = sessions.flatMap(([, r]) => r.result.orders)
  const runs = sessions.flatMap(([, r]) => r.result.runs)
  for (const [i, [activity, r]] of sessions.entries()) {
    assert.equal(r.error, undefined)
    assert.deepEqual(activity.command, ['bench:long', '--', size, String(context), activity.command[4], mode,
      names.join(','), ...(rounds ? [String(i)] : [])])
    assert.ok(activity.command[4].split(',').includes(engine))
    assert.deepEqual([r.engine, r.variant, r.context, r.mode, r.revision, r.inputs, r.result.sha256],
      [engine, variant, context, mode, revision, entry.inputs, sha256])
    assert.deepEqual(r.system, system)
    if (rounds) {
      assert.equal(r.result.orders.length, 1)
      assert.ok(r.result.runs.every(run => run.round === i))
      if (i) assert.ok(Date.parse(sessions[i-1][1].completedAt) < Date.parse(r.date))
    }
  }
  assert.deepEqual(orders, schedule(names))
  assert.deepEqual(runs.map(r => [r.round, r.arm]), orders.flatMap((order, i) => order.map(n => [i, n])))
  assert.deepEqual([sha256].flat(), files.map(f => f.sha256))
  const oracle = read(new URL('../../docs/evidence/long/3edb661/tokens-' + size + '.json', import.meta.url))
  const expected = oracle.inputs.filter(({ length, budget }) =>
    context === 8192 ? [42, 7936].includes(length) : length + budget <= context)
  assert.deepEqual(entry.inputs, expected)
  assert.equal(system.chip, 'Apple M4 Max')
  assert.match(system.power, /AC Power/)
  const lengths = mode === 'screen' ? [512] : mode === 'controls' ? [512, 1024, 2048] : [expected.at(-1).length]
  const samples = sessions.flatMap(([activity]) => activity.samples.map(s => s[2]))
  const clear = sessions.every(([activity, r]) => quiet(activity, r) && [r.system.thermal, r.thermalEnd].every(s =>
    s.includes('No thermal warning') && s.includes('No performance warning')))
  const lines = [
    '### ' + [variant, context, engine, mode, clear ? 'quiet' : 'excluded diagnostic'].join(' · '),
    '', 'Revision `' + revision + '`. Outside GPU time exceeded 150 ms in ' +
      samples.filter(x => x > 150).length + '/' + samples.length + ' intervals.', '',
    '| Input | Arm | GPU ms | GPU IDs/s | Paired GPU time Δ % (min…max) | Speedup | TTFT ms | Decode IDs/s | Total ms | Last slab QKV / output / gate / down / attention ms | GPU bytes | Cancel / restart ms |',
    '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
  ]
  const candidates = plans(variant)
  for (const r of runs) {
    const plan = candidates[r.arm]
    assert.equal(r.adapter.fallback, false)
    assert.equal(!!r.plan.epilogue?.cache, !!plan.epilogue?.cache)
    assert.equal(r.plan.chunk, plan.capacity)
    assert.equal(r.plan.attention, plan.tiles?.attention ?? plan.attention)
    assert.deepEqual(r.trials.map(t => t.length), lengths)
    assert.ok(r.cancel > 0 && r.restart > 0)
  }
  for (const [i, length] of lengths.entries()) {
    const base = runs.filter(r => r.arm === names[0]).map(r => r.trials[i].ms)
    for (const name of names) {
      const rows = runs.filter(r => r.arm === name)
      const trials = rows.map(r => r.trials[i])
      for (const [j, trial] of trials.entries()) {
        assert.deepEqual(rows[j].plan, rows[0].plan)
        assert.equal(rows[j].bytes, rows[0].bytes)
        assert.equal(trial.slabs.length, Math.ceil(length / rows[j].plan.chunk))
        assert.ok(trial.slabs.every(x => x > 0))
        assert.equal(trial.ms, trial.slabs.reduce((a, b) => a + b))
        if (mode !== 'screen') {
          assert.equal(trial.ids.length, expected.find(x => x.length === length).budget)
          assert.deepEqual(trial.ids, trials[0].ids)
          assert.ok(trial.ttftMs > 0 && trial.totalMs > trial.ttftMs && trial.decode > 0)
        }
      }
      const ms = median(trials.map(t => t.ms))
      const delta = trials.map((t, j) => (t.ms / base[j] - 1) * 100)
      const span = decimal(median(delta)) + ' (' + decimal(Math.min(...delta)) + '…' + decimal(Math.max(...delta)) + ')'
      const wall = ['ttftMs', 'decode', 'totalMs'].map(k => mode === 'screen' ? '—' : decimal(median(trials.map(t => t[k]))))
      const stages = ['qkv', 'output', 'gate', 'down', 'attention'].map(k => decimal(median(trials.map(t => t.stages[k]))))
      const cancel = ['cancel', 'restart'].map(k => decimal(median(rows.map(r => r[k]))))
      lines.push('| ' + [length, name, decimal(ms), decimal(length * 1000 / ms), span, (1 / (1 + median(delta) / 100)).toFixed(3) + '×', ...wall,
        stages.join(' / '), rows[0].bytes, cancel.join(' / ')].join(' | ') + ' |')
    }
  }
  return lines.join('\n') + '\n'
}

if (import.meta.main) {
  const args = process.argv.slice(2)
  if (args[0] === '--rounds') {
    assert.equal(args.length, 7)
    const sessions = [1, 3, 5].map(i => [read(args[i]), read(args[i+1])])
    process.stdout.write(report(...sessions[0], sessions))
  } else {
    const [trace, ...entries] = args.map(read)
    process.stdout.write(entries.map(entry => report(trace, entry)).join('\n'))
  }
}
