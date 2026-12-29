// Recompute medians and paired wins directly from raw trials, including
// the blind repeat of production. Never pool sessions or engines.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
import { attentionWork } from './wide-screen.js'
import { stats, slabPaths } from './head.js'

const fmt = value => value.toFixed(3)
const range = ({ min, median, max }) => [min, median, max].map(fmt).join('/')
for (const file of process.argv.slice(2)) {
  const data = readFileSync(file)
  const { options, samples, configs, records, system, runtime, summary } =
    JSON.parse(file.endsWith('.gz') ? gunzipSync(data) : data)
  console.log(file, system.revision, runtime)
  if (samples) {
    for (const sample of samples) for (const [name, result] of Object.entries(sample.results)) {
      assert.equal(result.times.length, options.wide ? sample.rotations.length : options.panels ? 12 : 8)
      assert.equal(result.median, stats(result.times).median)
      const diff = result.times.map((t, i) => t - (sample.results.A ?? sample.results.original).times[i])
      const control = sample.results.A ?? sample.results.original
      const speedup = stats(result.times.map((t, i) => control.times[i] / t)).median
      if (options.wide) {
        assert.deepEqual(result.grids, result.work.groups)
        if (sample.label === 'attention') {
          const work = attentionWork(name, sample.start, sample.rows, 16)
          assert.deepEqual(work.logicalBytes, result.work.logicalBytes)
          // The first diagnostic serialized missing stage flags as null barriers.
          if (result.work.barriers !== null) assert.equal(work.barriers, result.work.barriers)
          console.log('barriers', work.barriers)
        }
      }
      console.log(sample.label, sample.length ?? sample.rows, name, range(result), range(stats(diff)), result.wins,
        'paired speedup', fmt(speedup))
    }
    continue
  }
  const { schedule, arms, fixtures, variant } = options
  const warm = records.filter(r => Number.isInteger(r.round))
  assert.deepEqual(warm.map(r => [r.round, r.workload, r.arm]), schedule.flatMap((order, i) =>
    Object.keys(fixtures).flatMap(key => order.map(name => [i, key, name]))))
  for (const [name, config] of Object.entries(configs)) {
    assert.equal(config.adapter.fallback, false)
    assert.equal(config.sha256, configs.A.sha256)
    assert.equal(config.weightBytes, configs.A.weightBytes)
    assert.equal(config.q6Lanes, options.epilogue ? options.expected.q6Lanes : (arms[name] ?? options.expected).q6Lanes || undefined)
    if (options.panels) {
      const paired = (label, values, reference) => {
        assert.equal(values.length, schedule.length)
        assert.ok(values.every(v => Number.isFinite(v) && v > 0))
        const delta = values.map((v, i) => v - reference[i])
        console.log(name, label, range(stats(values)), range(stats(delta)), delta.filter(v => v < 0).length)
      }
      for (const key of ['long', 'near'])
        paired(key + ' GPU ms', config.gpuPrefill[key].map(v => v.ms), configs.A.gpuPrefill[key].map(v => v.ms))
      paired('drain ms', config.stop.stopMs, configs.A.stop.stopMs)
      const resets = arm => records.filter(r => r.arm === arm && r.restart).map(r => r.ttftMs)
      paired('restart TTFT', resets(name), resets('A'))
    }
    const first = records.find(r => r.arm === name && r.round === 'first')
    console.log(name, 'load/pack/upload/setup/batch/first ms', ...[config.readyMs, config.upload.packMs,
      config.upload.uploadMs, config.setupMs, first.batchSetupMs, first.ttftMs].map(fmt),
      'bytes', first.gpuBufferBytes, 'stop', range(stats(config.stop.stopMs)))
  }
  for (const [key, fixture] of Object.entries(fixtures)) {
    const rows = name => warm.filter(r => r.workload === key && r.arm === name)
    const control = rows('A')
    for (const r of records.filter(r => r.workload === key)) {
      assert.deepEqual(r.promptIds, fixture.promptIds)
      assert.deepEqual(r.ids, control[0].ids)
      assert.equal(r.ids.length, fixture.budget)
      assert.ok(!r.batchFallback && !r.prefillFallback && !r.subgroupFallback)
      if (variant === '3b') assert.deepEqual(r.slabs, slabPaths(r.batchPlan, fixture.promptIds.length))
    }
    for (const name of Object.keys(arms)) {
      const paired = rows(name)
      for (const metric of ['ttftMs', 'prefillMs', 'totalMs', ...(options.refine && fixture.budget > 1 ? ['decodeMs'] : []),
        ...(fixture.budget > 1 ? ['nativeDecode'] : [])]) {
        const values = paired.map(r => r[metric])
        assert.ok(values.every(v => Number.isFinite(v) && v > 0))
        const delta = values.map((v, i) => v - control[i][metric])
        const wins = delta.filter(d => metric === 'nativeDecode' ? d > 0 : d < 0).length
        if (metric !== 'nativeDecode') assert.deepEqual(summary[name][key][metric],
          { ...stats(values), delta: stats(delta), wins })
        const ratios = values.map((v, i) => metric === 'nativeDecode' ? v / control[i][metric] : control[i][metric] / v)
        console.log(key, name, metric, range(stats(values)), range(stats(delta)), wins + '/' + values.length,
          'paired speedup', fmt(stats(ratios).median))
      }
    }
  }
}
