// Recalculate the paired summaries directly from the saved trials.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

function median(values) {
  const sorted = values.toSorted((a, b) => a - b)
  const i = sorted.length / 2
  assert.ok(values.length >= 8 && Number.isInteger(i) && values.every(Number.isFinite))
  return (sorted[i - 1] + sorted[i]) / 2
}

for (const path of process.argv.slice(2)) {
  const { runtime, system, options, configs, records, summary } = JSON.parse(readFileSync(path))
  const { variant, arms, fixtures, schedule, stopSchedule } = options
  const names = Object.keys(arms)
  console.log(variant, runtime, system.revision, path)
  const warm = records.filter(r => Number.isInteger(r.round))
  assert.deepEqual(warm.map(r => [r.round, r.workload, r.arm]),
    schedule.flatMap((order, round) => Object.keys(fixtures).flatMap(key => order.map(arm => [round, key, arm]))))
  // Older archives timed a short request after timestamp replays. Exclude it.
  const resets = records.filter(r => r.round === 'reset')
  const paired = resets.some(r => r.restart)
  if (paired || !schedule.length) {
    for (const r of resets) assert.equal(r.restart.submissionsBeforeReset, 1)
    assert.deepEqual(resets.map(r => [r.restart.round, r.arm, r.workload, r.restart.stopMs]),
      stopSchedule.flatMap((order, round) => order.map(arm => [round, arm, 'short', configs[arm].stop.stopMs[round]])))
  }
  const baseline = resets.filter(r => r.arm === 'A')
  for (const name of names) {
    const config = configs[name]
    assert.equal(config.sha256, configs.A.sha256)
    assert.equal(config.adapter.fallback, false)
    assert.equal(config.weightBytes, configs.A.weightBytes)
    const first = records.find(r => r.arm === name && r.round === 'first')
    const { upload, stop, readyMs, setupMs } = config
    console.log(name, 'ready/pack/upload/setup/batch/first/stop ms',
      ...[readyMs, upload.packMs, upload.uploadMs, setupMs, first.batchSetupMs,
        first.ttftMs, median(stop.stopMs)].map(v => v.toFixed(2)),
      'GPU/staging bytes', first.gpuBufferBytes, upload.scratchBytes)
    if (paired) {
      const times = resets.filter(r => r.arm === name).map(r => r.ttftMs)
      assert.equal(times.length, stopSchedule.length)
      assert.ok(times.every(t => t > 0) && stop.stopMs.every(t => t > 0))
      console.log(name, 'restart TTFT min/median/max wins',
        ...[Math.min(...times), median(times), Math.max(...times)].map(v => v.toFixed(2)),
        times.filter((t, i) => t < baseline[i].ttftMs).length)
    }
  }
  for (const [key, fixture] of Object.entries(fixtures)) {
    const trials = warm.filter(r => r.workload === key)
    const reference = records.find(r => r.arm === 'A' && r.workload === key && r.round === 'warmup')
    for (const r of records.filter(r => r.workload === key)) {
      assert.deepEqual(r.promptIds, fixture.promptIds)
      assert.deepEqual(r.ids, reference.ids)
      assert.equal(r.ids.length, fixture.budget)
      assert.equal(r.prefillFallback ?? r.batchFallback, undefined)
    }
    if (!schedule.length) continue
    const series = {}
    for (const name of names) {
      const rows = trials.filter(r => r.arm === name)
      const times = series[name] = rows.map(r => r.ttftMs)
      const wins = times.filter((v, i) => v < series.A[i]).length
      const saved = summary[name][key].ttftMs
      assert.deepEqual({ min: Math.min(...times), median: median(times), max: Math.max(...times), wins },
        { min: saved.min, median: saved.median, max: saved.max, wins: saved.wins })
      const gpu = configs[name].gpuPrefill[key]
      console.log(key, name, 'TTFT min/median/max wins', ...[saved.min, saved.median, saved.max].map(v => v.toFixed(2)), wins,
        'GPU ms', gpu?.every(Boolean) ? median(gpu.map(r => r.ms)).toFixed(2) : 'n/a',
        'decode ID/s', fixture.budget > 1 ? median(rows.map(r => r.nativeDecode)).toFixed(2) : 'n/a',
        'total ms', median(rows.map(r => r.totalMs)).toFixed(2))
    }
    const { A, B, C, D } = series
    if (D) console.log(key, 'median paired interaction ms', median(D.map((v, i) => v - B[i] - C[i] + A[i])).toFixed(2))
  }
}
