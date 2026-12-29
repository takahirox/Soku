import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { checkpoints } from '../../src/artifacts.js'

export function quiet(trace, run) {
  const samples = trace.samples.map(row => row[2])
  if (trace.excluded || samples.some(ms => !Number.isFinite(ms) || ms < 0)) return false
  const start = samples.findIndex((ms, i) => ms <= 150 && samples[i - 1] <= 150 && samples[i - 2] <= 150)
  if (start < 2 || samples.length <= start + 1 ||
    samples.some((ms, i) => i > start && ms > 150 && samples[i + 1] > 150 && samples[i + 2] > 150)) return false
  if (!run) return true

  // quiet.py samples every two seconds. A missing interval could hide a
  // sustained spike. Historical runs without an end time stay excluded.
  const times = trace.samples.map(([utc]) => Date.parse(utc))
  const begin = Date.parse(run.date)
  const end = Date.parse(run.completedAt)
  return times[start] <= begin && begin < end && end <= times.at(-1) &&
    times.every((t, i) => i === 0 || (t > times[i - 1] && t - times[i - 1] < 4000))
}

function mean(values) {
  assert.ok(values.length && values.every(x => Number.isFinite(x) && x > 0))
  return (values.reduce((a, b) => a + b, 0) / values.length).toFixed(1)
}

function observation(name, t) {
  const promptHash = createHash('sha256').update(JSON.stringify(t.promptIds)).digest('hex')
  if (name === 'wllama') {
    assert.equal(t.timings.cache_n, 0)
    assert.equal(t.usage.prompt_tokens_details.cached_tokens, 0)
    assert.equal(t.timings.prompt_n, Number(t.workload))
    assert.deepEqual(t.replay.ids, t.ids)
    assert.equal(t.replay.reason, t.reason)
    assert.equal(t.replay.text, t.text)
    return { ...t, promptHash, decodeTokensPerSecond: t.timings.predicted_per_second }
  }
  assert.deepEqual(t.streamed, t.ids)
  assert.equal(t.idMs.length, t.ids.length)
  return { ...t, promptHash, ttftMs: t.idMs[0],
    decodeTokensPerSecond: (t.ids.length - 1) * 1000 / (t.idMs.at(-1) - t.idMs[0]) }
}

export function render(trace, runs) {
  const cold = ['| Model | Engine | Capacity | Load ms | Verify ms | Upload ms | Setup ms | First input | First TTFT ms | First total ms |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
  const rows = ['| Model | Engine | Capacity | Input | Output | TTFT ms | GPU prefill ms | GPU IDs/s | Decode IDs/s | Total ms |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
  const first = runs[0]
  for (const run of runs) {
    const { variant, context, engine, inputs, system, result } = run
    assert.equal(run.revision, first.revision)
    assert.equal(variant, first.variant)
    assert.equal(context, first.context)
    assert.deepEqual(inputs, first.inputs)
    assert.equal(trace.command[2], checkpoints[variant].size)
    assert.equal(Number(trace.command[3]), context)
    const eligible = run.mode === 'benchmark' && quiet(trace, run) &&
      [system.thermal, run.thermalEnd].every(s => s.includes('No thermal warning') && s.includes('No performance warning'))
    if (run.error) {
      rows.push(`| ${variant} | ${engine} | ${context} | N/A | ${run.error} |`)
      continue
    }
    const entries = engine === 'competitors' ? result : [{ name: engine, info: result.info }]
    for (const { name, info, observations, devices, inferenceRequests, error, loadMs } of entries) {
      if (error || !eligible) {
        rows.push(`| ${variant} | ${name} | ${context} | N/A | ${error ?? 'Excluded by activity or thermal protocol'} |`)
        continue
      }
      if (observations) {
        assert.equal(inferenceRequests, 0)
        assert.ok(devices.some(d => d.isFallbackAdapter === false && d.submissions > 0))
        assert.equal(info.n_ctx ?? info.context_window_size, context)
        if (name === 'wllama') {
          assert.ok(info.logs.some(s => s.includes(`offloaded ${info.n_layer + 1}/${info.n_layer + 1} layers to GPU`)))
          assert.equal(info.threads, 8)
        }
      } else {
        assert.equal(info.adapter.fallback, false)
        assert.equal(info.context, context)
        const pins = checkpoints[variant].files.map(f => f.sha256)
        assert.deepEqual([info.sha256].flat(), pins)
      }
      const all = observations ? observations.map(t => observation(name, t)) : result.trials
      const firstUse = all.filter(t => observations ? t.warmup : t.round === 0)
      assert.equal(firstUse.length, 1)
      const initial = firstUse[0]
      const firstInput = inputs[0]
      const promptMatches = observations ?
        initial.promptHash === firstInput.sha256 :
        initial.promptTokens === firstInput.length
      if (promptMatches && initial.ids.length === firstInput.budget && initial.reason === 'length' && initial.submissions > 0) {
        const metrics = observations ? [mean([loadMs]), '—', '—', '—'] : [
          mean([info.loadMs]), mean([info.verifyMs.reduce((sum, ms) => sum + ms, 0)]),
          mean([info.upload.uploadMs]), mean([info.setupMs]),
        ]
        const ttft = name === 'wllama' ? '—' : mean([initial.ttftMs])
        cold.push('| ' + [variant, name, context, ...metrics, firstInput.length, ttft, mean([initial.totalMs])].join(' | ') + ' |')
      } else {
        cold.push(`| ${variant} | ${name} | ${context} | N/A | Unmatched first request |`)
      }
      for (const { length, budget, sha256 } of inputs) {
        const trials = observations ? all.filter(t => !t.warmup && Number(t.workload) === length) :
          all.filter(t => t.round && t.promptTokens === length)
        const timer = !observations && result.timers.find(t => t.length === length)
        const valid = trials.length === 2 && trials.every(t => t.submissions > 0 && t.ids?.length === budget &&
          t.reason === 'length' && (!observations || t.promptHash === sha256)) &&
          String(trials[0].ids) === String(trials[1].ids)
        const average = key => mean(trials.map(t => t[key]))
        const values = valid ? [name === 'wllama' ? '—' : average('ttftMs'), timer ? timer.ms.toFixed(1) : '—',
          timer ? (length * 1000 / timer.ms).toFixed(1) : '—', average('decodeTokensPerSecond'), average('totalMs')] :
          ['N/A', 'Unmatched trial']
        rows.push('| ' + [variant, name, context, length, budget, ...values].join(' | ') + ' |')
      }
    }
  }
  return [...(cold.length > 2 ? ['### Load and first request', '', ...cold, ''] : []),
    '### Repeated requests', '', ...rows].join('\n')
}

if (import.meta.main) {
  const [trace, ...runs] = process.argv.slice(2).map(path => JSON.parse(readFileSync(path)))
  console.log(render(trace, runs))
}
