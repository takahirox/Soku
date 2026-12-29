import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { checkpoints } from '../../src/artifacts.js'

export function quiet(trace) {
  const samples = trace.samples.map(row => row[2])
  const start = samples.findIndex((ms, i) => ms <= 150 && samples[i - 1] <= 150 && samples[i - 2] <= 150)
  return !trace.excluded && start >= 2 && samples.length > start + 1 &&
    !samples.some((ms, i) => i > start && ms > 150 && samples[i + 1] > 150 && samples[i + 2] > 150)
}

function mean(values) {
  assert.ok(values.length && values.every(x => Number.isFinite(x) && x > 0))
  return (values.reduce((a, b) => a + b, 0) / values.length).toFixed(1)
}

export function render(trace, runs) {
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
    const stamp = Date.parse(run.date)
    assert.ok(Date.parse(trace.samples[0][0]) <= stamp && Date.parse(trace.samples.at(-1)[0]) >= stamp)
    const eligible = run.mode === 'benchmark' && quiet(trace) && [system.thermal, run.thermalEnd].every(s => s.includes('No thermal warning') && s.includes('No performance warning'))
    if (run.error) {
      rows.push(`| ${variant} | ${engine} | ${context} | N/A | ${run.error} |`)
      continue
    }
    const entries = engine === 'competitors' ? result : [{ name: engine, info: result.info }]
    for (const { name, info, observations, devices, inferenceRequests, error } of entries) {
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
      for (const { length, budget, sha256 } of inputs) {
        const trials = observations ? observations.filter(t => !t.warmup && Number(t.workload) === length) :
          result.trials.filter(t => t.round && t.promptTokens === length)
        const timer = !observations && result.timers.find(t => t.length === length)
        for (const t of observations ? trials : []) {
          if (name === 'wllama') {
            assert.equal(t.timings.cache_n, 0)
            assert.equal(t.usage.prompt_tokens_details.cached_tokens, 0)
            assert.equal(t.timings.prompt_n, length)
            assert.deepEqual(t.replay.ids, t.ids)
            t.decodeTokensPerSecond = t.timings.predicted_per_second
          } else {
            assert.deepEqual(t.streamed, t.ids)
            t.ttftMs = t.idMs[0]
            t.decodeTokensPerSecond = (t.ids.length - 1) * 1000 / (t.idMs.at(-1) - t.idMs[0])
          }
          t.promptHash = createHash('sha256').update(JSON.stringify(t.promptIds)).digest('hex')
        }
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
  return rows.join('\n')
}

if (import.meta.main) {
  const [trace, ...runs] = process.argv.slice(2).map(path => JSON.parse(readFileSync(path)))
  console.log(render(trace, runs))
}
