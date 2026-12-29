import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import test from 'node:test'
import { diagnostic } from '../bench/long/diagnostic.js'
import { render } from '../bench/long/report.js'

const root = 'docs/evidence/long/'
const read = name => JSON.parse(readFileSync(root + name + '.json'))
const files = readdirSync(root + 'paired')
function session(id) {
  const trace = read('paired/' + id)
  const runs = files.filter(f => f.startsWith(id + '-') && f.endsWith('.json'))
    .map(f => read('paired/' + f.slice(0, -5)))
  return { trace, runs }
}

function reproduce(path, trace, runs) {
  assert.equal(diagnostic(trace, runs) + '\n', readFileSync(root + path + '.md', 'utf8'))
  assert.match(render(trace, runs), /Excluded by activity/)
  assert.doesNotMatch(render(trace, runs), /Load and first request/)
}

test('historical single loads retain their timings only in diagnostic reports', () => {
  for (const id of ['retry-7', 'retry-14', 'activity-14']) {
    const path = '3edb661/' + id + '-4096'
    const runs = ['chrome', 'dawn'].map(engine => read(path.replace('activity', 'long') + '-' + engine))
    reproduce(path, read(path), runs)
    runs[0].result.trials[1].ids.pop()
    assert.throws(() => diagnostic(read(path), runs))
  }
})

test('balanced diagnostic archive reproduces all paired observations without qualifying any', () => {
  for (const size of ['0.5', '1.5', '3', '7', '14']) {
    for (const capacity of Number(size) >= 7 ? [512, 4096, 8192] : [512, 4096]) {
      const id = size + '-' + capacity
      const { trace, runs } = session(id)
      reproduce('paired/' + id, trace, runs)
    }
  }
})

test('a missing or mismatched independent load invalidates the diagnostic pair', () => {
  const { trace, runs } = session('7-4096')
  assert.throws(() => diagnostic(trace, runs.slice(1)))
  for (const mutate of [
    (control, chrome) => Object.assign(control, { date: chrome.date }),
    control => control.completedAt = new Date(Date.parse(control.date) + 1).toISOString(),
    control => control.slot = 'chrome',
    control => control.context = 8192,
    control => control.inputs[1].budget++,
    control => control.result.trials[1].promptIds[0]++,
    control => control.result.trials[1].ids[0]++,
    control => control.result.trials[1].batchPlan.chunk++,
    control => control.result.info.adapter.fallback = true,
    control => control.result.timers[0].ms = 0,
    (control, chrome, wllama) => wllama.observations[1].timings.cache_n++,
    (control, chrome, wllama) => wllama.observations[1].promptIds[0]++,
  ]) {
    const copy = structuredClone(runs)
    const load = slot => copy.find(r => r.slot === slot && r.block === 1)
    mutate(load('control'), load('chrome'), load('wllama').result[0])
    assert.throws(() => diagnostic(trace, copy))
  }
  assert.throws(() => diagnostic({ ...trace, samples: trace.samples.slice(0, -2) }, runs))
  assert.throws(() => diagnostic({ ...trace, excluded: false }, runs))
  const gap = trace.samples.filter((_, i) => i !== 10)
  assert.throws(() => diagnostic({ ...trace, samples: gap }, runs))
  const quiet = { ...trace, samples: trace.samples.map(([utc, ms]) => [utc, ms, 0]) }
  assert.match(diagnostic(quiet, runs), /Excluded from qualified comparisons/)
  assert.doesNotMatch(render(quiet, runs), /Load and first request/)
})
