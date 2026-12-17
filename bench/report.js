import assert from 'node:assert/strict'

const variants = ['baseline', 'split', 'control']
const round = n => Number(n.toFixed(5))
function spread(values) {
  assert.ok(values.every(Number.isFinite))
  const sorted = values.toSorted((a, b) => a - b)
  return [sorted[0], sorted[3], sorted[6]].map(round)
}

function compare(trials, metric) {
  const values = Object.fromEntries(variants.map(v => [v, trials.map(t => metric(t[v]))]))
  const result = Object.fromEntries(variants.map(v => [v, spread(values[v])]))
  for (const ref of ['baseline', 'control']) {
    if (values[ref].some(v => !v)) continue
    const changes = values.split.map((v, i) => 100 * (v / values[ref][i] - 1))
    result[ref + 'Delta'] = {
      medianChangePct: round(100 * (result.split[1] / result[ref][1] - 1)),
      pairedPct: changes.map(round),
      increases: changes.filter(v => v > 0).length,
    }
  }
  return result
}

export function summarize({ warmup, pairs }) {
  assert.equal(pairs.length, 7)
  const report = { load: {}, generation: {}, microUs: {} }
  for (const key of Object.keys(warmup.baseline.load))
    report.load[key] = compare(pairs, row => row.load[key])
  for (const key of Object.keys(warmup.baseline.microUs))
    report.microUs[key] = compare(pairs, row => row.microUs[key])
  for (const [name, reference] of Object.entries(warmup.baseline.generation)) {
    const runs = [warmup, ...pairs].flatMap(t => variants.map(v => t[v].generation[name]))
    const identical = runs.every(r => String(r.ids) === String(reference.ids) && r.text === reference.text &&
      r.reason === reference.reason && r.dispatches === reference.dispatches && r.generated === 16)
    const entry = report.generation[name] = { identical }
    if (!identical && !name.endsWith('Fixed')) continue
    for (const key of ['ttftMs', 'decodeTokensPerSecond', 'totalMs'])
      entry[key] = compare(pairs, row => row.generation[name][key])
    const rate = entry.decodeTokensPerSecond
    const savedMs = 1000 / rate.baseline[1] - 1000 / rate.split[1]
    const extraMs = report.load.loadMs.split[1] - report.load.loadMs.baseline[1]
    entry.extraLoadMs = round(extraMs)
    entry.breakEvenDecodeTokens = savedMs > 0 ? Math.ceil(Math.max(0, extraMs) / savedMs) : null
  }
  return report
}
