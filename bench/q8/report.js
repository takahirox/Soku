import { check } from '../decode/selection.js'

export function summarize(rounds, arms, fixed) {
  function stats(get, faster = false) {
    const result = {}
    for (const arm of arms) {
      const values = rounds.map(r => get(r[arm])).sort((a, b) => a - b)
      check(values.length === 7 && values.every(v => Number.isFinite(v) && v >= 0), 'Invalid samples')
      const wins = rounds.filter(r => faster ? get(r[arm]) > get(r.A) : get(r[arm]) < get(r.A)).length
      result[arm] = { median: values[3], min: values[0], max: values[6], wins }
    }
    return result
  }
  const load = {}
  for (const key of Object.keys(rounds[0].A.load)) load[key] = stats(r => r.load[key])
  const microUs = {}
  for (const key of ['full', 'tail', 'vocab']) {
    microUs[key] = stats(r => r.microUs[key])
    if (arms.includes('C')) {
      const alt = stats(r => (r.alternateUs ?? r.microUs)[key])
      delete alt.A
      microUs[key + '16'] = alt
      microUs[key].cWinsOverB = rounds.filter(r => r.C.microUs[key] < r.B.microUs[key]).length
    }
  }
  const summary = { load, microUs }
  for (const name of ['short', 'long']) {
    summary[name] = {}
    for (const mode of ['default', 'cpu']) {
      const result = summary[name][mode] = {}
      const sample = r => r[fixed ? 'fixed' : 'greedy'][name][mode]
      for (const key of ['decodeTokensPerSecond', 'ttftMs', 'totalMs'])
        result[key] = stats(r => sample(r)[key], key === 'decodeTokensPerSecond')
      const rate = result.decodeTokensPerSecond
      for (const arm of arms.slice(1)) {
        const saved = 1000 / rate.A.median - 1000 / rate[arm].median
        const extra = load.loadMs[arm].median - load.loadMs.A.median
        rate[arm].breakEvenIntervals = saved > 0 ? Math.ceil(Math.max(0, extra) / saved) : null
      }
      if (arms.includes('C'))
        result.cWinsOverB = rounds.filter(r => sample(r.C).decodeTokensPerSecond > sample(r.B).decodeTokensPerSecond).length
    }
  }
  return summary
}
