import assert from 'node:assert/strict'

export const round = n => Math.round(n * 1000) / 1000

export function summarize({ pairs }) {
  assert.equal(pairs.length, 7)
  const summary = {}
  for (const [workload, arms] of Object.entries(pairs[0])) {
    const table = summary[workload] = {}
    for (const arm of Object.keys(arms).sort((a, b) => (b === 'base') - (a === 'base'))) {
      const rows = pairs.map(pair => pair[workload][arm])
      const metrics = table[arm] = {}
      for (const name of Object.keys(rows[0])) {
        if (name === 'pending') {
          metrics.pending = rows.filter(row => row.pending).length
          continue
        }
        const values = rows.map(row => row[name])
        assert.ok(values.every(Number.isFinite))
        const sorted = values.toSorted((a, b) => a - b)
        const stats = metrics[name] = { min: sorted[0], median: sorted[3], max: sorted[6] }
        if (arm !== 'base') {
          const ref = pairs.map(pair => pair[workload].base[name])
          stats.wins = values.filter((v, i) => v < ref[i]).length
          if (table.base[name].median)
            stats.deltaPct = round(100 * (stats.median / table.base[name].median - 1))
        }
      }
    }
  }
  return summary
}
