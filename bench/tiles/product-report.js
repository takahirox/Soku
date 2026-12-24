import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { basename } from 'node:path'
import { hashes } from '../../src/artifacts.js'

const row = (...values) => console.log('| ' + values.join(' | ') + ' |')
const us = ms => (ms * 1000).toFixed(2)
console.log('# Arithmetic screen for #45\n')
console.log('Median GPU µs per dispatch. See the [definitions and limitations](products.md). Each heading links the raw samples.\n')
for (const path of process.argv.slice(2)) {
  const { info, timer, rows, samples, system, batchPlan } = JSON.parse(readFileSync(path))
  assert.equal(info.sha256, hashes[info.variant])
  assert.equal(info.adapter.fallback, false)
  assert.equal(timer, 'timestamp-query')
  assert.equal(rows, 32)
  const file = basename(path)
  console.log('## [' + file.slice(0, -5) + '](evidence/products/' + file + ')\n')
  console.log('Revision `' + system.revision + '`\n')
  const keys = ['fp32', 'guarded', 'packed', 'guarded-direct', 'direct', 'short', 'checked-short', 'reduce']
  row('Kernel', ...keys)
  row('---', ...keys.map(() => '---:'))
  const { attn_q, ffn_gate, ffn_down } = batchPlan.shapes
  const shapes = { 'batch.qkv': attn_q, 'batch.swiglu': ffn_gate, ffn_down }
  for (const [label, { y, results, schedule, range }] of Object.entries(samples)) {
    if (label !== 'micro') assert.equal(y * shapes[label].rows, rows)
    assert.ok(range.activation * range.weightBound <= 15360)
    for (const [name, { times, median, max, delta }] of Object.entries(results)) {
      assert.equal(times.length, schedule.length)
      assert.ok(times.every(ms => ms > 0))
      assert.ok(max > 0 && delta >= 0)
      const sorted = times.toSorted((a, b) => a - b), mid = sorted.length / 2
      assert.equal(median, (sorted[mid - 1] + sorted[mid]) / 2)
      for (const index of schedule.keys()) assert.equal(schedule.filter(order => order[index] === name).length, 1)
    }
    row(label, ...keys.map(k => us(results[k].median)))
  }
  console.log()
  row('Kernel', 'Guard packed', 'Guard direct', 'Pack guarded', 'Pack plain', 'Interaction', 'Explicit FP32 − dot')
  row('---', '---:', '---:', '---:', '---:', '---:', '---:')
  for (const [key, s] of Object.entries(samples)) {
    const diff = (a, b) => s.results[a].median - s.results[b].median
    assert.equal(s.guardPacked, diff('guarded', 'packed'))
    assert.equal(s.guardDirect, diff('guarded-direct', 'direct'))
    assert.equal(s.packingGuarded, diff('guarded', 'guarded-direct'))
    assert.equal(s.packingPlain, diff('packed', 'direct'))
    assert.equal(s.interaction, s.guardPacked - s.guardDirect)
    assert.equal(s.reduction, diff('reduce', 'fp32'))
    row(key, ...[s.guardPacked, s.guardDirect, s.packingGuarded, s.packingPlain, s.interaction, s.reduction].map(us))
  }
  const micro = samples.micro.results
  console.log('\nConversion and sum without multiplication took ' + us(micro['convert-direct'].median) +
    ' µs direct and ' + us(micro['convert-packed'].median) + ' µs packed.')
  if (path !== process.argv.at(-1)) console.log()
}
