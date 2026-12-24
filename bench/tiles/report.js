import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { basename } from 'node:path'
import { metrics } from '../compare/protocol.js'
import { hashes } from '../../src/artifacts.js'

const row = (...cells) => console.log('| ' + cells.join(' | ') + ' |')
const fixed = n => n.toFixed(1)
const range = ({ median, min, max }) => fixed(median) + ' [' + fixed(min) + '–' + fixed(max) + ']'
const cases = { long: '225 → 17', near: '480 → 17', short: '42 → 17', extended: '42 → 49' }
const products = process.argv[2] === '--products'
const precision = products || process.argv[2] === '--precision'
const combined = precision || process.argv[2] === '--combined'
const attention = process.argv[2] === '--attention'
const rope = process.argv[2] === '--rope'
const mixed = rope || combined || attention || process.argv[2] === '--mixed'
if (attention) {
  process.argv.splice(2, 1)
  console.log('# Prefill attention measurements for #37\n')
  console.log('See the [protocol and decision](attention.md). Warm medians [min–max] in milliseconds. Wins count paired first-ID improvements over A. Shared bytes cover attention.\n')
} else if (mixed) {
  process.argv.splice(2, 1)
  if (products) console.log('# Prefill arithmetic measurements for #45\n\nSee the [protocol and decision](products.md). Warm medians [min–max] in ms. Wins count paired first-ID improvements over A. Shared bytes show the largest projection tile.\n')
  else if (precision) console.log('# Prefill precision measurements for #42\n\nSee the [protocol and decision](precision.md). Warm medians [min–max] in ms. Wins count paired first-ID improvements over A. Shared bytes show the largest projection tile.\n')
  else if (combined) console.log('# Batched projection fusion measurements for #38\n\nSee the [protocol and decision](combined.md). Warm medians [min–max] in milliseconds. Wins count paired first-ID improvements over A. Shared bytes show the largest projection tile. Dashes indicate absent operators.\n')
  else {
    console.log(rope ? '# RoPE measurements for #39\n' : '# Q4 projection measurements for #35\n')
    console.log('See the [protocol and decision](' + (rope ? 'rope' : 'mixed') + '.md). Warm medians [min–max] in milliseconds. Wins count paired first-ID improvements over A. Shared bytes show the largest projection tile. Each heading links the raw evidence.\n')
  }
} else {
  console.log('# Q4 prefill measurements for #33\n')
  console.log('See the [protocol and decision](prefill.md#large-model-experiment-for-33). Each heading links the complete raw run. All times are milliseconds. Each request table gives warm medians and ranges. Wins count paired TTFT improvements over A.\n')
}
for (const file of process.argv.slice(2)) {
  const { system, runtime, options, configs, records, summary } = JSON.parse(readFileSync(file))
  const { arms, schedule, fixtures, variant } = options
  const names = Object.keys(arms)
  const n = schedule.length
  const warm = records.filter(r => Number.isInteger(r.round))
  assert.deepEqual(warm.map(r => [r.round, r.workload, r.arm]), schedule.flatMap((order, round) =>
    Object.keys(fixtures).flatMap(key => order.map(arm => [round, key, arm]))))
  for (const arm of names) {
    assert.equal(configs[arm].adapter.fallback, false)
    assert.equal(configs[arm].sha256, hashes[variant])
    for (const i of names.keys()) assert.equal(schedule.filter(s => s[i] === arm).length, n / names.length)
  }
  for (const { round, arm, workload, ids, batchPlan, prefillSubmissions, dispatches, batchFallback, prefillFallback } of records) {
    const { promptIds, budget } = fixtures[workload]
    assert.equal(ids.length, budget)
    assert.deepEqual(ids, records.find(r => r.workload === workload).ids)
    assert.equal(prefillSubmissions, Math.ceil(promptIds.length / batchPlan.chunk))
    // Initial screen retained the mutable dispatch map on the reset
    // observation. Its subsequent isolated passes added 5 x 8 x 16 calls.
    // The 1.5B Chrome chunk bundle already included the snapshot fix.
    const fixedBundle = variant === '1.5b' && runtime === 'chrome' && arms.C64
    const extra = round === 'reset' && system.revision.startsWith('280fac3') && !fixedBundle ? 640 : 0
    assert.equal(dispatches['matmul.q4_0'], (7 - (batchPlan.qkv ? 3 : 0) - (batchPlan.ffn ? 2 : 0)) * configs[arm].config.layers * prefillSubmissions + extra)
    assert.equal(dispatches['greedy.final'], budget)
    if (rope) {
      const lookup = arm === 'B'
      const { layers } = configs[arm].config
      assert.equal(Boolean(batchPlan.ropeTable), lookup)
      assert.equal(dispatches['rope.init'] ?? 0, Number(lookup && round === 'first'))
      assert.equal(dispatches['rope.lookup'] ?? 0, lookup ? layers * prefillSubmissions : 0)
      assert.equal(dispatches.rope, layers * (budget - 1 + (lookup ? 0 : prefillSubmissions)))
    }
    assert.ok(!batchFallback && !prefillFallback)
  }
  if (mixed) for (const record of records) {
    metrics('soku', record, { series: 3, fixtures })
    assert.equal(record.batchPlan.chunk, 64)
    assert.equal(Boolean(record.batchPlan.half), configs[record.arm].shaderF16)
    const plan = arms[record.arm] ?? options.expected
    if (precision || rope) {
      assert.deepEqual(record.batchPlan.precision, plan.precision)
      assert.ok(!record.dispatches.convert)
    }
    if (attention || precision || rope) {
      const layers = configs[record.arm].config.layers
      const decode = fixtures[record.workload].budget - 1
      assert.equal(record.batchPlan.attention, plan.attention)
      assert.equal(record.dispatches.attention, layers * (record.prefillSubmissions + decode))
      assert.equal(record.dispatches['ffn.swiglu'], layers * decode)
    }
    if (plan) assert.deepEqual(record.batchPlan.shapes, plan.shapes)
    if (combined || attention || rope) {
      assert.equal(record.batchPlan.qkv, plan.qkv)
      assert.equal(record.batchPlan.ffn, plan.ffn)
      const blocks = configs[record.arm].config.layers * record.prefillSubmissions
      assert.equal(record.dispatches['batch.qkv'] ?? 0, plan.qkv ? blocks : 0)
      assert.equal(record.dispatches['batch.' + plan.ffn] ?? 0, plan.ffn ? blocks : 0)
      assert.equal(record.dispatches.swiglu ?? 0, plan.ffn === 'swiglu' ? 0 : blocks)
    }
  }
  const id = basename(file)
  console.log('## [' + id.slice(0, -5) + '](evidence/' + (products ? 'products/' : rope ? 'rope/' : precision ? 'precision/' : attention ? 'attention/' : combined ? 'combined/' : mixed ? 'mixed/' : 'tiles/') + id + ')\n')
  console.log('Revision `' + system.revision + '` · ' + n + ' rounds · ' + runtime + '\n')
  row('IDs', 'Arm', 'Prefill', 'First ID', 'Wins', 'Decode', 'Total', 'Submissions / dispatches to first ID')
  row('---', '---', '---:', '---:', '---:', '---:', '---:', '---:')
  for (const [key, label] of Object.entries(cases)) for (const arm of names) {
    const rows = warm.filter(r => r.workload === key && r.arm === arm)
    const m = summary[arm][key]
    for (const metric of ['ttftMs', 'prefillMs', 'decodeMs', 'totalMs']) {
      const values = rows.map(r => r[metric]).sort((a, b) => a - b)
      assert.equal(values.length, n)
      assert.ok(values.every(v => v > 0 && Number.isFinite(v)))
      assert.equal(m[metric].median, (values[Math.floor(n / 2)] + values[Math.floor((n - 1) / 2)]) / 2)
      if (rope || products) {
        const baseline = warm.filter(r => r.workload === key && r.arm === 'A')
        assert.equal(m[metric].wins, rows.filter((r, i) => r[metric] < baseline[i][metric]).length)
      }
      assert.equal(m[metric].min, values[0])
      assert.equal(m[metric].max, values.at(-1))
    }
    row(label, arm, range(m.prefillMs), range(m.ttftMs), arm === 'A' ? '—' : m.ttftMs.wins,
      range(m.decodeMs), range(m.totalMs), rows[0].prefillSubmissions + ' / ' + rows[0].prefillDispatches)
  }
  console.log()
  row('Arm', 'Tile / capacity', 'GPU bytes', 'Shared bytes', 'Load through drain', 'Setup', 'Batch setup', 'First-use TTFT at 225', 'Stop at 480')
  row('---', '---:', '---:', '---:', '---:', '---:', '---:', '---:', '---:')
  for (const arm of names) {
    const first = records.find(r => r.round === 'first' && r.arm === arm)
    const c = configs[arm]
    const shared = attention ? first.batchPlan.attentionBytes ?? 2048 : first.workgroupBytes
    const tile = first.batchPlan.shapes ? (first.batchPlan.half ? 'FP16' : 'FP32') : first.batchPlan.tile
    row(arm, tile + ' / ' + first.batchPlan.capacity, first.gpuBufferBytes,
      typeof shared === 'number' ? shared : Math.max(...Object.values(shared)),
      fixed(c.readyMs), fixed(c.setupMs), fixed(first.batchSetupMs), fixed(first.ttftMs), range(c.stop))
  }
  if (options.stopSchedule && (rope || arms.P === null)) {
    const { stopSchedule } = options
    const other = names[1]
    const { A, [other]: candidate } = configs
    assert.equal(stopSchedule.length, 24)
    const mid = stopSchedule.length / 2
    const median = sorted => (sorted[mid - 1] + sorted[mid]) / 2
    for (const [i, order] of stopSchedule.entries()) assert.deepEqual(order, i % 2 ? names.toReversed() : names)
    for (const { stop } of [A, candidate]) {
      const sorted = stop.stopMs.toSorted((a, b) => a - b)
      assert.equal(sorted.length, stopSchedule.length)
      assert.ok(sorted.every(ms => Number.isFinite(ms) && ms > 0))
      assert.equal(stop.min, sorted[0])
      assert.equal(stop.median, median(sorted))
      assert.equal(stop.max, sorted.at(-1))
    }
    const deltas = candidate.stop.stopMs.map((ms, i) => ms - A.stop.stopMs[i]).sort((a, b) => a - b)
    console.log('\n' + other + ' stopped faster in ' + deltas.filter(ms => ms < 0).length +
      ' of 24 alternating pairs. Median ' + other + ' − A was ' + fixed(median(deltas)) + ' ms.')
  }
  if (!attention || file !== process.argv.at(-1)) console.log()
  if (attention) continue
  const labels = rope ? { '0/42': 'Position 0 × 42', '192/33': '192 × 33', '448/64': '448 × 64', init: 'Table construction' } :
    precision ? { rms: 'RMSNorm', 'batch.qkv': 'QKV', 'batch.swiglu': 'Gate/up/SwiGLU', ffn_down: 'FFN down' } : { attn_q: 'Q', attn_k: 'K', ...(mixed && { attn_v: 'V' }),
    attn_output: 'Attention output', ffn_gate: 'FFN gate', ...(mixed && { ffn_up: 'FFN up' }), ffn_down: 'FFN down' }
  if (combined && !precision) Object.assign(labels, { swiglu: 'SwiGLU', 'batch.qkv': 'QKV', 'batch.joint': 'Gate/up', 'batch.swiglu': 'Gate/up/SwiGLU' })
  row('Arm', 'Timer', ...Object.values(labels))
  row('---', '---', ...Object.keys(labels).map(() => '---:'))
  for (const arm of names) {
    const { timer, samples } = configs[arm].operators
    row(arm, timer, ...Object.keys(labels).map(k => samples[k]?.median.toFixed(rope ? 6 : 4) ?? '—'))
  }
  if (!mixed || file !== process.argv.at(-1)) console.log()
}
if (!mixed) console.log('[Back to the production decision](prefill.md#decision)')
