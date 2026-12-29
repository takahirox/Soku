import { refineArms } from './refine.js'
import { expectedSlabPlan, wideArms } from './wide.js'
import { panelArms, slabArms, slabPlan } from './slabs.js'
import { epilogueArms } from './epilogue.js'
import { headArms, thresholds } from './head.js'
import { subgroupArms, subgroupBase } from './subgroups.js'
import { gateArms, gateBase } from './gate.js'
import { downArms } from './down.js'
import { reuseArms } from './reuse.js'
import { productArms, precisionArms, selectedPlan } from './precision.js'
import { attentionArms } from '../attention/plans.js'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { parseArgs } from 'node:util'
import { filename, controls as sizes, variantFor } from '../../src/artifacts.js'
import { api } from '../../src/native.js'
import { withChrome } from '../compare/session.js'
import { A as production, finalists, plan } from '../mixed/plans.js'
import { scalingProtocol, metrics } from '../compare/protocol.js'
import { combinations } from './combined.js'
import { run } from './workload.js'

const { values: { refine, wide, panels, slabs, epilogue, policy, head, lanes, threshold, minRows, mode, model, tile, chunk, tag, mixed: projections, combined, rope, products, precision: stores, attention, reuse, down, subgroups, gate: gateStudy, 'restart-only': restartOnly } } = parseArgs({ options: {
  refine: { type: 'boolean' }, wide: { type: 'boolean' }, panels: { type: 'boolean' }, slabs: { type: 'boolean' }, epilogue: { type: 'boolean' }, policy: { type: 'string' }, head: { type: 'boolean' }, lanes: { type: 'string' }, threshold: { type: 'string' }, minRows: { type: 'string' },
  'restart-only': { type: 'boolean' },
  subgroups: { type: 'boolean' }, gate: { type: 'boolean' }, down: { type: 'boolean' }, reuse: { type: 'boolean' }, products: { type: 'boolean' }, rope: { type: 'boolean' }, precision: { type: 'boolean' }, combined: { type: 'boolean' }, attention: { type: 'boolean' }, mixed: { type: 'boolean' }, mode: { type: 'string', default: 'screen' }, model: { type: 'string' },
  tile: { type: 'string' }, chunk: { type: 'string' }, tag: { type: 'string', default: 'run' },
} })
if (refine) assert.ok(wide)
if (wide) assert.ok(panels && ['screen', 'final', 'edges', 'production'].includes(mode))
if (panels) assert.ok(slabs && ['screen', 'final', 'edges', 'production'].includes(mode))
const gate = slabs || gateStudy || subgroups || head || epilogue
if (head && !['screen', 'production'].includes(mode)) {
  assert.ok([8, 16, 32].includes(+lanes) && [1, 16, 32].includes(+minRows))
  if (mode !== 'cross') assert.ok(thresholds.includes(+threshold))
}
const precision = stores || products
if (restartOnly) assert.ok((reuse || down || gate) && mode !== 'screen', 'Restart trials require a reuse or down generation mode')
assert.ok(((slabs && ['capacity', 'edges'].includes(mode)) || (epilogue && ['storage', 'edges'].includes(mode)) || (head && ['cross', 'edges'].includes(mode)) || ['screen', 'final', 'production'].includes(mode) || (subgroups && mode === 'isolate') || (gateStudy && mode === 'split') || (stores && mode === 'stores') || (reuse && ['alternate', 'heads'].includes(mode))) && /^[-a-z0-9]+$/.test(tag))
assert.ok([projections, combined, rope, stores, products, attention, reuse, down, gate].filter(Boolean).length <= 1)
const mixed = rope || precision || projections || combined || attention || reuse || down || gate
const A = { tile: 4, capacity: 32 }
const sets = {}
if (slabs) sets['slabs-' + mode] = null
else if (epilogue) sets['epilogue-' + mode] = null
else if (head) sets['head-' + mode] = null
else if (subgroups) sets['subgroups-' + mode] = null
else if (gate) sets['gate-' + mode] = null
else if (down) sets['down-' + mode] = null
else if (reuse) sets['reuse-' + mode] = null
else if (rope) sets['rope-' + mode] = null
else if (products) sets['products-' + mode] = null
else if (precision) sets['precision-' + mode] = null
else if (attention) sets['attention-' + mode] = null
else if (combined) {
  sets['combined-' + mode] = null
} else if (mixed) {
  sets['mixed-' + mode] = mode === 'production' ? { A: production, P: null } :
    mode === 'screen' ? { B: plan(true) } : null
} else if (mode === 'screen') {
  sets.tiles = { A }
  sets.chunks = { A }
  for (const tile of [8, 16, 32]) sets.tiles['B' + tile] = { ...A, tile }
  for (const capacity of [64, 128, 256, 512]) sets.chunks['C' + capacity] = { ...A, capacity }
} else if (mode === 'final') {
  assert.ok([8, 16, 32].includes(+tile) && [64, 128, 256, 512].includes(+chunk))
  const B = { ...A, tile: +tile }, C = { ...A, capacity: +chunk }
  sets.final = { A, B, C, D: { ...C, tile: +tile } }
} else sets.production = { A, P: null }

const command = (...args) => execFileSync(args[0], args.slice(1), { encoding: 'utf8' }).trim()
assert.equal(command('git', 'status', '--porcelain', '--', 'src', 'bench', 'tests', 'package*.json'), '')
const system = {
  ...((slabs || head || epilogue) && { power: command('pmset', '-g', 'batt').split('\n')[0], thermal: command('pmset', '-g', 'therm') }),
  revision: command('git', 'rev-parse', 'HEAD'), sourceTree: command('git', 'rev-parse', 'HEAD:src'),
  chip: command('sysctl', '-n', 'machdep.cpu.brand_string'), os: command('sw_vers', '-productVersion'),
  node: process.version, webgpu: JSON.parse(await readFile('node_modules/webgpu/package.json')).version,
}
await mkdir('artifacts', { recursive: true })
const selection = model ?? (slabs || head || epilogue ? '3' : (reuse || down || gate) && ['screen', 'heads', 'alternate'].includes(mode) ? '3' : 'all')
if (!head && (reuse || down || gate) && mode === 'screen') assert.equal(selection, '3')
for (const size of selection === 'all' ? [...sizes].reverse() : [selection]) {
  const variant = variantFor(size)
  const file = 'models/' + filename(variant)
  const { short, long, extended } = scalingProtocol(size).fixtures
  const near = { prompt: long.prompt.replace(' apple', ' apple'.repeat(256)), budget: 17,
    promptIds: [...long.promptIds.slice(0, 28), ...Array(255).fill(23268), ...long.promptIds.slice(28)] }
  const fixtures = { long, near, short, extended }
  if (subgroups && mode === 'isolate') {
    assert.equal(size, '3')
    delete fixtures.extended
  }
  if (head && ['cross', 'edges'].includes(mode)) {
    delete fixtures.extended
    for (const count of mode === 'cross' ? thresholds : [33, 63, 64, 65, 224, 511, ...thresholds.flatMap(t => [t - 1, t, t + 1])]) {
      const apples = count - 47
      fixtures['edge' + count] = count === 33 ?
        { prompt: 'Count from 1', promptIds: [...short.promptIds.slice(0, 28), ...short.promptIds.slice(-5)], budget: 1 } :
        { prompt: long.prompt.replace(' apple'.repeat(178), ' apple'.repeat(apples)),
          promptIds: [...long.promptIds.slice(0, 28), ...Array(apples).fill(23268), ...long.promptIds.slice(206)], budget: 1 }
    }
  } else if (slabs || epilogue ? mode === 'edges' : !head && gate && size === '3' && ['final', 'production'].includes(mode)) {
    if (slabs || epilogue) delete fixtures.extended
    fixtures.edge33 = { prompt: 'Count from 1', promptIds: [...short.promptIds.slice(0, 28), ...short.promptIds.slice(-5)], budget: 1 }
    for (const count of slabs ? [63, 64, 65, ...(refine ? [95, 96, 97] : []), 127, 128, 129, 224, 255, 256, 257, 511] : [63, 64, 65, 224, 511]) {
      const apples = count - 47
      fixtures['edge' + count] = {
        prompt: long.prompt.replace(' apple'.repeat(178), ' apple'.repeat(apples)),
        promptIds: [...long.promptIds.slice(0, 28), ...Array(apples).fill(23268), ...long.promptIds.slice(206)],
        budget: count === 511 ? 1 : 17,
      }
    }
  }
  for (const [name, controls] of Object.entries(sets)) {
    const { A, B, C, D, J } = combinations(variant)
    const baseline = selectedPlan(size)
    const arms = refine && mode !== 'screen' ? refineArms(size, wideArms(size).D, mode) :
      wide ? (mode === 'screen' ? { A: slabPlan(128) } : wideArms(size, mode)) :
      panels && mode !== 'screen' ? panelArms(size, mode) : slabs ? slabArms(size, mode, +chunk, policy) : epilogue ? epilogueArms(size, mode, +lanes, policy) : head ? headArms(size, mode, +lanes, +threshold, +minRows) : subgroups ? subgroupArms(size, mode) : gate ? gateArms(size, mode) : down ? downArms(size, mode) : reuse ? reuseArms(size, mode) : products ? productArms(size, mode) : rope ? (mode === 'production' ? { A: baseline, P: null } :
      { A: baseline, B: { ...baseline, ropeTable: true } }) : precision ? precisionArms(size, mode) : attention ? attentionArms(size, mode === 'production') : combined ? (mode === 'production' ? { A, P: null } :
      mode === 'screen' ? { A, B, J, C } : { A, B, C, D }) : controls ?? finalists(size)
    // Freeze earlier studies on their respective 3B graphs.
    if (size === '3' && !gate)
      for (const key in arms) arms[key] ??= down ? gateBase(size) : baseline
    const names = Object.keys(arms)
    const rounds = panels && mode === 'production' ? 12 : slabs && mode === 'capacity' ? names.length : slabs || epilogue || head ? (mode === 'screen' ? 0 : ['cross', 'edges'].includes(mode) ? names.length : Math.ceil(8 / names.length) * names.length) : subgroups && names.length === 3 ? 12 : mode === 'heads' || mode === 'split' ? 12 : products ? (mode === 'screen' ? names.length : 8) :
      mode === 'stores' || (precision && mode === 'production') ? 16 : mode === 'screen' ? names.length : mixed && names.length === 5 ? 10 : 8
    const schedule = Array.from({ length: rounds }, (_, i) => {
      const offset = i % names.length
      const order = [...names.slice(offset), ...names.slice(0, offset)]
      return Math.floor(i / names.length) % 2 ? order.reverse() : order
    })
    const screen = (projections || products || reuse || down || gate) && mode === 'screen'
    const expected = slabs || epilogue ? expectedSlabPlan(size, arms) :
      head || subgroups ? subgroupBase(size) : gate ? (size === '3' ? gateArms(size, 'final').D : gateBase(size)) : down && mode === 'production' && size === '3' ? downArms(size, 'final').D :
      down || reuse || products || mode === 'production' ? baseline : undefined
    if (size === '3' && !slabs && !epilogue && gate) for (const key in arms)
      arms[key] ??= { ...subgroupBase(size), q6Lanes: 16 }
    if ((slabs || epilogue || head && mode === 'production') && size !== '0.5') expected.q6Lanes = size === '3' ? 16 : 8
    // Balance the first-slab aborts too. Consecutive samples on one arm
    // can otherwise confound device drift with a change in stop latency.
    const stopSchedule = gate || down || reuse || precision && mode !== 'production' ? schedule : rope || ((precision || attention) && mode === 'production') ?
      Array.from({ length: 24 }, (_, i) => i % 2 ? names.toReversed() : names) : undefined
    const options = { refine, wide, panels, slabs, epilogue: slabs || epilogue, head, subgroups: subgroups || head, gate, down, reuse, products, variant, fixtures, arms, schedule, stopSchedule, mixed, rope, combined: combined || precision || reuse || down || gate, precision: precision || reuse || down || gate, attention, screen, expected }
    // Keep first use, warmups and the balanced stop schedule. Skip ordinary trials and timestamp replays.
    if (restartOnly) options.schedule = []
    async function save(runtime, data) {
      const path = 'artifacts/' + [restartOnly ? 'restart-' + tag : tag, name, size, runtime].join('-') + '.json'
      await writeFile(path, JSON.stringify({ system, runtime, options, ...data }) + '\n')
      if (screen) return console.log(path)
      if (mixed) for (const record of data.records) if (fixtures[record.workload].budget > 1) metrics('soku', record, { series: 3, fixtures })
      if (restartOnly) return console.log(path, stopSchedule.length, 'restart rounds')
      console.log(path, 'median TTFT (225,480,42,42 extended)')
      for (const arm of names)
        console.log(arm, ...Object.values(data.summary[arm]).map(s => s.ttftMs.median.toFixed(2)))
    }
    let chrome
    await withChrome(new Map(), async (browser, origin) => {
      system.chrome = browser.version()
      const page = await browser.newPage()
      await page.goto(origin)
      await page.evaluate(() => { document.body.innerHTML = '<input type=file>' })
      await page.setInputFiles('input', file)
      chrome = await page.evaluate(async options => {
        const { run } = await import('/previous.js')
        const file = document.querySelector('input').files[0]
        return run(navigator.gpu, async () => new Uint8Array(await file.arrayBuffer()), options)
      }, options)
      await save('chrome', chrome)
    }, 'bench/tiles/workload.js')
    const dawn = await run(api, () => readFile(file), options)
    if (!screen) assert.deepEqual(dawn.records.map(r => r.ids), chrome.records.map(r => r.ids))
    await save('dawn', dawn)
  }
}
