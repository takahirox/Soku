import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { parseArgs } from 'node:util'
import { filename, sizes, variantFor } from '../../src/artifacts.js'
import { api } from '../../src/native.js'
import { withChrome } from '../compare/session.js'
import { A as production, finalists, plan } from '../mixed/plans.js'
import { scalingProtocol, metrics } from '../compare/protocol.js'
import { run } from './workload.js'

const { values: { mode, model, tile, chunk, tag, mixed: projection, rope, 'chrome-screen': chromeScreen } } = parseArgs({ options: {
  'chrome-screen': { type: 'string' },
  rope: { type: 'boolean' }, mixed: { type: 'boolean' }, mode: { type: 'string', default: 'screen' }, model: { type: 'string', default: 'all' },
  tile: { type: 'string' }, chunk: { type: 'string' }, tag: { type: 'string', default: 'run' },
} })
assert.ok(['screen', 'final', 'production'].includes(mode) && /^[-a-z0-9]+$/.test(tag))
assert.ok(!chromeScreen || (rope && model !== 'all'), '--chrome-screen requires --rope and a single --model')
const A = { tile: 4, capacity: 32 }
const sets = {}
const mixed = projection || rope
if (rope) {
  assert.ok(!projection)
  sets['rope-' + mode] = null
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
  revision: command('git', 'rev-parse', 'HEAD'), sourceTree: command('git', 'rev-parse', 'HEAD:src'),
  chip: command('sysctl', '-n', 'machdep.cpu.brand_string'), os: command('sw_vers', '-productVersion'),
  node: process.version, webgpu: JSON.parse(await readFile('node_modules/webgpu/package.json')).version,
}
await mkdir('artifacts', { recursive: true })
for (const size of model === 'all' ? [...sizes].reverse() : [model]) {
  const variant = variantFor(size)
  const file = 'models/' + filename(variant)
  const { short, long, extended } = scalingProtocol(size).fixtures
  const near = { prompt: long.prompt.replace(' apple', ' apple'.repeat(256)), budget: 17,
    promptIds: [...long.promptIds.slice(0, 28), ...Array(255).fill(23268), ...long.promptIds.slice(28)] }
  const fixtures = { long, near, short, extended }
  for (const [name, controls] of Object.entries(sets)) {
    const baseline = finalists(size).D
    const comparison = mode === 'production' ? { P: null } : { B: { ...baseline, ropeTable: true } }
    const arms = rope ? { A: baseline, ...comparison } : controls ?? finalists(size)
    const names = Object.keys(arms)
    const rounds = mode === 'screen' ? names.length : mixed && names.length === 5 ? 10 : 8
    const schedule = Array.from({ length: rounds }, (_, i) => {
      const offset = i % names.length
      const order = [...names.slice(offset), ...names.slice(0, offset)]
      return Math.floor(i / names.length) % 2 ? order.reverse() : order
    })
    const screen = projection && mode === 'screen'
    const expected = mixed && mode === 'production' ? finalists(size).D : undefined
    const options = { variant, fixtures, arms, schedule, mixed, screen, expected, rope }
    async function save(runtime, data) {
      const path = 'artifacts/' + [tag, name, size, runtime].join('-') + '.json'
      await writeFile(path, JSON.stringify({ system, runtime, options, ...data }) + '\n')
      if (screen) return console.log(path)
      if (mixed) for (const record of data.records) metrics('soku', record, { series: 3, fixtures })
      console.log(path, 'median TTFT (225,480,42,42 extended)')
      for (const arm of names)
        console.log(arm, ...Object.values(data.summary[arm]).map(s => s.ttftMs.median.toFixed(2)))
    }
    let chrome
    if (!chromeScreen) await withChrome(new Map(), async (browser, origin) => {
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
    if (chromeScreen) {
      // A standalone native run can still check all continuations
      // against the matching browser screen, without reusing timings.
      const browser = JSON.parse(await readFile(chromeScreen))
      assert.equal(browser.runtime, 'chrome')
      assert.deepEqual(browser.options.fixtures, JSON.parse(JSON.stringify(fixtures)))
      assert.equal(browser.configs.A.sha256, dawn.configs.A.sha256)
      for (const record of dawn.records)
        assert.deepEqual(record.ids, browser.records.find(r => r.workload === record.workload).ids)
    } else if (!screen) assert.deepEqual(dawn.records.map(r => r.ids), chrome.records.map(r => r.ids))
    await save('dawn', dawn)
  }
}
