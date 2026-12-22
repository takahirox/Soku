import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import { parseArgs } from 'node:util'
import { sizes } from '../../src/artifacts.js'
import { prepare } from './assets.js'
import { openEngine, withChrome } from './session.js'
import { analyze, engines, scalingProtocol, scalingReference, schedule, shuffle, validate } from './protocol.js'

const command = (cmd, ...args) => execFileSync(cmd, args, { encoding: 'utf8' }).trim()
const git = (...args) => command('git', ...args)
const { values: { verify, audit, resident, model } } = parseArgs({ options: {
  verify: { type: 'boolean' }, audit: { type: 'boolean' }, resident: { type: 'boolean' },
  model: { type: 'string', default: '0.5' },
} })
if (audit || resident) assert.equal(model, '0.5', 'Series 2 controls are for 0.5B only')
const mode = audit ? 'audit' : resident ? 'resident' : 'comparison'
if (!verify) assert.equal(git('status', '--porcelain', '--', 'bench/compare', 'src', 'tests/oracle.json',
  'package*.json'), '', 'Commit benchmark and model sources before measuring')
assert.equal(process.platform, 'darwin', 'Reference Mac unavailable. Keep the previous report.')
const machine = {
  chip: command('sysctl', '-n', 'machdep.cpu.brand_string'), model: command('sysctl', '-n', 'hw.model'),
  memory: Number(command('sysctl', '-n', 'hw.memsize')),
  os: command('sw_vers', '-productVersion') + ' ' + command('sw_vers', '-buildVersion'),
}
for (const size of model === 'all' ? sizes : [model]) {
  const protocol = scalingProtocol(size)
  const { configs, fixtures } = protocol
  const { files, versions, artifacts } = await prepare(size)
  await withChrome(files, async (browser, origin) => {
    const system = {
      reference: { ...machine, chrome: browser.version() }, node: process.version,
      revision: git('rev-parse', 'HEAD'), sourceTree: git('rev-parse', 'HEAD:src'),
    }
    if (!verify) assert.deepEqual(system.reference, scalingReference, 'Different reference system. Start a new series.')
    const entry = (name, config = configs[name]) => ({ name, config, loads: [] })
    const cases = audit ? [
      ...[true, false].flatMap(flash_attn => [1, 4, undefined].map(n_threads =>
        entry('wllama', n_threads ? { flash_attn, n_threads } : { flash_attn }))),
      ...['q4', 'q4f16'].map(dtype => entry('transformers', { dtype })),
      entry('soku'), entry('webllm'),
    ] : engines.map(name => entry(name))
    const order = shuffle(cases)
    const blocks = mode === 'comparison' ? [order, [...order].reverse()] : [order]
    const data = {
      date: new Date().toISOString(), system, protocol, versions, artifacts, mode,
      order: blocks.map(block => block.map(e => audit ? cases.indexOf(e) : e.name)), engines: cases,
    }
    const pages = new Map()
    async function load(engine) {
      console.log('Loading', engine.name, engine.config)
      const page = await openEngine(browser, origin, engine.name, engine.config)
      engine.loads.push(page.result)
      pages.set(engine, page)
    }
    let sequence = 0
    if (resident) for (const engine of order) await load(engine)
    for (const block of blocks) {
      for (const engine of block) {
        if (!resident) await load(engine)
        const page = pages.get(engine)
        for (const { workload, warmup } of schedule(protocol.trials / blocks.length))
          await page.trial(workload, fixtures[workload], sequence++, warmup)
        if (!resident) await page.finish()
      }
    }
    if (resident) for (const page of pages.values()) await page.finish()
    for (const engine of cases) {
      engine.summary = analyze(engine, versions, protocol.trials, protocol)
      console.log(engine.name, engine.config, engine.summary.unsupported ?? Object.values(engine.summary)
        .map(s => s.excluded ?? s.total.median.toFixed(1) + ' ms'))
    }
    if (verify) {
      if (mode === 'comparison') validate(data, { diagnostic: true })
      return
    }
    const file = 'artifacts/' + mode + '-' + data.date.replaceAll(':', '-') + '.json'
    await mkdir('artifacts', { recursive: true })
    await writeFile(file, JSON.stringify(data) + '\n', { flag: 'wx' })
    console.log('Raw run:', file)
    if (mode === 'comparison') {
      validate(data)
      console.log('Review and combine all three files with npm run bench:report')
    }
  })
}
