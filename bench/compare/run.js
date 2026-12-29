import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises'
import { parseArgs } from 'node:util'
import { controls as sizes } from '../../src/artifacts.js'
import { prepare } from './assets.js'
import { openEngine, withChrome } from './session.js'
import { analyze, engines, scalingProtocol, scalingReference, schedule, shuffle, validate } from './protocol.js'

const command = (cmd, ...args) => execFileSync(cmd, args, { encoding: 'utf8' }).trim()
const git = (...args) => command('git', ...args)
const { values: { verify, audit, resident, regression, model } } = parseArgs({ options: {
  verify: { type: 'boolean' }, audit: { type: 'boolean' }, resident: { type: 'boolean' },
  regression: { type: 'boolean' }, model: { type: 'string', default: '0.5' },
} })
assert.ok([audit, resident, regression].filter(Boolean).length <= 1)
if (audit || resident || regression) assert.equal(model, '0.5', 'Diagnostic controls are for 0.5B only')
const mode = regression ? 'regression' : audit ? 'audit' : resident ? 'resident' : 'comparison'
if (!verify) assert.equal(git('status', '--porcelain', '--', 'bench/compare', 'src', 'tests/oracle.json',
  'package*.json'), '', 'Commit benchmark and model sources before measuring')
assert.equal(process.platform, 'darwin', 'Reference Mac unavailable. Keep the previous report.')
const machine = {
  chip: command('sysctl', '-n', 'machdep.cpu.brand_string'), model: command('sysctl', '-n', 'hw.model'),
  memory: Number(command('sysctl', '-n', 'hw.memsize')),
  os: command('sw_vers', '-productVersion') + ' ' + command('sw_vers', '-buildVersion'),
}
// Build the exact previous production sources with the current harness.
const baseline = 'c364b67e1a981c96f834021558080526481ae92a'
let previous
if (regression) {
  await mkdir('artifacts', { recursive: true })
  const directory = await mkdtemp('artifacts/previous-')
  const input = execFileSync('git', ['archive', baseline, 'src'])
  execFileSync('tar', ['-x', '-C', directory], { input })
  previous = directory + '/src/model.js'
}
for (const size of model === 'all' ? sizes : [model]) {
  const protocol = scalingProtocol(size)
  const { configs, fixtures } = protocol
  const { files, versions, artifacts } = await prepare(size, { ggufOnly: regression })
  await withChrome(files, async (browser, origin) => {
    const system = {
      reference: { ...machine, chrome: browser.version() }, node: process.version,
      revision: git('rev-parse', 'HEAD'), sourceTree: git('rev-parse', 'HEAD:src'),
    }
    if (!verify) assert.deepEqual(system.reference, scalingReference, 'Different reference system. Start a new series.')
    const entry = (name, config = configs[name]) => ({ name, config, loads: [] })
    const cases = regression ? [
      entry('soku', { ...configs.soku, previous: true }), entry('soku'),
    ] : audit ? [
      ...[true, false].flatMap(flash_attn => [1, 4, undefined].map(n_threads =>
        entry('wllama', n_threads ? { flash_attn, n_threads } : { flash_attn }))),
      ...['q4', 'q4f16'].map(dtype => entry('transformers', { dtype })),
      entry('soku'), entry('webllm'),
    ] : engines.map(name => entry(name))
    const order = shuffle(cases)
    const blocks = mode === 'comparison' || regression ? [order, [...order].reverse()] : [order]
    const data = {
      date: new Date().toISOString(), system, protocol, versions, artifacts, mode,
      baseline: regression ? baseline : undefined,
      order: blocks.map(block => block.map(e => audit || regression ? cases.indexOf(e) : e.name)), engines: cases,
    }
    const pages = new Map()
    async function load(engine) {
      console.log('Loading', engine.name, engine.config)
      let page = await openEngine(browser, origin, engine.name, engine.config, files.get('/model.gguf'))
      if (page.result.error && engine.config.fallback) {
        const initialError = page.result.error
        await page.finish()
        console.log('Retrying failed WebGPU load with', engine.config.fallback)
        page = await openEngine(browser, origin, engine.name, { dtype: engine.config.fallback })
        page.result.initialError = initialError
      }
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
    if (regression) {
      for (const key of Object.keys(fixtures)) {
        const answers = cases.map(engine => {
          assert.ok(engine.summary[key]?.total, 'Invalid regression workload ' + key)
          return engine.loads[0].observations.find(row => row.workload === key).ids
        })
        assert.deepEqual(...answers)
      }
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
  }, previous)
}
