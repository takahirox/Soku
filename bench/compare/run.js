import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import { prepare } from './assets.js'
import { openEngine, withChrome } from './session.js'
import { analyze, engines, fixtures, protocol, reference, schedule, validate } from './protocol.js'

const command = (cmd, ...args) => execFileSync(cmd, args, { encoding: 'utf8' }).trim()
const git = (...args) => command('git', ...args)
const verify = process.argv.includes('--verify')
if (!verify) assert.equal(git('status', '--porcelain', '--', 'bench/compare', 'src', 'tests/oracle.json',
  'package*.json'), '', 'Commit benchmark and model sources before measuring')
assert.equal(process.platform, 'darwin', 'Reference Mac unavailable. Keep the previous report.')
const machine = {
  chip: command('sysctl', '-n', 'machdep.cpu.brand_string'), model: command('sysctl', '-n', 'hw.model'),
  memory: Number(command('sysctl', '-n', 'hw.memsize')),
  os: command('sw_vers', '-productVersion') + ' ' + command('sw_vers', '-buildVersion'),
}
const { files, versions, artifacts } = await prepare()
await withChrome(files, async (browser, origin) => {
  const system = {
    reference: { ...machine, chrome: browser.version() }, node: process.version,
    revision: git('rev-parse', 'HEAD'), sourceTree: git('rev-parse', 'HEAD:src'),
  }
  if (!verify) assert.deepEqual(system.reference, reference, 'Different reference system. Start a new series.')
  const data = {
    date: new Date().toISOString(), system, protocol, versions, artifacts, order: schedule(), engines: [],
  }
  const pages = {}
  for (const name of engines) {
    console.log('Loading', name)
    pages[name] = await openEngine(browser, origin, name)
  }
  for (const [i, { name, workload }] of data.order.entries()) {
    if (i % 8 === 0) console.log(i ? 'Round ' + i / 8 : 'Warmup')
    await pages[name].trial(workload, fixtures[workload].prompt, i)
  }
  for (const page of Object.values(pages)) {
    await page.finish()
    const engine = page.result
    engine.summary = analyze(engine, versions)
    data.engines.push(engine)
    console.log(engine.name, engine.summary.unsupported ?? Object.values(engine.summary)
      .map(s => s.excluded ?? s.decode.median.toFixed(1) + ' tok/s'))
  }
  if (verify) {
    for (const engine of data.engines)
      assert.ok(engine.summary.short?.decode && engine.summary.long?.decode, engine.name)
    return
  }
  const file = 'artifacts/compare-' + data.date.replaceAll(':', '-') + '.json'
  await mkdir('artifacts', { recursive: true })
  await writeFile(file, JSON.stringify(data) + '\n', { flag: 'wx' })
  console.log('Raw run:', file)
  validate(data)
  console.log('Review outputs, then run npm run bench:report -- ' + file)
})
