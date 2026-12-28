import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdirSync, openAsBlob, readFileSync, writeFileSync } from 'node:fs'
import { checkpoints, variantFor } from '../../src/artifacts.js'
import { parseGGUF } from '../../src/gguf.js'
import { tokenizer } from '../../src/tokenizer.js'
import { withChrome, openEngine } from '../compare/session.js'
import { assets } from './assets.js'
import { fixtures } from './fixtures.js'
import { exercise } from './workload.js'

const command = (name, ...args) => execFileSync(name, args, { encoding: 'utf8' }).trim()
const [size, capacity = '4096', engines = 'dawn,chrome'] = process.argv.slice(2)
const context = Number(capacity)
const variant = variantFor(size)
const checkpoint = checkpoints[variant]
const paths = checkpoint.files.map(f => 'models/' + f.name)
const blobs = await Promise.all(paths.map(path => openAsBlob(path)))
const meta = parseGGUF(new Uint8Array(await blobs[0].slice(0, 8 << 20).arrayBuffer()), blobs[0]).meta
const cases = fixtures(tokenizer(meta, context), context).filter(c => context !== 8192 || [42, 7936].includes(c.promptIds.length))
const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex')
const revision = command('git', 'rev-parse', 'HEAD')
assert.equal(command('git', 'status', '--porcelain', '--', 'bench', 'src', 'package*.json'), '')
const system = {
  chip: command('sysctl', '-n', 'machdep.cpu.brand_string'), memory: command('sysctl', '-n', 'hw.memsize'),
  os: command('sw_vers', '-productVersion') + ' ' + command('sw_vers', '-buildVersion'),
  node: process.version, dawn: JSON.parse(readFileSync('node_modules/webgpu/package.json')).version,
  power: command('pmset', '-g', 'batt').split('\n')[0], thermal: command('pmset', '-g', 'therm'),
}
assert.equal(system.chip, 'Apple M4 Max')
assert.equal(system.memory, '68719476736')
mkdirSync('artifacts', { recursive: true })
const routes = new Map()
const options = { variant, context, cases }
const oracle = 'artifacts/' + size + '.f32'
if (checkpoint.files.length > 1 && !engines.startsWith('competitors')) {
  const version = execFileSync('llama-cli', ['--version'], { stdio: ['ignore', 'pipe', 'pipe'], encoding: 'utf8' })
  if (version.trim()) assert.match(version, /bb4caa754/)
  const raw = execFileSync('artifacts/reference', [paths[0], cases[0].prompt, '--fp32-logits', oracle, '8'],
    { stdio: ['ignore', 'pipe', 'ignore'], encoding: 'utf8' })
  const [ids, ...steps] = raw.split('IDS ')[1].trim().split('\n').map(row => row.split(' ').map(Number))
  assert.deepEqual(ids, cases[0].promptIds)
  assert.equal(steps.length, 8)
  options.steps = steps
  routes.set('/logits', oracle)
  system.oracle = 'bb4caa754'
}
const inputs = cases.map(({ promptIds, budget }) => ({ length: promptIds.length, budget, sha256: digest(promptIds) }))
for (const engine of engines.split(',')) {
  const date = new Date().toISOString()
  const entry = { revision, date, system, variant, context, inputs, engine }
  console.log(date, variant, context, engine)
  try {
    if (engine === 'dawn') {
      const { api } = await import('../../src/native.js')
      entry.result = await exercise(options, { api, files: blobs, logits: options.steps && readFileSync(oracle) })
    } else if (engine === 'chrome') {
      await withChrome(routes, async (browser, origin) => {
        system.chrome = browser.version()
        const page = await browser.newPage()
        await page.goto(origin)
        await page.evaluate(() => {
          const input = document.createElement('input')
          input.type = 'file'
          input.multiple = true
          document.body.append(input)
        })
        await page.setInputFiles('input', paths)
        entry.result = await page.evaluate(async input => (await import('/previous.js')).exercise(input), options)
      }, 'bench/long/workload.js')
    } else {
      assert.equal(engine, 'competitors')
      execFileSync('node', ['scripts/models.js', variant])
      const { versions, files, artifacts } = await assets(size)
      entry.versions = versions
      entry.artifacts = artifacts
      entry.result = []
      const settings = { wllama: { n_ctx: context, flash_attn: false } }
      if (size === '7') settings.webllm = { model_id: 'Qwen2.5-7B-Instruct-q4f16_1-MLC', context }
      await withChrome(files, async (browser, origin) => {
        system.chrome = browser.version()
        for (const [name, config] of Object.entries(settings)) {
          const session = await openEngine(browser, origin, name, config, paths)
          for (const order of [cases.slice(0, 1), cases, [...cases].reverse()]) {
            for (const fixture of order)
              await session.trial(String(fixture.promptIds.length), fixture, session.result.observations.length, order.length === 1)
          }
          await session.finish()
          entry.result.push(session.result)
        }
      })
    }
  } catch (error) {
    entry.error = error.message.split('\n')[0].slice(0, 250)
    process.exitCode = 1
    console.error(entry.error)
  }
  entry.thermalEnd = command('pmset', '-g', 'therm')
  writeFileSync(`artifacts/long-${size}-${context}-${engine}-${date}.json`, JSON.stringify(entry) + '\n')
}
