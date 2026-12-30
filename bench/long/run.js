import assert from 'node:assert/strict'
import { chromium } from 'playwright-core'
import { execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdirSync, openAsBlob, readFileSync, writeFileSync } from 'node:fs'
import { checkpoints, variantFor } from '../../src/artifacts.js'
import { parseGGUF } from '../../src/gguf.js'
import { tokenizer } from '../../src/tokenizer.js'
import { withChrome, openEngine } from '../compare/session.js'
import { assets } from './assets.js'
import { fixtures } from './fixtures.js'
import { schedule } from './schedule.js'
import { tune } from './tune.js'
import { exercise } from './workload.js'

const command = (name, ...args) => execFileSync(name, args, { encoding: 'utf8' }).trim()
const [size, capacity = '4096', engines = 'dawn,chrome', mode = 'benchmark', arms, replay, length = '512'] = process.argv.slice(2)
const paired = engines === 'paired'
const mlc = engines === 'webllm'
if (mlc) assert.ok(size === '7' && mode === 'benchmark')
const endurance = mode === 'endurance'
const tuning = endurance || ['screen', 'matrix', 'controls', 'check', 'prefix'].includes(mode)
if (tuning) assert.ok(arms && engines.split(',').every(e => ['dawn', 'chrome'].includes(e)))
assert.ok(tuning || (paired ? mode === 'diagnostic' : ['benchmark', 'verify', 'oracle'].includes(mode)))
const context = Number(capacity)
const variant = variantFor(size)
const checkpoint = checkpoints[variant]
const paths = checkpoint.files.map(f => 'models/' + f.name)
// Check every pin before using the directory for independent tokenization
// or supplying weights to the offline reference.
const verified = command('node', 'scripts/models.js', variant).split('\n').map(line => JSON.parse(line))
const blobs = await Promise.all(paths.map(path => openAsBlob(path)))
const meta = parseGGUF(new Uint8Array(await blobs[0].slice(0, 8 << 20).arrayBuffer()), blobs[0]).meta
const tokens = tokenizer(meta, context)
const cases = fixtures(tokens, context)
  .filter(c => engines === 'tokens' || context !== 8192 || [42, 7936].includes(c.promptIds.length))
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
const options = { variant, context, cases, mode, arms }
if (['matrix', 'controls'].includes(mode) && replay !== undefined) {
  assert.ok(['0', '1', '2'].includes(replay))
  options.onlyRound = Number(replay)
}
const oracle = 'artifacts/' + size + '.f32'
if (endurance || mode === 'prefix' || mode === 'check' || engines === 'tokens' || (!mlc && !tuning && !paired && checkpoint.files.length > 1 && !engines.startsWith('competitors'))) {
  const version = spawnSync('llama-cli', ['--version'], { encoding: 'utf8' })
  assert.equal(version.status, 0)
  assert.match(version.stdout + version.stderr, /bb4caa754/)
  system.oracle = 'bb4caa754'
}
if (mode === 'prefix') {
  const recorded = JSON.parse(readFileSync(replay))
  assert.equal(recorded.mode, 'controls')
  assert.equal(recorded.variant, variant)
  assert.equal(recorded.context, context)
  const input = Number(length)
  assert.ok([512, 1024, 2048].includes(input))
  const fixture = cases.find(c => c.promptIds.length === input)
  assert.equal(recorded.inputs.find(c => c.length === input).sha256, digest(fixture.promptIds))
  const ids = recorded.result.runs.map(r => r.trials.find(t => t.length === input).ids)
  const index = ids[0].findIndex((id, i) => ids.some(row => row[i] !== id))
  assert.ok(index > 0, 'Expected a shared prefix and a divergent decision')
  const continuation = ids[0].slice(0, index)
  const raw = execFileSync('artifacts/reference', [paths[0], fixture.prompt, '--long-logits', oracle, '1', '--continue'],
    { input: continuation.join(' '), stdio: ['pipe', 'pipe', 'ignore'], encoding: 'utf8' })
  const [prefix, decision] = raw.split('IDS ')[1].trim().split('\n').map(row => row.split(' ').map(Number))
  assert.deepEqual(prefix, [...fixture.promptIds, ...continuation])
  options.steps = { continuation, decision, input }
  routes.set('/logits', oracle)
} else if (system.oracle && engines !== 'tokens') {
  const raw = execFileSync('artifacts/reference', [paths[0], cases[0].prompt, '--fp32-logits', oracle, '8'],
    { stdio: ['ignore', 'pipe', 'ignore'], encoding: 'utf8' })
  const [ids, ...steps] = raw.split('IDS ')[1].trim().split('\n').map(row => row.split(' ').map(Number))
  assert.deepEqual(ids, cases[0].promptIds)
  assert.equal(steps.length, 8)
  if (mode === 'check' || endurance) {
    const last = cases.at(-1)
    const path = oracle + '.long'
    const count = endurance ? 256 : 2
    assert.ok(last.promptIds.length + count <= context)
    const raw = execFileSync('artifacts/reference', [paths[0], last.prompt,
      endurance ? '--cached-logits' : '--long-logits', path, String(count)],
      { stdio: ['ignore', 'pipe', 'ignore'], encoding: 'utf8' })
    const [ids, ...long] = raw.split('IDS ')[1].trim().split('\n').map(row => row.split(' ').map(Number))
    assert.deepEqual(ids, last.promptIds)
    assert.equal(long.length, count)
    const short = readFileSync(oracle)
    options.steps = { short: steps, offset: short.length / 4, long }
    writeFileSync(oracle, Buffer.concat([short, readFileSync(path)]))
  } else options.steps = steps
  routes.set('/logits', oracle)
}
const inputs = cases.map(({ promptIds, budget }) => ({ length: promptIds.length, budget, sha256: digest(promptIds) }))
const slots = paired ? schedule(size, context) : engines.split(',').map(engine => ({ engine }))
for (const { engine, slot, block } of slots) {
  system.thermal = command('pmset', '-g', 'therm')
  options.block = block
  const date = new Date().toISOString()
  const entry = { revision, date, system, variant, context, inputs, engine, mode, verified, slot, block }
  console.log(date, variant, context, engine)
  try {
    if (engine === 'tokens') {
      assert.equal(engines, 'tokens')
      assert.equal(mode, 'verify')
      // Exercise single long pieces separately from the timed workloads.
      const repetitive = context >= 4096 ? ['a'.repeat(16384), 'a'.repeat(30007), ' '.repeat(65536)] : []
      const checks = repetitive.map(prompt => ({ prompt, promptIds: tokens.encode(prompt) }))
      for (const { prompt, promptIds } of [...cases, ...checks]) {
        const raw = execFileSync('artifacts/reference', [paths[0], prompt, '--tokenize-only'],
          { stdio: ['ignore', 'pipe', 'ignore'], encoding: 'utf8' })
        const ids = raw.split('IDS ').at(-1).trim().split(' ').map(Number)
        assert.deepEqual(ids, promptIds)
      }
      entry.result = { matched: cases.length, repetitiveMatched: checks.length }
    } else if (engine === 'dawn') {
      const { api } = await import('../../src/native.js')
      entry.result = await (tuning ? tune : exercise)(options, { api, files: blobs, logits: options.steps && readFileSync(oracle) })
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
        if (tuning) page.on('console', msg => { if (msg.type() === 'log') console.log(msg.text().slice(0, 100)) })
        entry.result = await page.evaluate(async input => {
          const module = await import('/previous.js')
          return (input.arms ? module.tune : module.exercise)(input)
        }, options)
      }, tuning ? 'bench/long/tune.js' : 'bench/long/workload.js')
    } else {
      assert.ok(mlc || paired || (engine === 'competitors' && ['verify', 'benchmark'].includes(mode)))
      const { versions, files, artifacts } = await assets(size, engine !== 'wllama')
      entry.versions = versions
      entry.artifacts = artifacts
      entry.result = []
      const settings = { wllama: { n_ctx: context, flash_attn: false } }
      if (size === '7') settings.webllm = { model_id: 'Qwen2.5-7B-Instruct-q4f16_1-MLC', context, cacheBackend: 'opfs' }
      await withChrome(files, async (browser, origin) => {
        system.chrome = browser.version()
        for (const [name, config] of Object.entries(settings)) {
          if ((paired || mlc) && name !== engine) continue
          // Use a separate temporary Chrome disk profile for MLC weights.
          // Private Cache Storage and OPFS both failed at this size.
          const profile = name === 'webllm' && await chromium.launchPersistentContext('', {
            channel: 'chrome', headless: true, serviceWorkers: 'block',
          })
          try {
            const session = await openEngine(profile || browser, origin, name, config, paths)
            if (profile) session.result.profile = 'temporary disk'
            const orders = [cases.slice(0, 1)]
            if (paired) orders.push(block === 1 ? cases : [...cases].reverse())
            if (mlc) orders.push(...Array.from({ length: 3 }, () => cases.slice(-1)))
            else if (mode === 'benchmark') orders.push(cases, [...cases].reverse())
            for (const order of orders) {
              for (const fixture of order)
                await session.trial(String(fixture.promptIds.length), fixture, session.result.observations.length, order === orders[0])
            }
            await session.finish()
            entry.result.push(session.result)
          } finally {
            if (profile) await profile.close()
          }
        }
      })
    }
    const checks = mode === 'prefix' ? entry.result.runs.map(r => r.prefix) :
      mode === 'check' || endurance ? entry.result.runs.flatMap(r => [r.short, r.long]) : [entry.result.correctness]
    for (const check of checks.filter(Boolean)) {
      for (const d of check.decisions) {
        assert.ok(d.rms <= 0.5 && d.max <= 3, 'Oracle logit bounds exceeded')
        if (d.margin > 1) assert.equal(d.greedy, d.id)
      }
      if (check.reset) assert.ok(check.reset.rms <= 0.1 && check.cached.rms <= 0.1, 'Reset/cache drift')
    }
  } catch (error) {
    entry.error = error.message.split('\n')[0].slice(0, 250)
    process.exitCode = 1
    console.error(entry.error)
  }
  entry.thermalEnd = command('pmset', '-g', 'therm')
  entry.completedAt = new Date().toISOString()
  writeFileSync(`artifacts/long-${size}-${context}-${engine}-${date.replaceAll(':', '-')}.json`, JSON.stringify(entry) + '\n')
}
