import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { cpus, platform, release } from 'node:os'
import { api } from '../../src/native.js'
import { filename, hashes } from '../../src/artifacts.js'
import { selectQ4 } from '../../src/q4.js'
import oracle from '../../tests/oracle.json' with { type: 'json' }
import { model, observe, withBrowser } from './browser.js'
import { base, bundle } from './build.js'
import { round, summarize } from './report.js'

const git = (...args) => execFileSync('git', args, { encoding: 'utf8' }).trim()
const trial = process.argv.includes('--trial')
if (!trial) assert.equal(git('status', '--porcelain', '--', 'bench', 'src', 'web', 'tests', 'package*.json'), '')
const report = {
  base, revision: git('rev-parse', 'HEAD'), os: platform() + ' ' + release(), machine: cpus()[0].model,
  node: process.version, webgpu: JSON.parse(await readFile('node_modules/webgpu/package.json')).version,
  config: {}, warmup: {}, pairs: [],
}
const arms = ['base', 'A', 'B', 'AB']
const prompt = oracle.q4_0.prompt
const dir = trial ? 'artifacts/trial' : 'artifacts/loading'
await mkdir(dir, { recursive: true })

function record(workload, result, marks, atReady) {
  const { adapter, sha256, weightBytes, gpuBufferBytes, weightLayout, ids, promptIds, ttftMs } = result
  assert.equal(adapter.fallback, false)
  assert.equal(sha256, hashes.q4_0)
  assert.equal(weightLayout, selectQ4(adapter) ? 'split' : 'gguf')
  assert.equal(weightBytes, 422782464)
  assert.ok(result.dispatches['matvec.q4_0'] > 0 && result.dispatches['matvec.q8_0'] > 0)
  assert.equal(ids.length, 16)
  assert.deepEqual(promptIds, oracle.q4_0.promptIds)
  assert.deepEqual(ids.slice(0, 3), oracle.q4_0.steps.slice(0, 3).map(([id]) => id))
  const config = { adapter, sha256, weightBytes, gpuBufferBytes, weightLayout, ids, promptIds }
  const runtime = workload === 'native' ? 'native' : 'chrome'
  report.config[runtime] ??= config
  assert.deepEqual(config, report.config[runtime])
  const ms = (a, b) => {
    const value = marks[b] - marks[a]
    assert.ok(value >= 0, a + ' to ' + b)
    return round(value)
  }
  const row = {
    ready: ms('start', 'ready'), io: ms('read', 'hash'), hash: ms('hash', 'verified'),
    adapter: ms('adapter', 'device'), device: ms('device', 'connected'), parse: ms('parse', 'parsed'),
    upload: ms('upload', 'setup'), setup: ms('setup', 'prepared'),
    ttft: round(ttftMs), generation: ms('ready', 'done'),
  }
  assert.ok(row.ttft > 0 && row.generation >= row.ttft)
  if (workload === 'first') {
    row.transferEnd = ms('start', 'lastByte')
    row.afterDownload = ms('lastByte', 'ready')
    row.write = ms('save', 'commit')
    row.commit = ms('start', 'commit')
    row.pending = atReady.includes('Saving')
    assert.match(atReady, /Saving|saved/)
    if (marks.commit !== marks.ready) assert.equal(row.pending, marks.commit > marks.ready)
  } else {
    assert.equal(marks.commit, undefined)
    assert.equal(marks.lastByte, undefined)
    if (workload === 'cached') assert.match(atReady, /verified browser cache/)
  }
  return row
}

const native = {}
for (const arm of ['base', 'B']) {
  await writeFile(dir + '/' + arm + '.mjs', await bundle(arm, false))
  native[arm] = await import('../../' + dir + '/' + arm + '.mjs')
}

async function runNative({ load, generate }) {
  performance.clearMarks()
  performance.mark('start')
  const loaded = await load(api, signal => readFile(model, { signal }))
  try {
    performance.mark('ready')
    const result = await generate(loaded, { prompt, maxNewTokens: 16 }, () => {})
    performance.mark('done')
    return record('native', result, Object.fromEntries(performance.getEntriesByType('mark').map(m => [m.name, m.startTime])))
  } finally {
    loaded.gpu.close()
  }
}

await withBrowser(arms, async (page, origin, chrome, errors) => {
  report.chrome = chrome
  const requests = []
  page.on('request', req => requests.push(req.url()))
  async function runBrowser(arm, workload) {
    if (workload === 'first') await page.goto(origin + '/' + arm)
    else await page.reload()
    await page.waitForSelector('#load:enabled, #status.error')
    assert.ok(await page.isEnabled('#load'), await page.textContent('#status'))
    await page.selectOption('#model', 'q4_0')
    if (workload === 'first') {
      await page.click('#clear')
      await page.waitForSelector('#load:enabled')
      assert.deepEqual(await page.evaluate(async () => Array.fromAsync((await navigator.storage.getDirectory()).keys())), [])
    }
    const before = requests.length
    const manual = workload === 'manual'
    await page.evaluate(observe, { prompt, manual })
    if (manual) await page.setInputFiles('#file', model)
    else await page.click('#load')
    await page.waitForFunction(() => window.fault || window.result && !document.getElementById('notice').textContent.includes('Saving'))
    const { result, marks, atReady, fault } = await page.evaluate(() => ({
      result: window.result, atReady: window.atReady, fault: window.fault,
      marks: Object.fromEntries(performance.getEntriesByType('mark').map(m => [m.name, m.startTime])),
    }))
    assert.equal(fault, undefined)
    assert.deepEqual(errors, [])
    assert.deepEqual(requests.slice(before), workload === 'first' ? [origin + '/' + filename('q4_0')] : [])
    return record(workload, result, marks, atReady)
  }
  for (let i = 0; i <= (trial ? 0 : 7); i++) {
    const pair = { first: {}, cached: {}, manual: {}, native: {} }
    const order = [...arms.slice(i % 4), ...arms.slice(0, i % 4)]
    if (i > 3) order.reverse()
    for (const arm of order) {
      for (const workload of ['first', 'cached', 'manual'])
        pair[workload][arm] = await runBrowser(arm, workload)
      console.log(i || 'warmup', arm, pair.first[arm].afterDownload, pair.cached[arm].ready, pair.first[arm].pending)
    }
    for (const arm of i % 2 ? ['B', 'base'] : ['base', 'B'])
      pair.native[arm] = await runNative(native[arm])
    if (i) report.pairs.push(pair)
    else report.warmup = pair
    await writeFile(dir + '/raw.json', JSON.stringify(report, null, 2) + '\n')
  }
})
if (!trial) await writeFile(dir + '/summary.json', JSON.stringify(summarize(report), null, 2) + '\n')
