import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { once } from 'node:events'
import { chromium } from 'playwright-core'
import { filename, hashes } from '../src/artifacts.js'
import { chat } from '../src/tokenizer.js'
import { serve } from '../scripts/serve.js'
import oracle from './oracle.json' with { type: 'json' }

mkdirSync('artifacts', { recursive: true })
const revision = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
const report = { revision, oracle: oracle.revision, native: {}, browser: {} }
const path = variant => 'models/' + filename(variant)

function checkPrompt(metrics, expected) {
  assert.equal(chat(expected.prompt), expected.formatted)
  assert.deepEqual(metrics.promptIds, expected.promptIds)
  assert.equal(metrics.promptTokens, expected.promptIds.length)
}

function check(metrics, variant, expected) {
  assert.equal(metrics.sha256, hashes[variant])
  assert.equal(metrics.context, 512)
  assert.equal(metrics.generated, 16)
  assert.equal(metrics.ids.length, 16)
  assert.equal(metrics.reason, 'length')
  checkPrompt(metrics, expected)
  for (const key of ['gpuBufferBytes', 'ttftMs', 'decodeTokensPerSecond', 'loadMs'])
    assert.ok(Number.isFinite(metrics[key]) && metrics[key] > 0, key)
  assert.ok(metrics.dispatches.attention > 0)
  if (variant === 'q4_0') {
    assert.equal(metrics.weightBytes, 422782464)
    assert.ok(metrics.dispatches['matvec.q4_0'] > 0 && metrics.dispatches['matvec.q8_0'] > 0)
  } else assert.ok(metrics.dispatches['matvec.f16'] > 0)
  // These prefixes are identical by induction. Compare only high-margin steps.
  assert.equal(expected.steps.length, 16)
  for (let i = 0; i < 3; i++) {
    const [token, margin] = expected.steps[i]
    assert.ok(margin > 1)
    assert.equal(metrics.ids[i], token, `greedy decision at step ${i}`)
  }
}

function native(variant, prompt, ...options) {
  const { status, stdout, stderr } = spawnSync('dist/soku', [
    '--model', path(variant), '--prompt', prompt, ...options,
  ], { encoding: 'utf8' })
  assert.equal(status, 0, stderr)
  assert.ok(stdout.trim())
  return { text: stdout.trim(), ...JSON.parse(stderr.trim().split('\n').at(-1)) }
}

for (const variant of ['q4_0', 'fp16']) {
  const expected = oracle[variant]
  const metrics = native(variant, expected.prompt, '--max-new-tokens', '16', '--temperature', '0', '--seed', '42')
  check(metrics, variant, expected)
  report.native[variant] = metrics
  console.log(variant, JSON.stringify(report.native[variant]))
}

const tagCases = ['toolCall', 'repeatedTags']
function checkTags(metrics, expected) {
  checkPrompt(metrics, expected)
  assert.ok(metrics.generated > 0 && metrics.generated <= 64)
  assert.ok(metrics.reason === 'eos' || (metrics.reason === 'length' && metrics.generated === 64))
}
for (const name of tagCases) {
  // Leave the CLI's default 64-token generation budget in effect.
  const metrics = native('q4_0', oracle[name].prompt)
  checkTags(metrics, oracle[name])
  report.native[name] = metrics
  console.log(name, metrics.promptTokens, 'prompt tokens,', metrics.generated, 'generated', metrics.reason)
}

async function e2e(browser, origin) {
  const page = await browser.newPage({ viewport: { width: 1080, height: 960 } })
  page.setDefaultTimeout(120000)
  const faults = [], requests = [], logs = []
  page.on('pageerror', error => faults.push(error.message))
  page.on('console', msg => logs.push(msg.type() + ' ' + msg.text()))
  page.on('websocket', socket => faults.push('Unexpected websocket ' + socket.url()))
  page.on('request', request => requests.push(request.url()))
  await page.goto(origin)
  assert.ok(requests.every(url => url.startsWith(origin + '/')))
  await page.evaluate(() => {
    window.results = []
    window.changes = []
    window.calls = 0
    // Count actual browser calls independently of Soku's dispatch counters.
    const dispatch = GPUComputePassEncoder.prototype.dispatchWorkgroups
    GPUComputePassEncoder.prototype.dispatchWorkgroups = function (...args) {
      dispatch.apply(this, args)
      window.calls++
    }
    const output = document.querySelector('#output')
    new MutationObserver(() => {
      if (output.textContent) window.changes.push(output.textContent)
    }).observe(output, { childList: true })
    document.addEventListener('soku-result', event => window.results.push(event.detail))
  })
  const file = page.locator('#file')
  await file.setInputFiles({ name: 'bad.gguf', mimeType: 'application/octet-stream', buffer: Buffer.alloc(32) })
  await page.locator('#status.error').waitFor()
  report.browser.invalid = await page.locator('#status').textContent()
  assert.match(report.browser.invalid, /GGUF/)
  await file.setInputFiles(path('q4_0'))
  await page.waitForFunction(() => !document.querySelector('#run').disabled || document.querySelector('#status.error') &&
    !document.querySelector('#file').disabled)
  assert.equal(await page.locator('#run').isEnabled(), true, await page.locator('#status').textContent())
  const loaded = requests.length
  async function run(prompt, count, stop = false) {
    const index = await page.evaluate(() => {
      window.changes = []
      window.calls = 0
      return window.results.length
    })
    await page.fill('#prompt', prompt)
    await page.fill('#max', String(count))
    await page.click('#run')
    if (stop) {
      await page.waitForFunction(() => window.changes.length >= 2)
      await page.click('#stop')
    }
    await page.waitForFunction(i => window.results.length > i || document.querySelector('#status.error'), index)
    const { result, changes, calls } = await page.evaluate(i => ({
      result: window.results[i], changes: window.changes, calls: window.calls,
    }), index)
    assert.ok(result, await page.locator('#status').textContent())
    assert.equal(calls, Object.values(result.dispatches).reduce((a,b) => a+b, 0))
    const text = await page.locator('#output').textContent()
    assert.ok(text.trim() && changes.length >= 2, 'expected streamed text')
    assert.equal(text, changes.at(-1))
    assert.equal(Number(await page.locator('#count').textContent()), result.ids.length)
    return { text, updates: changes.length, dispatchCalls: calls, ...result }
  }
  const english = await run(oracle.q4_0.prompt, 16)
  check(english, 'q4_0', oracle.q4_0)
  assert.equal(english.ids[0], report.native.q4_0.ids[0])
  await page.screenshot({ path: 'artifacts/browser.png', fullPage: true })
  const stopped = await run('List the numbers from 1 to 200, one per line.', 400, true)
  assert.equal(stopped.reason, 'stopped')
  assert.ok(stopped.generated < 400)
  const japanese = await run(oracle.japanese.prompt, 32)
  assert.equal(japanese.reason, 'eos')
  checkPrompt(japanese, oracle.japanese)
  assert.equal(japanese.ids[0], oracle.japanese.steps[0][0])
  assert.match(japanese.text, /[\p{Script=Han}\p{Script=Hiragana}]/u)
  for (const name of tagCases) {
    const metrics = await run(oracle[name].prompt, 64)
    checkTags(metrics, oracle[name])
    report.browser[name] = metrics
  }
  const reset = await run(oracle.q4_0.prompt, 16)
  assert.deepEqual(reset.ids, english.ids)
  assert.equal(reset.text, english.text)
  assert.deepEqual(requests.slice(loaded), [])
  assert.deepEqual(faults, [])
  Object.assign(report.browser, {
    chrome: browser.version(), english, stopped, japanese, resetIds: reset.ids,
    requestsAfterLoad: requests.length - loaded, logs,
  })
  console.log('Browser', JSON.stringify(report.browser))
}

const server = serve(0)
await once(server, 'listening')
let browser
try {
  browser = await chromium.launch({ channel: 'chrome', headless: true })
  await e2e(browser, 'http://127.0.0.1:' + server.address().port)
  writeFileSync('artifacts/results.json', JSON.stringify(report, null, 2))
  console.log('PASS', revision)
} finally {
  await browser?.close()
  server.close()
}
