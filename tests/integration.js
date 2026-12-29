import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { checkpoints, filename, hashes } from '../src/artifacts.js'
import { cpus, totalmem } from 'node:os'
import { tuned } from '../src/panels.js'
import { selectQ4 } from '../src/q4.js'
import { chat } from '../src/tokenizer.js'
import { openDemo, withDemo } from './smoke.js'
import oracle from './oracle.json' with { type: 'json' }

mkdirSync('artifacts', { recursive: true })
const revision = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
const report = { revision, cpu: cpus()[0].model, memory: totalmem(), oracle: oracle.revision, native: {}, browser: {} }
const path = variant => 'models/' + filename(variant)
const direct = process.argv.includes('--download')
const browserOnly = process.argv.includes('--browser')

function checkPrompt(metrics, expected) {
  assert.equal(chat(expected.prompt), expected.formatted)
  assert.deepEqual(metrics.promptIds, expected.promptIds)
  assert.equal(metrics.promptTokens, expected.promptIds.length)
}

function check(metrics, variant, expected) {
  assert.equal(metrics.sha256, hashes[variant])
  assert.equal(metrics.context, 512)
  assert.equal(metrics.weightLayout, variant === 'q4_0' && selectQ4(metrics.adapter) ? 'split' : 'gguf')
  if (variant === 'q4_0') checkBatch(metrics)
  else {
    assert.equal(metrics.prefill, 'serial')
    assert.equal(metrics.prefillSubmissions, metrics.promptTokens)
    assert.equal(metrics.dispatches['matmul.q4_0'], undefined)
  }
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

function checkGreedy(metrics, predictions) {
  assert.equal(metrics.dispatches['greedy.tiles'], predictions)
  assert.equal(metrics.dispatches['greedy.final'], predictions)
}

function native(variant, prompt, ...options) {
  const { status, stdout, stderr } = spawnSync('dist/soku', [
    '--model', path(variant), '--prompt', prompt, ...options,
  ], { encoding: 'utf8' })
  assert.equal(status, 0, stderr)
  assert.ok(stdout.trim())
  const metrics = JSON.parse(stderr.trim().split('\n').at(-1))
  checkGreedy(metrics, metrics.generated + Number(metrics.reason === 'eos'))
  return { text: stdout.trim(), ...metrics }
}

const tagCases = ['toolCall', 'repeatedTags']
function checkBatch(metrics) {
  if (metrics.adapter.shaderF16) {
    assert.deepEqual(metrics.batchPlan, { ...tuned(896), chunk: 64, qkv: true, ffn: 'swiglu' })
    assert.equal(metrics.batchFallback, undefined)
  } else {
    assert.deepEqual(metrics.batchPlan, { tile: 16, capacity: 64, chunk: 64 })
    assert.equal(metrics.batchFallback, 'Unsupported projection plan')
  }
  const chunks = Math.ceil(metrics.promptTokens / 64)
  assert.equal(metrics.prefill, 'batch')
  assert.equal(metrics.prefillSubmissions, chunks)
  const combined = metrics.adapter.shaderF16
  assert.equal(metrics.prefillDispatches, chunks * (5 + 24 * (combined ? 8 : 12)) + 8)
  for (const label of ['batch.qkv', 'batch.swiglu'])
    assert.equal(metrics.dispatches[label], combined ? chunks * 24 : undefined)
  assert.equal(metrics.dispatches['gather.q4_0'], chunks * 5)
  assert.equal(metrics.dispatches['matmul.q4_0'], chunks * 24 * (combined ? 2 : 7))
  assert.equal(metrics.submissions, chunks + metrics.generated + Number(metrics.reason === 'eos') - 1)
}

function checkTags(metrics, expected) {
  checkPrompt(metrics, expected)
  checkBatch(metrics)
  assert.ok(metrics.generated > 0 && metrics.generated <= 64)
  assert.ok(metrics.reason === 'eos' || (metrics.reason === 'length' && metrics.generated === 64))
}

if (!browserOnly) {
  for (const variant of ['q4_0', 'fp16']) {
    const expected = oracle[variant]
    const metrics = native(variant, expected.prompt, '--max-new-tokens', '16', '--temperature', '0', '--seed', '42')
    check(metrics, variant, expected)
    report.native[variant] = metrics
    console.log(variant, JSON.stringify(metrics))
  }
  for (const name of tagCases) {
    // Leave the CLI's default 64-token generation budget in effect.
    const metrics = native('q4_0', oracle[name].prompt)
    checkTags(metrics, oracle[name])
    report.native[name] = metrics
    console.log(name, metrics.promptTokens, 'prompt tokens,', metrics.generated, 'generated', metrics.reason)
  }
}

async function clickLoad(page, requests, checkpoint, cached = false) {
  const { variant, size, url: modelURL, bytes: modelSize } = checkpoint
  assert.equal(await page.inputValue('#model'), variant)
  console.log(cached ? 'Reusing' : 'Downloading', variant, modelSize)
  const before = requests.length
  await page.evaluate(() => {
    const status = document.querySelector('#status')
    window.stages = []
    const observer = new MutationObserver(() => {
      window.stages.push(status.textContent)
      if (status.textContent.startsWith('Ready') || status.classList.contains('error')) observer.disconnect()
    })
    observer.observe(status, { childList: true })
  })
  const responses = []
  function record(response) {
    const request = response.request()
    const origin = new URL(request.url()).origin
    if (origin === new URL(page.url()).origin) return
    responses.push({ origin, status: response.status(), cors: response.headers()['access-control-allow-origin'],
      method: request.method(), hasReferrer: !!request.headers().referer, hasBody: !!request.postData() })
  }
  page.on('response', record)
  await page.click('#load')
  await page.waitForSelector('#load:enabled')
  page.off('response', record)
  const ready = await page.textContent('#status')
  if (!ready.startsWith('Ready')) console.log(responses)
  assert.ok(ready.startsWith(`Ready · Qwen2.5-${size}B · Q4_0`), ready)
  assert.equal(await page.inputValue('#model'), variant)
  const stages = await page.evaluate(() => window.stages)
  assert.ok(stages.includes('Verifying SHA-256'))
  assert.ok(stages.indexOf('Initializing WebGPU') > stages.indexOf('Verifying SHA-256'))
  const transfer = requests.slice(before)
  const notice = await page.textContent('#notice')
  if (cached) {
    assert.match(notice, /verified browser cache/)
    assert.deepEqual(transfer, [])
  } else {
    console.log('Transfer', responses)
    assert.deepEqual(responses.map(r => r.status), [302, 200])
    for (const r of responses) {
      assert.equal(r.method, 'GET')
      assert.equal(r.hasReferrer, false)
      assert.equal(r.hasBody, false)
      assert.ok(['*', new URL(page.url()).origin].includes(r.cors))
    }
    assert.equal(transfer.length, 2)
    assert.equal(transfer[0], modelURL)
    assert.equal(new URL(transfer[1]).origin, 'https://us.aws.cdn.hf.co')
    assert.ok(stages.some(s => /bytes \([1-9]\d?%\)/.test(s)))
    assert.equal(await page.locator('#progress').evaluate(bar => bar.value), modelSize)
  }
  console.log(ready, notice, transfer.map(u => new URL(u).origin))
  return { variant, ready, notice, stages, responses, bytes: cached ? 0 : modelSize }
}

async function rejectCorruptCache(page, requests, { variant, bytes: modelSize, sha256 }) {
  await page.reload()
  await page.waitForSelector('#load:enabled')
  const before = requests.length
  await page.selectOption('#model', variant)
  const name = `soku-${sha256}.gguf`
  await page.evaluate(() => {
    window.gpuAttempts = 0
    navigator.gpu.requestAdapter = async () => { window.gpuAttempts++; return null }
  })
  for (const size of [32, modelSize]) {
    await page.evaluate(async ({ name, size }) => {
      const root = await navigator.storage.getDirectory()
      const handle = await root.getFileHandle(name, { create: true })
      const writer = await handle.createWritable()
      await writer.write('GGUF')
      await writer.truncate(size)
      await writer.close()
    }, { name, size })
    await page.click('#load')
    await page.waitForSelector('#load:enabled')
    assert.match(await page.textContent('#status'), size === modelSize ? /SHA-256 mismatch/ : /size/)
    assert.match(await page.textContent('#notice'), /removed/)
    assert.ok(await page.isDisabled('#run'))
    assert.equal(await page.evaluate(() => window.gpuAttempts), 0)
    assert.equal(requests.length, before)
  }
  console.log('PASS rejected partial and corrupt cache before GPU initialization')
}

async function e2e(browser, url) {
  const { page, faults, requests, logs } = await openDemo(browser, url)
  assert.ok(await page.locator('#file').isEnabled(), await page.locator('#status').textContent())
  page.setDefaultTimeout(direct ? 1800000 : 120000)
  function instrument() {
    window.results = []
    window.changes = []
    window.calls = 0
    // Count actual browser calls independently of Soku's dispatch counters.
    const dispatch = GPUComputePassEncoder.prototype.dispatchWorkgroups
    GPUComputePassEncoder.prototype.dispatchWorkgroups = function (...args) {
      dispatch.apply(this, args)
      window.calls++
    }
    const copy = GPUCommandEncoder.prototype.copyBufferToBuffer
    GPUCommandEncoder.prototype.copyBufferToBuffer = function (...args) {
      copy.apply(this, args)
      if (args[2].usage & GPUBufferUsage.MAP_READ) window.copies.push(args[4])
    }
    const map = GPUBuffer.prototype.mapAsync
    GPUBuffer.prototype.mapAsync = function (mode, offset = 0, size = this.size - offset) {
      if (mode === GPUMapMode.READ) window.maps.push(size)
      return map.call(this, mode, offset, size)
    }
    const output = document.querySelector('#output')
    new MutationObserver(() => {
      if (output.textContent) window.changes.push(output.textContent)
    }).observe(output, { childList: true })
    document.addEventListener('soku-result', event => window.results.push(event.detail))
  }
  await page.evaluate(instrument)
  if (direct) {
    report.browser.url = url
    report.browser.chrome = browser.version()
    report.browser.models = {}
    for (const variant of ['3b', '1.5b']) {
      const checkpoint = checkpoints[variant]
      if (variant !== '3b') await page.selectOption('#model', variant)
      assert.ok(await page.isDisabled('#run'))
      const download = await clickLoad(page, requests, checkpoint)
      const cold = await count(variant)
      await page.waitForFunction(() => document.querySelector('#notice').textContent.includes('saved'))
      await page.reload()
      await page.waitForSelector('#load:enabled')
      await page.evaluate(instrument)
      await page.selectOption('#model', variant)
      const reuse = await clickLoad(page, requests, checkpoint, true)
      const cached = await count(variant)
      report.browser.models[variant] = { download, cold, reuse, cached }
      writeFileSync('artifacts/download.json', JSON.stringify(report, null, 2))
    }
    await page.selectOption('#model', 'q4_0')
    assert.ok(await page.isDisabled('#run'))
    report.browser.download = await clickLoad(page, requests, checkpoints.q4_0)
    assert.match(report.browser.download.notice, /Saving|saved/)
  } else {
    const file = page.locator('#file')
    await file.setInputFiles({ name: 'bad.gguf', mimeType: 'application/octet-stream', buffer: Buffer.alloc(32) })
    await page.locator('#status.error').waitFor()
    report.browser.invalid = await page.locator('#status').textContent()
    assert.match(report.browser.invalid, /GGUF/)
    await file.setInputFiles(path('fp16'))
    await page.waitForSelector('#load:enabled')
    assert.match(await page.textContent('#status'), /Ready · Qwen2.5-0.5B · FP16/)
    assert.equal(await page.inputValue('#model'), 'q4_0')
    report.browser.fp16 = await run(oracle.fp16.prompt, 16)
    check(report.browser.fp16, 'fp16', oracle.fp16)
    await file.setInputFiles(path('q4_0'))
    await page.waitForFunction(() => !document.querySelector('#run').disabled || document.querySelector('#status.error') &&
      !document.querySelector('#file').disabled)
    assert.equal(await page.locator('#run').isEnabled(), true, await page.locator('#status').textContent())
    assert.match(await page.locator('#status').textContent(), /Ready · Qwen2.5-0.5B · Q4_0/)
    assert.equal(requests.length, 3)
  }
  const loaded = requests.length
  async function run(prompt, count, stop = false) {
    const index = await page.evaluate(() => {
      window.changes = []
      window.calls = 0
      window.copies = []
      window.maps = []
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
    const { result, changes, calls, copies, maps } = await page.evaluate(i => ({
      result: window.results[i], changes: window.changes, calls: window.calls, copies: window.copies, maps: window.maps,
    }), index)
    assert.ok(result, await page.locator('#status').textContent())
    assert.equal(calls, Object.values(result.dispatches).reduce((a,b) => a+b, 0))
    assert.ok(copies.length >= result.generated)
    if (!stop) assert.equal(copies.length, result.generated + Number(result.reason === 'eos'))
    checkGreedy(result, copies.length)
    assert.ok(copies.every(bytes => bytes === 8))
    assert.deepEqual(maps, copies)
    const text = await page.locator('#output').textContent()
    assert.ok(text.trim() && changes.length >= 2, 'expected streamed text')
    assert.equal(text, changes.at(-1))
    assert.equal(Number(await page.locator('#count').textContent()), result.ids.length)
    return { text, copies, maps, updates: changes.length, dispatchCalls: calls, ...result }
  }
  async function count(variant) {
    const before = requests.length
    const metrics = await run(oracle.q4_0.prompt, 16)
    assert.equal(metrics.variant, variant)
    assert.equal(metrics.sha256, hashes[variant])
    assert.equal(metrics.adapter.fallback, false)
    assert.equal(metrics.adapter.vendor, 'apple')
    checkPrompt(metrics, oracle.q4_0)
    // All three validated Chrome continuations in docs/evidence/scaling match.
    assert.deepEqual(metrics.ids, oracle.q4_0.steps.map(([id]) => id))
    assert.equal(metrics.text, '1, 2, 3, 4, 5, 6')
    assert.equal(requests.length, before)
    console.log('PASS', variant, metrics.variant, metrics.text)
    return metrics
  }
  const english = direct ? await count('q4_0') : await run(oracle.q4_0.prompt, 16)
  check(english, 'q4_0', oracle.q4_0)
  if (!browserOnly) assert.equal(english.ids[0], report.native.q4_0.ids[0])
  assert.equal(await page.locator('#first').textContent(), Math.round(english.ttftMs) + ' ms')
  assert.equal(await page.locator('#rate').textContent(), english.decodeTokensPerSecond.toFixed(1))
  assert.equal(await page.locator('#memory').textContent(), await page.evaluate(n => n.toLocaleString(), english.gpuBufferBytes))
  await page.screenshot({ path: direct ? 'artifacts/download.png' : 'artifacts/browser.png', fullPage: true })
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
    assert.equal(await page.textContent('#memory'), await page.evaluate(n => n.toLocaleString(), metrics.gpuBufferBytes))
    report.browser[name] = metrics
  }
  // Stop in flight, before the first sample. Use the UI handler even when
  // the whole prompt finishes faster than a Playwright click round trip.
  await page.fill('#prompt', oracle.q4_0.prompt)
  await page.fill('#max', '16')
  const index = await page.evaluate(() => {
    const submit = GPUQueue.prototype.submit
    GPUQueue.prototype.submit = function (...args) {
      submit.apply(this, args)
      GPUQueue.prototype.submit = submit
      document.querySelector('#stop').click()
    }
    return window.results.length
  })
  await page.click('#run')
  await page.waitForFunction(i => window.results.length > i, index)
  const interrupted = await page.evaluate(i => window.results[i], index)
  assert.equal(interrupted.reason, 'stopped')
  assert.equal(interrupted.prefill, 'batch')
  assert.equal(interrupted.submissions, 1)
  assert.equal(interrupted.dispatches['matmul.q4_0'], 24 * (interrupted.adapter.shaderF16 ? 2 : 7))
  assert.equal(interrupted.generated, 0)
  assert.equal(await page.textContent('#output'), '')
  report.browser.interrupted = interrupted
  const reset = await run(oracle.q4_0.prompt, 16)
  assert.deepEqual(reset.ids, english.ids)
  assert.equal(reset.text, english.text)
  assert.deepEqual(requests.slice(loaded), [])
  assert.deepEqual(faults, [])
  Object.assign(report.browser, {
    base: new URL(url).pathname, chrome: browser.version(), english, stopped, japanese, resetIds: reset.ids,
    requestsAfterLoad: requests.length - loaded, logs,
  })
  if (direct) {
    await page.waitForFunction(() => !document.querySelector('#notice').textContent.includes('Saving'))
    assert.match(await page.textContent('#notice'), /saved/)
    report.browser.committed = await page.textContent('#notice')
    await page.reload()
    await page.waitForSelector('#load:enabled')
    assert.equal(requests.length, loaded + 3)
    await page.evaluate(instrument)
    await page.selectOption('#model', 'q4_0')
    report.browser.reuse = await clickLoad(page, requests, checkpoints.q4_0, true)
    const cached = await count('q4_0')
    report.browser.models.q4_0 = { download: report.browser.download, cold: english, reuse: report.browser.reuse, cached }
    assert.deepEqual(cached.ids, english.ids)
    assert.equal(requests.length, loaded + 3)
    await page.click('#clear')
    await page.waitForSelector('#load:enabled')
    assert.match(await page.textContent('#notice'), /cleared/)
    await page.evaluate(() => {
      FileSystemFileHandle.prototype.createWritable = async () => {
        throw new DOMException('Full', 'QuotaExceededError')
      }
    })
    const remaining = await page.evaluate(async () => Array.fromAsync((await navigator.storage.getDirectory()).keys()))
    assert.deepEqual(remaining.sort(), ['3b', '1.5b'].map(v => `soku-${hashes[v]}.gguf`).sort())
    report.browser.quota = await clickLoad(page, requests, checkpoints.q4_0)
    await page.waitForFunction(() => !document.querySelector('#notice').textContent.includes('Saving'))
    assert.match(await page.textContent('#notice'), /download again/)
    const afterRetry = requests.length
    const memory = await run(oracle.q4_0.prompt, 16)
    assert.deepEqual(memory.ids, english.ids)
    assert.equal(requests.length, afterRetry)

    for (const checkpoint of Object.values(checkpoints).filter(c => c.files.length === 1)) await rejectCorruptCache(page, requests, checkpoint)
    assert.deepEqual(faults, [])
  }
  console.log('Browser', JSON.stringify(english))
}

await withDemo('/Soku/', e2e)
writeFileSync(direct ? 'artifacts/download.json' : 'artifacts/results.json', JSON.stringify(report, null, 2))
console.log('PASS', revision)
