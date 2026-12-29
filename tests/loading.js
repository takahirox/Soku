import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { load } from '../src/model.js'
import { checkpoints, hashes } from '../src/artifacts.js'
import { model, withBrowser } from '../bench/loading/browser.js'

const name = `soku-${hashes.q4_0}.gguf`

// Inject failures around real OPFS, WebGPU and the loopback model stream.
function instrument(mode) {
  window.counts = { fetches: 0, writes: 0, devices: 0, closed: 0, buffers: 0 }
  window.hold = Promise.withResolvers()
  window.io = Promise.withResolvers()
  const fetch = window.fetch
  window.fetch = async (url, options) => {
    counts.fetches++
    io.resolve()
    if (mode === 'cancel' || mode === 'device' || mode === 'retryShort' && counts.fetches === 1) {
      return new Promise((_, reject) => options.signal.addEventListener('abort', () => {
        window.aborted = true
        reject(options.signal.reason)
      }))
    }
    if (mode === 'short' || mode === 'retryShort') return new Response('GGUF')
    const response = await fetch(url, options)
    if (mode !== 'corrupt') return response
    let first = true
    return new Response(response.body.pipeThrough(new TransformStream({
      transform(chunk, controller) {
        if (first && chunk.length > 8) { chunk[8] ^= 1; first = false }
        controller.enqueue(chunk)
      },
    })))
  }
  const request = GPUAdapter.prototype.requestDevice
  GPUAdapter.prototype.requestDevice = async function (...args) {
    if (mode === 'device') {
      await io.promise
      throw Error('Device request failed during I/O')
    }
    if (window.constrained) throw Error('Insufficient WebGPU memory')
    const device = await request.apply(this, args)
    counts.devices++
    const destroy = device.destroy.bind(device)
    device.destroy = () => { counts.closed++; destroy() }
    const create = device.createBuffer.bind(device)
    device.createBuffer = options => {
      counts.buffers++
      if (!performance.getEntriesByName('parsed').length) window.violation = true
      return create(options)
    }
    return device
  }
  const open = FileSystemFileHandle.prototype.createWritable
  FileSystemFileHandle.prototype.createWritable = async function (...args) {
    counts.writes++
    if (!performance.getEntriesByName('verified').length) window.violation = true
    if (mode === 'denied') throw new DOMException('Denied', 'NotAllowedError')
    const writer = await open.apply(this, args)
    const close = writer.close.bind(writer)
    writer.close = async () => {
      if (mode === 'hold' && !window.waiting) {
        window.waiting = true
        await hold.promise
      }
      if (mode === 'incomplete') await writer.truncate(32)
      return close()
    }
    if (mode === 'quota') writer.write = async () => { throw new DOMException('Full', 'QuotaExceededError') }
    return writer
  }
}

// Isolate the variant check from transfer length. Even a valid official
// GGUF must be rejected before persistence or GPU access for a different size.
for (const expectedVariant of ['1.5b', '3b']) {
  await assert.rejects(load({ requestAdapter: assert.fail }, () => readFile(model), undefined,
    { expectedVariant, onVerified: assert.fail }), /SHA-256 mismatch/)
}
console.log('PASS wrong official model rejected before save or device request')

await withBrowser(['A', 'B', 'AB'], async (page, origin, version, errors) => {
  console.log('Chrome', version)
  page.setDefaultTimeout(120000)
  const entries = () => page.evaluate(async () => Array.fromAsync((await navigator.storage.getDirectory()).keys()))
  const notice = () => page.textContent('#notice')
  const counts = () => page.evaluate(() => window.counts)
  async function begin(arm, mode, variant = 'q4_0') {
    await page.goto(origin + '/' + arm)
    await page.waitForSelector('#load:enabled')
    await page.selectOption('#model', variant)
    await page.click('#clear')
    await page.waitForSelector('#load:enabled')
    assert.deepEqual(await entries(), [])
    await page.evaluate(instrument, mode)
    await page.click('#load')
    await page.dispatchEvent('#load', 'click')
  }
  async function finished(ready) {
    await page.waitForSelector('#load:enabled')
    assert.equal(await page.isEnabled('#run'), ready, await page.textContent('#status'))
    assert.equal(await page.evaluate(() => !!window.violation), false)
    assert.deepEqual(errors, [])
  }
  for (const mode of ['short', 'corrupt', 'cancel', 'device']) {
    await begin(mode === 'corrupt' ? 'AB' : 'B', mode)
    if (mode === 'cancel') {
      await page.waitForFunction(() => counts.devices && counts.fetches)
      await page.click('#cancel')
    }
    await finished(false)
    assert.match(await page.textContent('#status'), {
      short: /Incomplete/, corrupt: /SHA-256 mismatch/, cancel: /cancelled/, device: /Device request failed/,
    }[mode])
    if (mode === 'device' || mode === 'cancel') assert.equal(await page.evaluate(() => window.aborted), true)
    const expected = mode === 'device' ? 0 : 1
    assert.deepEqual(await counts(), { fetches: 1, writes: 0, devices: expected, closed: expected, buffers: 0 })
    assert.deepEqual(await entries(), [])
    console.log('PASS', mode, 'no upload or retained device')
  }
  for (const { variant, size, bytes } of Object.values(checkpoints).filter(c => c.files.length === 1)) {
    await begin('A', 'retryShort', variant)
    await page.waitForSelector('#cancel:visible')
    assert.equal(await page.locator('#progress').evaluate(bar => bar.max), bytes)
    assert.ok((await page.textContent('#status')).startsWith(`Downloading ${size}B`))
    await page.click('#cancel')
    await finished(false)
    assert.match(await page.textContent('#status'), /cancelled/)
    await page.click('#load')
    await finished(false)
    assert.ok((await page.textContent('#status')).includes(`Received 4 of ${bytes} bytes`))
    assert.deepEqual(await counts(), { fetches: 2, writes: 0, devices: 0, closed: 0, buffers: 0 })
    assert.deepEqual(await entries(), [])
    console.log('PASS', variant, 'cancel and truncated retry before GPU setup')
  }
  for (const mode of ['denied', 'quota', 'incomplete']) {
    await begin('A', mode)
    await finished(true)
    await page.waitForFunction(() => document.getElementById('notice').textContent.includes('unavailable'))
    assert.deepEqual(await entries(), [])
    assert.equal((await counts()).writes, 1)
    assert.ok((await counts()).buffers > 0)
    console.log('PASS', mode, 'memory only')
  }
  for (const action of ['clear', 'load', 'pagehide']) {
    await begin('A', 'hold')
    await finished(true)
    await page.waitForFunction(() => window.waiting)
    assert.match(await notice(), /Saving/)
    // Chromium can also expose its own swap file while the writer is open.
    const pending = await entries()
    assert.ok(pending.includes(name + '.part') && !pending.includes(name))
    if (action === 'pagehide') {
      await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pagehide')))
    } else {
      await page.click('#' + action)
      assert.ok(await page.isDisabled('#load'))
    }
    await page.evaluate(() => hold.resolve())
    await finished(true)
    if (action === 'pagehide')
      await page.waitForFunction(() => document.getElementById('notice').textContent.includes('unavailable'))
    assert.match(await notice(), { clear: /cleared/, load: /verified browser cache/, pagehide: /unavailable/ }[action])
    assert.deepEqual(await entries(), action === 'load' ? [name] : [])
    const stats = await counts()
    assert.equal(stats.writes, 1)
    assert.equal(stats.fetches, 1)
    assert.equal(stats.devices - stats.closed, 1)
    console.log('PASS duplicate and pending', action)
  }
  // A newly selected manual model owns the notice area.
  await begin('A', 'hold')
  await finished(true)
  await page.waitForFunction(() => window.waiting)
  await page.setInputFiles('#file', model)
  await finished(true)
  await page.evaluate(() => hold.resolve())
  await page.waitForFunction(() => performance.getEntriesByName('commit').length)
  assert.equal(await notice(), '')
  assert.deepEqual(await entries(), [name])
  console.log('PASS old save cannot overwrite a manual load notice')

  // Navigate away with the temporary writer still open. A new document
  // must never read that file or auto-fetch a replacement.
  await begin('A', 'hold')
  await finished(true)
  await page.waitForFunction(() => window.waiting)
  await page.reload()
  await page.waitForSelector('#load:enabled')
  assert.ok(!(await entries()).includes(name))
  assert.ok(await page.isDisabled('#run'))
  await page.selectOption('#model', 'q4_0')
  await page.evaluate(instrument, 'retry')
  await page.click('#load')
  await finished(true)
  await page.waitForFunction(() => document.getElementById('notice').textContent.includes('saved'))
  assert.deepEqual(await entries(), [name])
  assert.equal((await counts()).fetches, 1)
  console.log('PASS reload during write and explicit retry')
  // A is the shipping coordinator, with loopback GGUFs and performance marks.
  // Keep the 3B writer open while generating and switching away. Another
  // document requesting 3B must wait, while 1.5B can publish independently.
  const large = `soku-${hashes['3b']}.gguf`
  const medium = `soku-${hashes['1.5b']}.gguf`
  await page.click('#clear')
  await finished(true)
  await begin('A', 'hold', '3b')
  await finished(true)
  await page.waitForFunction(() => window.waiting)
  assert.deepEqual(await page.locator('#progress').evaluate(bar => [bar.value, bar.max]),
    [checkpoints['3b'].bytes, checkpoints['3b'].bytes])
  assert.ok((await entries()).includes(large + '.part'))
  await page.fill('#prompt', 'Count from 1 to 20, separated by commas.')
  await page.fill('#max', '16')
  await page.evaluate(() => {
    document.addEventListener('soku-result', e => { window.generated = e.detail.variant }, { once: true })
    document.querySelector('#run').click()
    window.blocked = ['model', 'load', 'clear', 'file'].every(id => document.getElementById(id).disabled)
  })
  await finished(true)
  assert.equal(await page.evaluate(() => window.blocked && window.generated), '3b')
  assert.match(await notice(), /Saving/)

  const tab = await page.context().newPage()
  tab.setDefaultTimeout(120000)
  tab.on('pageerror', error => errors.push(error.message))
  await tab.goto(origin + '/A')
  await tab.waitForSelector('#load:enabled')
  await tab.evaluate(instrument, 'reuse')
  await tab.click('#load')
  await page.waitForFunction(async key => (await navigator.locks.query()).pending.some(lock => lock.name === key), large)
  assert.equal(await tab.evaluate(() => counts.fetches), 0)

  await page.selectOption('#model', '1.5b')
  assert.ok(await page.isDisabled('#run'))
  assert.equal(await page.textContent('#loaded'), '')
  assert.equal(await page.textContent('#output'), '')
  assert.equal((await counts()).closed, 1)
  await page.evaluate(async key => {
    document.querySelector('form').requestSubmit()
    const root = await navigator.storage.getDirectory()
    await root.getFileHandle(key + '.part', { create: true })
  }, medium)
  assert.equal(await page.textContent('#status'), 'Load a model to begin.')
  await page.click('#load')
  await finished(true)
  await page.waitForFunction(() => document.querySelector('#notice').textContent.includes('saved'))
  assert.match(await page.textContent('#status'), /Ready · Qwen2.5-1.5B/)
  assert.equal((await counts()).fetches, 2)
  assert.ok((await entries()).includes(medium))
  assert.ok(!(await entries()).includes(medium + '.part'))
  assert.ok((await entries()).includes(large + '.part'))
  await page.selectOption('#model', 'q4_0')
  assert.equal((await counts()).closed, 2)
  await page.evaluate(() => hold.resolve())
  await tab.waitForSelector('#load:enabled')
  assert.match(await tab.textContent('#notice'), /verified browser cache/)
  assert.match(await tab.textContent('#status'), /Ready · Qwen2.5-3B/)
  assert.equal(await tab.evaluate(() => counts.fetches), 0)
  assert.equal(await notice(), '')
  assert.deepEqual((await entries()).sort(), [large, medium].sort())
  await tab.close()
  console.log('PASS concurrent tabs, per-model locks, switching during save and GPU release')

  // Fail device creation after a valid cached read. A smaller model must
  // require explicit selection and reuse only its own verified bytes.
  await page.selectOption('#model', '3b')
  await page.evaluate(() => { window.constrained = true })
  await page.click('#load')
  await finished(false)
  assert.match(await page.textContent('#status'), /smaller model/)
  assert.equal(await page.inputValue('#model'), '3b')
  await page.evaluate(() => { window.constrained = false })
  await page.selectOption('#model', '1.5b')
  await page.click('#load')
  await finished(true)
  assert.match(await notice(), /verified browser cache/)
  assert.equal((await counts()).fetches, 2)
  await page.click('#clear')
  await finished(true)
  assert.deepEqual(await entries(), [large])
  console.log('PASS constrained device, explicit smaller retry and isolated clear')
  assert.deepEqual(errors, [])
})
