import assert from 'node:assert/strict'
import { hashes } from '../src/artifacts.js'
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
    if (mode === 'cancel' || mode === 'device') {
      return new Promise((_, reject) => options.signal.addEventListener('abort', () => {
        window.aborted = true
        reject(options.signal.reason)
      }))
    }
    if (mode === 'short') return new Response('GGUF')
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
      if (mode === 'hold') {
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

await withBrowser(['A', 'B', 'AB'], async (page, origin, version, errors) => {
  console.log('Chrome', version)
  const entries = () => page.evaluate(async () => Array.fromAsync((await navigator.storage.getDirectory()).keys()))
  const notice = () => page.textContent('#notice')
  const counts = () => page.evaluate(() => window.counts)
  async function begin(arm, mode) {
    await page.goto(origin + '/' + arm)
    await page.waitForSelector('#load:enabled')
    await page.selectOption('#model', 'q4_0')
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
  assert.deepEqual(errors, [])
})
