import assert from 'node:assert/strict'
import { once } from 'node:events'
import { readdir } from 'node:fs/promises'
import { chromium } from 'playwright-core'
import { serve } from '../scripts/serve.js'
import { modelURL } from '../web/checkpoint.js'

const assets = ['app.js', 'index.html', 'style.css']
const download = modelURL.replace('/resolve/', '/blob/')
const policy = "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; connect-src https://huggingface.co https://us.aws.cdn.hf.co; base-uri 'none'; form-action 'none'"

// Never write a signed CDN redirect URL to a test report.
function safeURL(url) {
  return url.split('?')[0]
}

export async function withDemo(base, test) {
  // Pages serves static files without the local server's security headers.
  const server = base === '/' ? serve(0) : serve(0, base, {})
  await once(server, 'listening')
  let browser
  try {
    browser = await chromium.launch({ channel: 'chrome', headless: true })
    await test(browser, 'http://127.0.0.1:' + server.address().port + base)
  } finally {
    await browser?.close()
    server.close()
  }
}

export async function openDemo(browser, url, unsupported = false) {
  const page = await browser.newPage({ viewport: { width: 1080, height: 960 } })
  const faults = [], requests = [], logs = []
  page.on('pageerror', error => faults.push(error.message))
  page.on('console', msg => {
    const message = msg.text().replace(/https:\/\/[^\s]+/g, safeURL)
    logs.push(msg.type() + ' ' + message)
    if (msg.type() === 'error') faults.push(message)
  })
  page.on('websocket', socket => faults.push('Unexpected websocket ' + socket.url()))
  page.on('request', request => requests.push(safeURL(request.url())))
  page.on('requestfailed', request => faults.push('Failed ' + safeURL(request.url())))
  page.on('response', response => {
    if (!response.ok() && response.status() !== 302) faults.push(response.status() + ' ' + safeURL(response.url()))
  })
  if (unsupported) await page.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: undefined }))
  const document = await page.goto(url)
  await page.locator('#file:enabled, #status.error').waitFor()
  assert.deepEqual(faults, [])
  assert.deepEqual([...requests].sort(), [url, url + 'app.js', url + 'style.css'])
  assert.equal(await page.locator('meta[http-equiv="Content-Security-Policy"]').getAttribute('content'), policy)
  assert.equal(document.headers()['content-security-policy'],
    new URL(url).pathname === '/' ? policy + "; frame-ancestors 'none'" : undefined)
  for (const selector of ['#load', '#clear', '.file', '#file', '#prompt', '#run', '.model a'])
    assert.ok(await page.locator(selector).isVisible(), selector)
  assert.match(await page.locator('#load').textContent(), /429 MB/)
  assert.equal(await page.isEnabled('#load'), await page.isEnabled('#file'))
  assert.equal(await page.locator('.model a').getAttribute('href'), download)
  assert.equal(await page.locator('#file').getAttribute('accept'), '.gguf')
  assert.ok(await page.locator('#run').isDisabled())
  if (unsupported) {
    assert.match(await page.locator('#status').textContent(), /WebGPU unavailable/)
    assert.ok(await page.locator('#file').isDisabled())
    assert.ok(await page.isDisabled('#load'))
    await page.evaluate(() => document.querySelector('#load').click())
    assert.equal(requests.length, 3)
  }
  return { page, faults, requests, logs }
}

// Failure paths run on CI without a GPU or access to the model server.
async function failures(browser, url) {
  const page = await browser.newPage()
  await page.addInitScript(() => {
    window.adapters = 0
    Object.defineProperty(navigator, 'gpu', { value: { requestAdapter: async () => {
      window.adapters++
      return {}
    } } })
  })
  let attempts = 0
  let pending
  await page.route(modelURL, route => {
    attempts++
    if (attempts === 1) { pending = route; return }
    if (attempts === 2) return route.fulfill({ status: 503 })
    if (attempts === 3) return route.abort()
    return route.fulfill({ body: 'GGUF' })
  })
  await page.goto(url)
  await Promise.all([page.waitForRequest(modelURL), page.click('#load')])
  assert.ok(await page.isDisabled('#load') && await page.isDisabled('#file') && await page.isDisabled('#clear'))
  await page.dispatchEvent('#load', 'click')
  await page.click('#cancel')
  await page.waitForSelector('#load:enabled')
  await pending.abort()
  assert.match(await page.textContent('#status'), /cancelled/)
  assert.equal(attempts, 1)
  for (const expected of [/HTTP 503/, /connection/, /Incomplete model/]) {
    await page.click('#load')
    await page.waitForSelector('#load:enabled')
    assert.match(await page.textContent('#status'), expected)
    assert.ok(await page.isEnabled('#file') && await page.isDisabled('#run') && await page.isHidden('#cancel'))
  }
  assert.equal(attempts, 4)
  const rootEntries = await page.evaluate(async () => Array.fromAsync((await navigator.storage.getDirectory()).keys()))
  assert.deepEqual(rootEntries, [])
  await page.setInputFiles('#file', { name: 'bad.gguf', mimeType: 'application/octet-stream',
    buffer: Buffer.from('GGUF' + 'x'.repeat(32)) })
  await page.waitForSelector('#load:enabled')
  assert.match(await page.textContent('#status'), /SHA-256 mismatch/)
  assert.equal(await page.evaluate(() => window.adapters), 1, 'invalid data must not reach GPU initialization')
  console.log('PASS cancel, duplicate click, retry, HTTP, network, truncation and manual integrity')
}

if (import.meta.main) {
  const files = await readdir('dist/web', { withFileTypes: true })
  assert.deepEqual(files.map(file => file.name).sort(), assets)
  assert.ok(files.every(file => file.isFile()))
  for (const base of ['/', '/Soku/']) {
    await withDemo(base, async (browser, url) => {
      const { page } = await openDemo(browser, url)
      console.log('PASS', browser.version(), base, assets.join(' '), await page.locator('#status').textContent())
      if (base === '/Soku/') {
        await openDemo(browser, url, true)
        console.log('PASS unsupported WebGPU')
        await failures(browser, url)
      }
    })
  }
}
