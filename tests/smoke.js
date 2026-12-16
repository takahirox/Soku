import assert from 'node:assert/strict'
import { once } from 'node:events'
import { readdir } from 'node:fs/promises'
import { chromium } from 'playwright-core'
import { serve } from '../scripts/serve.js'

const assets = ['app.js', 'index.html', 'style.css']
const download = 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_0.gguf'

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
    logs.push(msg.type() + ' ' + msg.text())
    if (msg.type() === 'error') faults.push(msg.text())
  })
  page.on('websocket', socket => faults.push('Unexpected websocket ' + socket.url()))
  page.on('request', request => requests.push(request.url()))
  page.on('requestfailed', request => faults.push('Failed ' + request.url()))
  page.on('response', response => {
    if (!response.ok()) faults.push(response.status() + ' ' + response.url())
  })
  if (unsupported) await page.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: undefined }))
  await page.goto(url)
  await page.locator('#file:enabled, #status.error').waitFor()
  assert.deepEqual(faults, [])
  assert.deepEqual([...requests].sort(), [url, url + 'app.js', url + 'style.css'])
  const policy = await page.locator('meta[http-equiv="Content-Security-Policy"]').getAttribute('content')
  assert.match(policy, /connect-src 'none';/)
  assert.match(policy, /form-action 'none'/)
  for (const selector of ['.file', '#file', '#prompt', '#run', '.model a'])
    assert.ok(await page.locator(selector).isVisible(), selector)
  assert.equal(await page.locator('.model a').getAttribute('href'), download)
  assert.equal(await page.locator('#file').getAttribute('accept'), '.gguf')
  assert.ok(await page.locator('#run').isDisabled())
  if (unsupported) {
    assert.match(await page.locator('#status').textContent(), /WebGPU unavailable/)
    assert.ok(await page.locator('#file').isDisabled())
  }
  return { page, faults, requests, logs }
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
      }
    })
  }
}
