import { once } from 'node:events'
import { createServer } from 'node:http'
import { createReadStream } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { chromium } from 'playwright-core'
import { checkpoints, filename } from '../../src/artifacts.js'
import { bundle } from './build.js'

export const model = 'models/' + filename('q4_0')

export async function withBrowser(arms, run) {
  const scripts = new Map()
  for (const arm of arms) scripts.set('/' + arm + '.js', await bundle(arm, true))
  const html = (await readFile('web/index.html', 'utf8'))
    .replace(/connect-src [^;]+;/, "connect-src 'self';")
  const css = await readFile('web/style.css')
  const server = createServer(({ url }, res) => {
    res.setHeader('Cache-Control', 'no-store')
    const checkpoint = Object.values(checkpoints).find(c => '/' + filename(c.variant) === url)
    if (checkpoint) {
      res.writeHead(200, { 'Content-Length': checkpoint.bytes, 'Content-Type': 'application/octet-stream' })
      const stream = createReadStream('models' + url, { highWaterMark: 1024 * 1024 })
      res.on('close', () => stream.destroy())
      stream.on('error', () => res.destroy()).pipe(res)
    } else if (scripts.has(url)) {
      res.writeHead(200, { 'Content-Type': 'text/javascript' }).end(scripts.get(url))
    } else if (url === '/style.css') {
      res.writeHead(200, { 'Content-Type': 'text/css' }).end(css)
    } else if (scripts.has(url + '.js')) {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }).end(html.replace('./app.js', url + '.js'))
    } else res.writeHead(404).end()
  }).listen(0, '127.0.0.1')
  await once(server, 'listening')
  let browser
  try {
    browser = await chromium.launch({ channel: 'chrome', headless: true })
    const context = await browser.newContext()
    const page = await context.newPage()
    const origin = 'http://127.0.0.1:' + server.address().port
    const errors = []
    page.on('pageerror', error => errors.push(error.message))
    page.on('request', req => {
      if (new URL(req.url()).origin !== origin || req.method() !== 'GET') errors.push('Unexpected request')
    })
    await run(page, origin, browser.version(), errors)
  } finally {
    await browser?.close()
    server.close()
  }
}

// Install before clicking. Start inference in the microtask observing Ready,
// before a Playwright round trip or waiting for the background save.
export function observe({ prompt, manual }) {
  const get = id => document.getElementById(id)
  get('prompt').value = prompt
  get('max').value = '16'
  performance.clearMarks()
  get(manual ? 'file' : 'load').addEventListener(manual ? 'change' : 'click',
    () => performance.mark('start'), { capture: true, once: true })
  const observer = new MutationObserver(() => {
    if (get('status').classList.contains('error')) window.fault = get('status').textContent
    if (get('status').textContent.startsWith('Ready')) {
      performance.mark('ready')
      window.atReady = get('notice').textContent
      get('run').click()
    }
  })
  observer.observe(get('status'), { childList: true })
  document.addEventListener('soku-result', ({ detail }) => {
    performance.mark('done')
    window.result = detail
    observer.disconnect()
  }, { once: true })
}
