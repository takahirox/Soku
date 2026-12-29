import { createServer } from 'node:http'
import { once } from 'node:events'
import { createReadStream, statSync } from 'node:fs'
import { basename, extname } from 'node:path'
import { chromium } from 'playwright-core'
import { build } from 'esbuild'

export async function withChrome(files, run, previous) {
  const { outputFiles } = await build({
    entryPoints: { browser: 'bench/compare/browser.js', soku: 'src/model.js', ...(previous && { previous }) }, outdir: 'artifacts',
    bundle: true, format: 'esm', write: false,
  })
  const server = createServer((req, res) => {
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin')
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp')
    res.setHeader('Content-Security-Policy', "default-src 'self' blob: 'unsafe-eval'; connect-src 'self' blob:")
    if (req.url === '/') return res.end('<!doctype html><title>Soku comparison</title>')
    const bundle = outputFiles.find(file => '/' + basename(file.path) === req.url)
    if (bundle) {
      res.setHeader('Content-Type', 'text/javascript')
      return res.end(bundle.contents)
    }
    const path = files.get(req.url.split('?')[0])
    if (!path) return res.writeHead(404).end()
    const mime = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
      '.json': 'application/json' }
    res.setHeader('Content-Type', mime[extname(path)] ?? 'application/octet-stream')
    res.setHeader('Content-Length', statSync(path).size)
    createReadStream(path).pipe(res)
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  let browser
  try {
    browser = await chromium.launch({ channel: 'chrome', headless: true })
    await run(browser, 'http://127.0.0.1:' + server.address().port)
  } finally {
    await browser?.close()
    server.close()
  }
}

// Keep each engine in an isolated context. Only the scheduled page runs.
export async function openEngine(browser, origin, name, config, ggufPath) {
  const result = { name, observations: [], inferenceRequests: 0 }
  const page = await browser.newPage({ serviceWorkers: 'block' })
  let inference = false
  async function evaluate(fn, arg) {
    const timeout = setTimeout(() => page.close().catch(() => {}), 120_000)
    try { return await page.evaluate(fn, arg) }
    finally { clearTimeout(timeout) }
  }
  function fail(error) {
    result.error = error.message.split('\n')[0].replace(/https?:\/\/\S+/g, '[URL]').slice(0, 350)
    console.error(name, result.error)
  }
  try {
    await page.context().route('**/*', route => {
      if (inference) result.inferenceRequests++
      return new URL(route.request().url()).origin === origin && !inference ? route.continue() : route.abort()
    })
    await page.context().routeWebSocket('**/*', ws => {
      result.inferenceRequests++
      ws.close()
    })
    page.on('requestfailed', request => {
      const url = new URL(request.url())
      if (url.origin === origin && url.protocol === 'http:')
        (result.failedRequests ??= []).push({ path: url.pathname, error: request.failure()?.errorText })
    })
    await page.goto(origin)
    if (name === 'wllama' || name === 'soku') {
      await page.evaluate(() => {
        const input = document.createElement('input')
        input.type = 'file'
        input.multiple = true
        document.body.append(input)
      })
      await page.setInputFiles('input', ggufPath)
    }
    const setup = await evaluate(async ({ name, config }) => {
      window.bench = await import('/browser.js')
      return window.bench.init(name, config)
    }, { name, config })
    Object.assign(result, setup)
    inference = true
  } catch (error) { fail(error) }
  return {
    result,
    async trial(workload, fixture, sequence, warmup) {
      if (result.error) return
      try {
        const observation = await evaluate(input => window.bench.trial(input), fixture)
        result.observations.push({ workload, sequence, warmup, ...observation })
      } catch (error) {
        fail(error)
        result.failedTrial = { workload, sequence, warmup }
      }
    },
    async finish() {
      try {
        if (!result.error) result.devices = await evaluate(() => window.bench.backend())
      } catch (error) { fail(error) }
      await page.close()
    },
  }
}
