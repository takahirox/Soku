import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { platform, release } from 'node:os'
import { resolve } from 'node:path'
import { build } from 'esbuild'
import { filename } from '../../src/artifacts.js'
import { api } from '../../src/native.js'
import { withDemo } from '../../tests/smoke.js'

const command = (...args) => execFileSync(args[0], args.slice(1), { encoding: 'utf8' }).trim()
const verify = process.argv.includes('--verify')
const q8 = process.argv.includes('--q8')
const fusion = process.argv.includes('--fusion')
const integrated = process.argv.includes('--integrated')
const experiment = fusion ? 'fusion' : q8 ? 'q8' : 'decode'
const prepare = experiment === 'decode' ? 'prefill' : experiment
const name = (verify ? 'verify-' : '') + experiment
const dirty = command('git', 'status', '--porcelain', '--', 'bench', 'src', 'tests', 'scripts', 'package*.json')
if (!verify) assert.equal(dirty, '', 'Commit sources before timing')
const system = {
  revision: command('git', 'rev-parse', 'HEAD'), dirty: Boolean(dirty),
  os: platform() + ' ' + release(), node: process.version,
  dawnPackage: JSON.parse(await readFile('node_modules/webgpu/package.json')).version,
}
if (platform() === 'darwin') {
  system.macOS = command('sw_vers', '-productVersion') + ' ' + command('sw_vers', '-buildVersion')
  system.graphics = JSON.parse(command('system_profiler', 'SPDisplaysDataType', '-json'))
    .SPDisplaysDataType.map(d => d._name)
}
const bundle = 'artifacts/' + name + '.mjs'
await mkdir('artifacts', { recursive: true })
await build({
  entryPoints: ['bench/' + experiment + '/workload.js'], bundle: true, format: 'esm', outfile: bundle,
  plugins: [{ name: 'decode-layout', setup(builder) {
    builder.onResolve({ filter: /^\.\/qwen\.js$/ }, ({ importer }) => {
      if (importer === resolve('src/model.js')) return { path: resolve('bench/' + prepare + '/prepare.js') }
    })
  } }],
})
const configs = [['q4_0', 'split'], ['q4_0', 'gguf']]
if (verify && experiment === 'decode') configs.push(['fp16', 'gguf'])
const file = variant => 'models/' + filename(variant)
async function suite(runtime, run, tail, requests) {
  const report = { system, runtime, models: {} }
  console.log(runtime, system.revision)
  for (const [variant, layout] of configs) {
    const key = variant + '-' + layout
    const result = report.models[key] = await run(variant, layout)
    if (fusion) console.log(key, result.config.adapter, verify ? 'verified' : result.summary.microUs)
    else if (q8) console.log(key, result.config.adapter, verify ? 'verified' : result.summary.short.default.decodeTokensPerSecond)
    else console.log(key, result.config.adapter, verify ? 'verified' : Object.values(result.cases)
      .map(c => (c.fixed ?? c.greedy).summary.decodeTokensPerSecond))
  }
  if (experiment === 'decode') report.tail = await tail()
  const adapter = report.models['q4_0-split'].config.adapter
  if (report.tail) assert.deepEqual(report.tail.adapter, adapter)
  for (const model of Object.values(report.models)) assert.deepEqual(model.config.adapter, adapter)
  if (requests) {
    report.inferenceRequests = requests.length
    assert.equal(requests.length, 0)
  }
  await writeFile('artifacts/' + name + '-' + runtime + '.json', JSON.stringify(report) + '\n')
  console.log('PASS', runtime, verify ? report.tail?.result.results.length ?? 'verified' : 'paired timings')
}

const workload = await import('../../' + bundle)
await suite('native', (variant, layout) =>
  workload.run(api, () => readFile(file(variant)), verify, variant, layout, integrated), () => workload.tail(api, verify))
await withDemo('/', async (browser, url) => {
  system.chrome = browser.version()
  const page = await browser.newPage()
  await page.route(url, route => route.fulfill({ contentType: 'text/html', body: '<input type=file>' }))
  await page.route(url + 'workload.mjs', route =>
    route.fulfill({ contentType: 'text/javascript', path: bundle }))
  await page.goto(url)
  await page.evaluate(async () => { window.workload = await import('/workload.mjs') })
  const requests = []
  page.on('request', request => requests.push(request.method()))
  page.on('websocket', () => requests.push('websocket'))
  await suite('chrome', async (variant, layout) => {
    await page.setInputFiles('input', file(variant))
    return page.evaluate(({ verify, variant, layout, integrated }) => {
      const file = document.querySelector('input').files[0]
      return window.workload.run(navigator.gpu, async () => new Uint8Array(await file.arrayBuffer()),
        verify, variant, layout, integrated)
    }, { verify, variant, layout, integrated })
  }, () => page.evaluate(verify => window.workload.tail(navigator.gpu, verify), verify), requests)
})
