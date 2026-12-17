import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { platform, release } from 'node:os'
import { build } from 'esbuild'
import { api } from '../src/native.js'
import { filename } from '../src/artifacts.js'
import { withDemo } from '../tests/smoke.js'
import { summarize } from './report.js'

const command = (...args) => execFileSync(args[0], args.slice(1), { encoding: 'utf8' }).trim()
const revision = command('git', 'rev-parse', 'HEAD')
assert.equal(command('git', 'status', '--porcelain', '--', 'bench', 'src', 'tests', 'package*.json'), '',
  'Commit benchmark sources before measuring')
const model = 'models/' + filename('q4_0')
const system = { revision, os: platform() + ' ' + release(), node: process.version,
  webgpu: JSON.parse(await readFile('node_modules/webgpu/package.json')).version }
if (platform() === 'darwin') {
  system.macOS = command('sw_vers', '-productVersion') + ' ' + command('sw_vers', '-buildVersion')
  const displays = JSON.parse(command('system_profiler', 'SPDisplaysDataType', '-json'))
  system.graphics = displays.SPDisplaysDataType.map(d => d._name)
}
await mkdir('artifacts', { recursive: true })
// One identical, private module for both runtimes. Only redirect the
// prepare import in model.js. The experiment imports the real qwen.js.
await build({
  entryPoints: ['bench/workload.js'], bundle: true, format: 'esm', outfile: 'artifacts/workload.mjs',
  plugins: [{ name: 'instrument', setup(build) {
    build.onResolve({ filter: /^\.\/qwen\.js$/ }, ({ importer }) => {
      if (importer === resolve('src/model.js')) return { path: resolve('bench/prepare.js') }
    })
  } }],
})

async function collect(runtime, run) {
  const result = { system, runtime, pairs: [] }
  const variants = ['baseline', 'split', 'control']
  for (let i = 0; i <= 7; i++) {
    const order = i % 2 ? [...variants] : variants.toReversed()
    // Rotate the control through the three slots, preserving alternating A/B.
    order.splice(order.indexOf('control'), 1)
    order.splice(i % 3, 0, 'control')
    const trial = {}
    for (const variant of order) {
      console.log(runtime, i || 'warmup', variant)
      const { config, ...data } = await run(variant)
      result.config ??= config
      assert.deepEqual(config, result.config)
      trial[variant] = data
    }
    if (i) result.pairs.push(trial)
    else result.warmup = trial
    await writeFile('artifacts/' + runtime + '.json', JSON.stringify(result, null, 2) + '\n')
  }
  const summary = summarize(result)
  await writeFile('artifacts/' + runtime + '-summary.json', JSON.stringify(summary, null, 2) + '\n')
  console.log(runtime, result.config.adapter, summary.generation.short)
  return result
}

const { run } = await import('../artifacts/workload.mjs')
const native = await collect('native', variant => run(api, () => readFile(model), variant))
await withDemo('/', async (browser, url) => {
  system.chrome = browser.version()
  const page = await browser.newPage()
  await page.route(url, route => route.fulfill({ contentType: 'text/html', body: '<input type=file>' }))
  await page.route(url + 'workload.mjs', route =>
    route.fulfill({ contentType: 'text/javascript', path: 'artifacts/workload.mjs' }))
  await page.goto(url)
  await page.setInputFiles('input', model)
  const chrome = await collect('browser', variant => page.evaluate(async variant => {
    const { run } = await import('/workload.mjs')
    const file = document.querySelector('input').files[0]
    return run(navigator.gpu, async () => new Uint8Array(await file.arrayBuffer()), variant)
  }, variant))
  for (const [name, data] of Object.entries(native.warmup.baseline.generation))
    console.log(name, 'matching native/browser predictions:',
      String(data.ids) === String(chrome.warmup.baseline.generation[name].ids))
})
