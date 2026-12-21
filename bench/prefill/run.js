import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { platform, release } from 'node:os'
import { build } from 'esbuild'
import { api } from '../../src/native.js'
import { filename } from '../../src/artifacts.js'
import { withDemo } from '../../tests/smoke.js'

const command = (...args) => execFileSync(args[0], args.slice(1), { encoding: 'utf8' }).trim()
const verify = process.argv.includes('--verify')
const profile = process.argv.includes('--probe') ? 'probe' :
  process.argv.includes('--repeat') ? 'repeat' : 'prefill'
const dirty = command('git', 'status', '--porcelain', '--', 'bench', 'src', 'tests', 'package*.json')
if (!verify) assert.equal(dirty, '', 'Commit benchmark sources before measuring')
const system = {
  revision: command('git', 'rev-parse', 'HEAD'), dirty: Boolean(dirty),
  os: platform() + ' ' + release(), node: process.version,
  webgpu: JSON.parse(await readFile('node_modules/webgpu/package.json')).version,
}
if (platform() === 'darwin') {
  system.macOS = command('sw_vers', '-productVersion') + ' ' + command('sw_vers', '-buildVersion')
  system.graphics = JSON.parse(command('system_profiler', 'SPDisplaysDataType', '-json'))
    .SPDisplaysDataType.map(d => d._name)
}
const file = 'models/' + filename('q4_0')
const name = verify ? 'verify-prefill' : profile
const bundle = 'artifacts/' + name + '.mjs'
await mkdir('artifacts', { recursive: true })
await build({
  entryPoints: ['bench/prefill/workload.js'], bundle: true, format: 'esm', outfile: bundle,
  plugins: [{ name: 'prefill-layout', setup(builder) {
    builder.onResolve({ filter: /^\.\/qwen\.js$/ }, ({ importer }) => {
      if (importer === resolve('src/model.js')) return { path: resolve('bench/prefill/prepare.js') }
    })
  } }],
})

async function save(runtime, data) {
  const result = { system, runtime, ...data }
  const layout = data.config.weightLayout
  await writeFile('artifacts/' + name + '-' + layout + '-' + runtime + '.json', JSON.stringify(result) + '\n')
  console.log(runtime, layout, system.revision, data.config.adapter, verify ? data.summary : Object.keys(data.summary))
}
const { run } = await import('../../' + bundle)
const layouts = ['gguf', 'split']
const native = {}
for (const layout of layouts) {
  native[layout] = await run(api, () => readFile(file), verify, layout, profile)
  await save('native', native[layout])
}
await withDemo('/', async (browser, url) => {
  system.chrome = browser.version()
  const page = await browser.newPage()
  page.on('console', msg => console.log(msg.text()))
  await page.route(url, route => route.fulfill({ contentType: 'text/html', body: '<input type=file>' }))
  await page.route(url + 'workload.mjs', route =>
    route.fulfill({ contentType: 'text/javascript', path: bundle }))
  await page.goto(url)
  await page.setInputFiles('input', file)
  for (const layout of layouts) {
    const chrome = await page.evaluate(async ({ verify, layout, profile }) => {
      const { run } = await import('/workload.mjs')
      const file = document.querySelector('input').files[0]
      return run(navigator.gpu, async () => new Uint8Array(await file.arrayBuffer()), verify, layout, profile)
    }, { verify, layout, profile })
    await save('chrome', chrome)
    assert.deepEqual(native[layout].config.prompts, chrome.config.prompts)
  }
})
