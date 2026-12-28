import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, mkdirSync, readFileSync, renameSync, statSync } from 'node:fs'
import { dirname } from 'node:path'
import { pinsFor } from './pins.js'
import pins from './package.json' with { type: 'json' }

const modules = 'bench/compare/node_modules/'
const ort = 'ort-wasm-simd-threaded.asyncify'
const modulesByRoute = {
  '/wllama.js': '@wllama/wllama/esm/index.js',
  '/wllama.wasm': '@wllama/wllama/esm/wasm/wllama.wasm',
  '/webllm.js': '@mlc-ai/web-llm/lib/index.js',
  '/transformers.js': '@huggingface/transformers/dist/transformers.min.js',
  ['/' + ort + '.mjs']: 'onnxruntime-web/dist/' + ort + '.mjs',
  ['/' + ort + '.wasm']: 'onnxruntime-web/dist/' + ort + '.wasm',
}

export async function prepare(size = '0.5', { ggufOnly = false, sources = pinsFor(size) } = {}) {
  const files = new Map()
  const versions = {}
  for (const name of [...Object.keys(pins.dependencies), 'onnxruntime-web']) {
    versions[name] = JSON.parse(readFileSync(modules + name + '/package.json')).version
    if (pins.dependencies[name]) assert.equal(versions[name], pins.dependencies[name])
  }
  for (const [url, module] of Object.entries(modulesByRoute)) files.set(url, modules + module)
  const artifacts = {}
  const directory = size === '0.5' ? 'models/compare/' : 'models/compare/' + size + '/'
  for (const [key, { source, sha256 }] of Object.entries(sources)) {
    const [group, name] = key.split('/')
    if (ggufOnly && group !== 'gguf') continue
    const path = group === 'gguf' ? 'models/' + name : directory + key
    const route = group === 'gguf' ? '/model.gguf' : '/' + key.replace(/^mlc\//, 'mlc/resolve/local/')
    const cached = existsSync(path)
    const input = cached ? path : path + '.part'
    let downloadMs = 0
    if (!cached) {
      mkdirSync(dirname(path), { recursive: true })
      console.log('Downloading', key)
      const start = performance.now()
      execFileSync('curl', ['-fsSL', '--retry', '2', '-o', input, source])
      downloadMs = performance.now() - start
    }
    const hash = createHash('sha256')
    for await (const chunk of createReadStream(input)) hash.update(chunk)
    assert.equal(hash.digest('hex'), sha256, 'SHA-256 mismatch for ' + input)
    if (!cached) renameSync(input, path)
    files.set(route, path)
    artifacts[key] = { source, sha256, bytes: statSync(path).size, cached, downloadMs }
  }
  return { versions, artifacts, files }
}
