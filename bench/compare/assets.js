import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, mkdirSync, readFileSync, renameSync, statSync } from 'node:fs'
import { dirname } from 'node:path'
import { filename, hashes } from '../../src/artifacts.js'
import digests from './hashes.json' with { type: 'json' }
import pins from './package.json' with { type: 'json' }

const modules = 'bench/compare/node_modules/'
const gguf = filename('q4_0')
const sources = {
  gguf: 'Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67',
  mlc: 'mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/resolve/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad',
  onnx: 'onnx-community/Qwen2.5-0.5B-Instruct/resolve/22942cb7d7ba4cc81bb4673549ca4d4614469b5e',
}
const library = 'https://raw.githubusercontent.com/mlc-ai/binary-mlc-llm-libs/b8abdcc3cf23f1ad9ad72c865377d246961ffdc4/web-llm-models/v0_2_87/base/Qwen2-0.5B-Instruct-q4f16_1_cs1k-webgpu.wasm'
const ort = 'ort-wasm-simd-threaded.asyncify'
const modulesByRoute = {
  '/wllama.js': '@wllama/wllama/esm/index.js',
  '/wllama.wasm': '@wllama/wllama/esm/wasm/wllama.wasm',
  '/webllm.js': '@mlc-ai/web-llm/lib/index.js',
  '/transformers.js': '@huggingface/transformers/dist/transformers.min.js',
  ['/' + ort + '.mjs']: 'onnxruntime-web/dist/' + ort + '.mjs',
  ['/' + ort + '.wasm']: 'onnxruntime-web/dist/' + ort + '.wasm',
}

export async function prepare() {
  const files = new Map()
  const versions = {}
  for (const name of [...Object.keys(pins.dependencies), 'onnxruntime-web']) {
    versions[name] = JSON.parse(readFileSync(modules + name + '/package.json')).version
    if (pins.dependencies[name]) assert.equal(versions[name], pins.dependencies[name])
  }
  for (const [url, module] of Object.entries(modulesByRoute)) files.set(url, modules + module)
  const artifacts = {}
  for (const [key, sha256] of Object.entries({ ['gguf/' + gguf]: hashes.q4_0, ...digests })) {
    const [group, ...parts] = key.split('/')
    const source = group === 'webllm.wasm' ? library :
      'https://huggingface.co/' + sources[group] + '/' + parts.join('/')
    const path = group === 'gguf' ? 'models/' + gguf : 'models/compare/' + key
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
