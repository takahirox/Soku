import assert from 'node:assert/strict'
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { validate, workloads } from './protocol.js'

export const history = 'docs/evidence/compare'
const names = { soku: 'Soku', wllama: 'wllama', webllm: 'WebLLM', transformers: 'Transformers.js' }
const formats = { soku: 'GGUF Q4_0', wllama: 'GGUF Q4_0', webllm: 'MLC q4f16_1', transformers: 'ONNX q4' }
const fixed = n => n == null ? 'N/A' : n.toFixed(1)
const range = s => s ? fixed(s.median) + ' [' + fixed(s.min) + '–' + fixed(s.max) + ']' : 'N/A'
const ratio = (n, base) => (n / base).toFixed(2) + '×'
const row = cells => '| ' + cells.join(' | ') + ' |'
const fileName = data => data.date.replaceAll(':', '-') + '.json'

export function render(data) {
  validate(data)
  const { system, versions, artifacts, engines } = data
  const { chip, model, memory, os, chrome } = system.reference
  const soku = engines.find(e => e.name === 'soku')
  const bytes = pattern => Object.entries(artifacts).reduce((n, [file, artifact]) =>
    n + (pattern.test(file) ? artifact.bytes : 0), 0)
  const gguf = bytes(/\.gguf$/)
  const sizes = { soku: gguf, wllama: gguf, webllm: bytes(/\.bin$/), transformers: bytes(/\.onnx$/) }
  const revision = name => {
    const group = { webllm: 'mlc', transformers: 'onnx' }[name] ?? 'gguf'
    const file = Object.keys(artifacts).find(key => key.startsWith(group + '/'))
    const [repository, path] = artifacts[file].source.split('/resolve/')
    const sha = path.split('/')[0]
    return '[' + sha.slice(0, 10) + '](' + repository + '/tree/' + sha + ')'
  }
  const software = { soku: 'Production default', wllama: versions['@wllama/wllama'],
    webllm: versions['@mlc-ai/web-llm'], transformers: versions['@huggingface/transformers'] }
  const lines = [
    '# Browser inference benchmarks',
    '',
    'Series ' + data.protocol.series + ' · ' + data.date + ' · [Raw JSON](evidence/compare/' +
      fileName(data) + ') · [History](evidence/compare/) · [Reproduce or refresh](comparing.md)',
    '',
    'Measured Soku revision `' + system.revision + '`.',
    chip + ' (' + model + ', ' + memory / 2 ** 30 + ' GiB), macOS ' + os + ', headless Chrome ' + chrome + '.',
    '',
    '## Warm generation on Apple WebGPU',
    '',
    'Seven interleaved trials per row after warmup. Values are medians [min–max].',
    'Decode ratios divide engine throughput by Soku throughput. Total speed divides',
    'Soku time by engine time. Above 1× means the other engine was faster.',
    '',
    '| Prompt IDs | Engine | TTFT ms | Prefill tok/s¹ | Decode tok/s | Decode vs Soku | Total ms | Total speed |',
    '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
  ]
  const failures = new Set()
  for (const key of workloads) {
    const base = soku.summary[key]
    for (const { name, summary } of engines) {
      const s = summary[key]
      const label = [data.protocol.fixtures[key].promptIds.length, names[name]]
      if (summary.unsupported || s.excluded) {
        const problem = summary.unsupported ? 'unsupported — ' + summary.unsupported : key + ' excluded — ' + s.excluded
        failures.add('- ' + names[name] + ' ' + problem.replaceAll('\n', ' '))
        lines.push(row([...label, ...Array(6).fill('N/A')]))
      } else {
        lines.push(row([...label, range(s.ttft), range(s.prefill), range(s.decode),
          ratio(s.decode.median, base.decode.median), range(s.total), ratio(base.total.median, s.total.median)]))
      }
    }
  }
  lines.push('', ...failures, ...(failures.size ? [''] : []),
    'Each request generates 17 tokens greedily. Decode spans 16 intervals between',
    'the first and last token arrivals. TTFT includes tokenization. Total includes',
    'prefill and generation through completion. See [timing boundaries](comparing.md#measurement).',
    '',
    '¹ Prefill uses Soku’s internal timer, llama.cpp prompt time or WebLLM’s first',
    'forward and sample. Transformers.js has no separate timer here. These rates',
    'use different boundaries. Use TTFT for cross-engine comparisons.',
    '',
    '## Qwen2.5-0.5B-Instruct and local startup',
    '',
    '| Engine | Version | Format | Model revision | Model MiB | Import ms | Load ms | Ready ms |',
    '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |',
    ...engines.map(e => row([names[e.name], software[e.name], formats[e.name], revision(e.name), fixed(sizes[e.name] / 2 ** 20),
      ...[e.libraryMs, e.loadMs, e.readyMs].map(n => e.summary.unsupported ? 'N/A' : fixed(n))])),
    '',
    'One cold initialization per engine from verified local files, excluding Internet',
    'downloads. Model sizes count GGUF, MLC weight shards or ONNX graph and weights.',
    'Process memory, JS heap and measured VRAM are N/A. Raw Soku GPU buffer bytes',
    'are requested allocations.',
    '',
    'Soku and wllama share the exact GGUF. Successful wllama trials require 25/25',
    'layers offloaded. WebLLM and Transformers.js (ONNX Runtime Web ' + versions['onnxruntime-web'] + ')',
    'use different quantization and layouts. Outputs can differ. These are end-to-end',
    'comparisons across implementations. GPU submissions confirm active WebGPU,',
    'while individual operations may still run on CPU. See the raw JSON for device',
    'and offload evidence, token IDs, model revisions and SHA-256 digests.',
    '')
  return lines.join('\n')
}

if (import.meta.main) {
  const raw = readFileSync(process.argv[2], 'utf8')
  const data = JSON.parse(raw)
  const markdown = render(data)
  mkdirSync(history, { recursive: true })
  const file = fileName(data)
  assert.ok(!readdirSync(history).some(name => name.endsWith('.json') && name > file),
    'Keep the newer comparison')
  const path = history + '/' + file
  if (existsSync(path)) assert.ok(readFileSync(path, 'utf8') === raw, 'Cannot replace archived evidence')
  else writeFileSync(path, raw, { flag: 'wx' })
  writeFileSync('docs/benchmarks.md', markdown)
}
