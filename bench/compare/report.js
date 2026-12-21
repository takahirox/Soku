import assert from 'node:assert/strict'
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { validate, workloads } from './protocol.js'

export const history = 'docs/evidence/compare'
const names = { soku: 'Soku', wllama: 'wllama', webllm: 'WebLLM', transformers: 'Transformers.js' }
const formats = { soku: 'GGUF Q4_0', wllama: 'GGUF Q4_0', webllm: 'MLC q4f16_1', transformers: 'ONNX q4' }
const fixed = n => n == null ? 'N/A' : n.toFixed(1)
const range = s => s ? fixed(s.median) + ' [' + fixed(s.min) + '–' + fixed(s.max) + ']' : 'N/A'
const ratio = (n, base) => n && base ? (n.median / base.median).toFixed(2) + '×' : 'N/A'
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
  const sizes = { soku: gguf, wllama: gguf, webllm: bytes(/\.bin$/), transformers: bytes(/model_q4\.onnx$/) }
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
    '**Only Soku and wllama share identical weights** (GGUF Q4_0, ' + fixed(gguf / 2 ** 20) + ' MiB).',
    'WebLLM (MLC q4f16_1, ' + fixed(sizes.webllm / 2 ** 20) + ' MiB) and Transformers.js (ONNX q4, ' +
      fixed(sizes.transformers / 2 ** 20) + ' MiB)',
    'differ in precision, layout and outputs. Compare applications on this Mac.',
    'These timings cannot isolate kernel performance.',
    '',
    '## Warm generation on Apple WebGPU',
    '',
    'Eight trials per row across two isolated loads in opposite order, two warmups',
    'per fixture per load. Medians [min–max]. Counts are prompt → generated IDs.',
    'Above 1× means faster than Soku (ID rate divided by Soku rate, or Soku total',
    'divided by engine total). See the [configuration audit and repeats](comparing.md#series-2-results).',
    '',
    '| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |',
    '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
  ]
  const failures = new Set()
  const diagnostics = []
  for (const key of workloads) {
    const base = soku.summary[key]
    const fixture = data.protocol.fixtures[key]
    for (const { name, summary } of engines) {
      const s = summary[key]
      const label = [fixture.promptIds.length + ' → ' + fixture.budget, names[name]]
      if (summary.unsupported || s.excluded) {
        const problem = summary.unsupported ? 'unsupported — ' + summary.unsupported : key + ' excluded — ' + s.excluded
        failures.add('- ' + names[name] + ' ' + problem.replaceAll('\n', ' '))
        lines.push(row([...label, ...Array(6).fill('N/A')]))
      } else {
        lines.push(row([...label, range(s.firstId), range(s.firstText), range(s.decode),
          ratio(s.decode, base.decode), range(s.total), ratio(base.total, s.total)]))
        diagnostics.push(row([...label, range(s.prefill), range(s.nativeDecode),
          ...[s.throughFirstId, s.submissions, s.readsThroughFirstId, s.reads].map(v => v?.median ?? 'N/A')]))
      }
    }
  }
  lines.push('', ...failures, ...(failures.size ? [''] : []),
    'Requests include chat formatting, tokenization, streaming detokenization and',
    'completion. ID decode spans the first through last observed sampled ID.',
    'First text means the first nonempty stream output. wllama buffers text and',
    'exposes no timed IDs in normal streaming, so its ID rate and ratio are N/A.',
    'Each GGUF output matches exactly, including a separate wllama ID replay.',
    '',
    '## Native counters and GPU activity',
    '',
    'Native timers use [different boundaries](comparing.md#measurement). Do not',
    'compare their rates directly. Median queue submissions and read mappings',
    'are cumulative through first ID and through completion. A missing split',
    'means there was no reliable ID event. Counts alone cannot explain latency.',
    '',
    '| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |',
    '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...diagnostics,
    '',
    '## Qwen2.5-0.5B-Instruct and local startup',
    '',
    '| Engine | Version | Format | Model revision | Model MiB | Import ms | Load ms | Ready ms |',
    '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |',
    ...engines.map(e => row([names[e.name], software[e.name], formats[e.name], revision(e.name), fixed(sizes[e.name] / 2 ** 20),
      ...[e.loads[0].libraryMs, e.loads[0].loadMs, e.loads[0].readyMs].map(n => e.summary.unsupported ? 'N/A' : fixed(n))])),
    '',
    'First initialization per engine from verified local files, excluding Internet',
    'downloads. Model sizes count GGUF, MLC weight shards or ONNX graph and weights.',
    'Process memory, JS heap and measured VRAM are N/A. Raw Soku GPU buffer bytes',
    'are requested allocations.',
    '',
    'Batch one, greedy settings, no prompt reuse or drafting. Soku uses production',
    'defaults. wllama uses eight threads, FlashAttention off and 25/25 layers on',
    'WebGPU. WebLLM uses seeded near-greedy sampling. Transformers.js uses ONNX',
    'Runtime Web ' + versions['onnxruntime-web'] + ' with sampling disabled.',
    'All included runs submit work to Apple Metal. Individual operations can run',
    'on CPU. The raw files include settings, device logs, IDs and SHA-256 digests.',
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
