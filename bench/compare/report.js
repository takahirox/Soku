import assert from 'node:assert/strict'
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { controls as modelSizes } from '../../src/artifacts.js'
import { summarize, validate, workloads } from './protocol.js'

export const history = 'docs/evidence/compare'
const names = { soku: 'Soku', wllama: 'wllama', webllm: 'WebLLM', transformers: 'Transformers.js' }
const formats = { soku: 'GGUF Q4_0', wllama: 'GGUF Q4_0', webllm: 'MLC q4f16_1', transformers: 'ONNX q4' }
const fixed = n => n == null ? 'N/A' : n.toFixed(1)
const range = s => s ? fixed(s.median) + ' [' + fixed(s.min) + '–' + fixed(s.max) + ']' : 'N/A'
const ratio = (n, base) => n && base ? (n.median / base.median).toFixed(2) + '×' : 'N/A'
const row = cells => '| ' + cells.join(' | ') + ' |'
const fileName = data => data.date.replaceAll(':', '-') + '.json'

function tables(data) {
  const { versions, artifacts, engines } = data
  const soku = engines.find(e => e.name === 'soku')
  const bytes = pattern => Object.entries(artifacts).reduce((n, [file, artifact]) =>
    n + (pattern.test(file) ? artifact.bytes : 0), 0)
  const gguf = bytes(/\.gguf$/)
  const onnx = engines.find(e => e.name === 'transformers')
  const dtype = onnx.loads[0].initialError ? onnx.config.fallback : onnx.config.dtype
  const sizes = { soku: gguf, wllama: gguf, webllm: bytes(/\.bin$/),
    transformers: bytes(dtype === 'q4f16' ? /model_q4f16\.onnx(_data)?$/ : /model_q4\.onnx$/) }
  const revision = name => {
    const group = { webllm: 'mlc', transformers: 'onnx' }[name] ?? 'gguf'
    const file = Object.keys(artifacts).find(key => key.startsWith(group + '/'))
    const [repository, path] = artifacts[file].source.split('/resolve/')
    const sha = path.split('/')[0]
    return '[' + sha.slice(0, 10) + '](' + repository + '/tree/' + sha + ')'
  }
  const software = { soku: 'Production default', wllama: versions['@wllama/wllama'],
    webllm: versions['@mlc-ai/web-llm'], transformers: versions['@huggingface/transformers'] }
  const lines = []
  const failures = new Set()
  const diagnostics = []
  for (const load of onnx.loads) if (load.initialError)
    failures.add('- Transformers.js ' + onnx.config.dtype + ' load failed before trying ' + dtype + ' — ' + load.initialError)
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
  return { gguf, sizes, revision, software, lines, failures, diagnostics }
}

// Keep the original Series 2 renderer for archived runs.
export function render(data) {
  if (Array.isArray(data)) return renderScaling(data)
  assert.equal(data.protocol.series, 2, 'Publish Series 3 as a complete set of three sizes')
  validate(data)
  const { system, versions, engines } = data
  const { chip, model, memory, os, chrome } = system.reference
  const { gguf, sizes, revision, software, lines: timings, failures, diagnostics } = tables(data)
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
  lines.push(...timings)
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

function renderScaling(records) {
  const sorted = [...records].sort((a, b) => Number(a.protocol.size) - Number(b.protocol.size))
  assert.deepEqual(sorted.map(d => d.protocol.size), modelSizes)
  const [base] = sorted
  for (const data of sorted) {
    validate(data)
    assert.deepEqual(data.system, base.system, 'Use one revision and machine for all sizes')
  }
  const { chip, model, memory, os, chrome } = base.system.reference
  const lines = [
    '# Browser inference benchmarks',
    '',
    'Series 3 · [Raw JSON](evidence/compare/' + archiveName(records) + ') · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md) · [Long contexts](long-context.md)',
    '',
    'Measured Soku revision `' + base.system.revision + '`.',
    chip + ' (' + model + ', ' + memory / 2 ** 30 + ' GiB), macOS ' + os + ', headless Chrome ' + chrome + '.',
    '',
    '## Short-prompt decode',
    '',
    'See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the',
    '[matched 0.5B regression check](scaling.md#matched-05b-regression-control).',
    '',
    'Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.',
    '',
    '| Model | Soku | WebLLM | Transformers.js | wllama |',
    '| --- | ---: | ---: | ---: | ---: |',
  ]
  const summary = (data, name) => data.engines.find(e => e.name === name).summary
  for (const data of sorted) lines.push(row([data.protocol.size + 'B',
    ...['soku', 'webllm', 'transformers', 'wllama'].map(name => range(summary(data, name).short?.decode))]))
  for (const name of ['webllm', 'transformers']) {
    const comparisons = sorted.map(data => {
      const rates = summary(data, name).short?.decode
      return data.protocol.size + 'B ' + ratio(summary(data, 'soku').short.decode, rates)
    })
    lines.push('', 'Soku ID rate divided by ' + names[name] + ' rate was ' + comparisons.join(', ') + '.')
  }
  lines.push('',
    'Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.',
    'A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.',
    'Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and',
    'precision. The results describe these requests on this Mac and cannot isolate individual kernels.',
    '',
    '## Scaling relative to each engine’s 0.5B run',
    '',
    'Each cell divides the larger model median by the corresponding 0.5B median.',
    'Higher decode means faster delivery. Higher latency means longer waits.',
    '',
    '| Model | IDs | Engine | First ID | First text | ID decode | Total time |',
    '| --- | --- | --- | ---: | ---: | ---: | ---: |')
  for (const data of sorted.slice(1)) for (const key of workloads) {
    const fixture = data.protocol.fixtures[key]
    for (const engine of data.engines) {
      const small = summary(base, engine.name)[key]
      lines.push(row([data.protocol.size + 'B', fixture.promptIds.length + ' → ' + fixture.budget, names[engine.name],
        ...['firstId', 'firstText', 'decode', 'total'].map(field => ratio(engine.summary[key]?.[field], small?.[field]))]))
    }
  }
  lines.push('',
    '## How to read the measurements',
    '',
    'Medians [min–max] from eight trials per workload over two isolated loads in reverse order,',
    'with two warmups per fixture per load. Each request starts fresh at batch one, context budget',
    '512 and repetition penalty one. Soku runs production greedy decoding. wllama uses eight',
    'threads, full layer offload, f16 KV and FlashAttention off. WebLLM uses near-greedy',
    'sampling with top-p 0.00001 and seed 42. Transformers.js uses greedy ONNX Runtime Web ' +
      base.versions['onnxruntime-web'] + '.',
    '',
    'First ID and first visible text include formatting and tokenization. Total includes stream completion.',
    'Within each model, decode vs Soku is engine rate / Soku rate and total speed is Soku time / engine time.',
    'Above 1× in those columns favors the other engine. Native counters use [different boundaries](comparing.md#measurement).',
    'Queue submissions and read mappings are cumulative medians through first ID and completion.',
    'All included requests used Apple Metal. Some operations may run on CPU.',
    '',
    'Startup covers two local loads, excluding downloads. Model MiB counts GGUF, MLC weight shards or ONNX graph',
    'and weights. GPU bytes sum observed WebGPU buffer requests through initialization, including temporary',
    'buffers. Lazy allocations may come later. Measured VRAM, heap and process memory are N/A.',
    'Raw records contain exact IDs, configurations, logs, timestamps and artifact SHA-256.')
  for (const data of sorted) {
    const { lines: timings, failures, diagnostics, software, sizes, revision } = tables(data)
    lines.push('', '## Qwen2.5-' + data.protocol.size + 'B-Instruct', '', data.date, '',
      '| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |',
      '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |')
    for (const { name, config, loads, summary } of data.engines) {
      const startup = summary.unsupported ? {} : summarize(loads.map(({ libraryMs, loadMs, readyMs, startupBufferBytes }) =>
        ({ libraryMs, loadMs, readyMs, startupBufferBytes })))
      const format = name === 'transformers' ? 'ONNX ' + (loads[0].initialError ? config.fallback : config.dtype) : formats[name]
      const bytes = startup.startupBufferBytes
      const requested = bytes && bytes.min === bytes.max ? bytes.median.toLocaleString('en-US') : range(bytes)
      lines.push(row([names[name], software[name], format, revision(name), fixed(sizes[name] / 2 ** 20),
        range(startup.libraryMs), range(startup.loadMs), range(startup.readyMs), requested]))
    }
    lines.push('', '### Warm generation', '',
      '| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |',
      '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |', ...timings, '',
      ...failures, ...(failures.size ? [''] : []), '### Native counters and GPU activity', '',
      '| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |',
      '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |', ...diagnostics)
  }
  return lines.join('\n') + '\n'
}

const archiveName = data => Array.isArray(data) ? data.map(fileName).sort().at(-1) : fileName(data)

if (import.meta.main) {
  const inputs = process.argv.slice(2).map(path => readFileSync(path, 'utf8'))
  const raw = inputs.length === 1 ? inputs[0] : '[\n' + inputs.join(',\n') + ']\n'
  const data = JSON.parse(raw)
  const markdown = render(data)
  mkdirSync(history, { recursive: true })
  const file = archiveName(data)
  assert.ok(!readdirSync(history).some(name => name.endsWith('.json') && name > file),
    'Keep the newer comparison')
  const path = history + '/' + file
  if (existsSync(path)) assert.ok(readFileSync(path, 'utf8') === raw, 'Cannot replace archived evidence')
  else writeFileSync(path, raw, { flag: 'wx' })
  writeFileSync('docs/benchmarks.md', markdown)
}
