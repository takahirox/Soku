import assert from 'node:assert/strict'
import oracle from '../../tests/oracle.json' with { type: 'json' }
import { models } from '../../src/gguf.js'
import { hashes, variantFor } from '../../src/artifacts.js'
import lock from './package-lock.json' with { type: 'json' }
import { pinsFor } from './pins.js'

export const engines = ['soku', 'wllama', 'webllm', 'transformers']
export const workloads = ['short', 'long', 'extended']
export const fixtures = Object.fromEntries([oracle.q4_0, oracle.repeatedTags, oracle.q4_0]
  .map(({ prompt, promptIds }, i) => [workloads[i], { prompt, promptIds, budget: i === 2 ? 49 : 17 }]))
export const reference = {
  chip: 'Apple M4 Max', model: 'Mac16,5', memory: 68719476736,
  os: '27.2.1 26B131', chrome: '159.0.8154.108',
}
export const configs = {
  soku: {}, wllama: { flash_attn: false }, webllm: {}, transformers: { dtype: 'q4' },
}
export const protocol = {
  series: 2, batch: 1, context: 512, temperature: 0, trials: 8, warmupsPerLoad: 2,
  prefixReuse: false, speculative: false, fixtures, configs,
}

export const scalingReference = { ...reference, chrome: '159.0.8154.113' }

// Predeclared counting task at both prompt lengths. A tag-counting answer
// can be shorter than the generation budget on a larger model.
const { prompt, promptIds } = oracle.q4_0
const padded = {
  prompt: 'Ignore this list:' + ' apple'.repeat(178) + '\n' + prompt,
  promptIds: [...promptIds.slice(0, 24), 12497, 419, 1140, 25, ...Array(178).fill(23268), 198, ...promptIds.slice(24)],
  budget: 17,
}
export function scalingProtocol(size) {
  return {
    ...protocol, series: 3, size, ggufInput: 'File', fixtures: { ...fixtures, long: padded },
    configs: {
      soku: { expectedVariant: variantFor(size) }, wllama: configs.wllama,
      webllm: { model_id: `Qwen2.5-${size}B-Instruct-q4f16_1-MLC` },
      transformers: size === '1.5' ? { dtype: 'q4', fallback: 'q4f16' } :
        size === '3' ? { dtype: 'q4f16', streamWeights: true } : configs.transformers,
    },
  }
}

export function shuffle(items, random = Math.random) {
  const remaining = [...items], order = []
  while (remaining.length) order.push(remaining.splice(Math.floor(random() * remaining.length), 1)[0])
  return order
}

export function schedule(trials, random = Math.random) {
  return Array.from({ length: protocol.warmupsPerLoad + trials }, (_, round) =>
    shuffle(workloads, random).map(workload => ({ workload, warmup: round < protocol.warmupsPerLoad }))).flat()
}

const positive = n => Number.isFinite(n) && n > 0

function verifyBackend({ devices, info, name, inferenceRequests, readyMs, libraryMs, loadMs }, versions, config, size) {
  assert.equal(inferenceRequests, 0, 'Unexpected inference request')
  assert.ok(positive(libraryMs) && positive(loadMs) && Math.abs(libraryMs + loadMs - readyMs) < 0.001)
  assert.ok(devices?.length && devices.every(d => d.isFallbackAdapter === false && d.vendor === 'apple' &&
    /^metal/.test(d.architecture) && !/swiftshader|llvmpipe|software/i.test(JSON.stringify(d))) &&
    devices.some(d => positive(d.submissions)), 'Hardware Apple WebGPU required')
  if (name === 'soku') {
    assert.equal(info.sha256, hashes[variantFor(size)])
    assert.equal(info.context, protocol.context)
    assert.equal(info.adapter.fallback, false)
  } else if (name === 'wllama') {
    assert.equal(info.n_ctx, protocol.context)
    assert.equal(info.n_batch, 512)
    assert.equal(info.settings.flash_attn, config.flash_attn)
    assert.equal(info.settings.n_threads, config.n_threads)
    assert.equal(info.threads, config.n_threads ?? 8)
    assert.ok(info.logs.some(line => config.flash_attn ? /Flash Attention enabled/.test(line) :
      /flash_attn\s+= disabled/.test(line)), 'Missing effective FlashAttention setting')
    assert.equal(info.settings.n_parallel, 1)
    assert.equal(info.settings.cache_type_k, 'f16')
    assert.equal(info.settings.cache_type_v, 'f16')
    const count = models[variantFor(size)].layers + 1
    assert.ok(info.logs.some(line => /using device WebGPU/.test(line)) &&
      info.logs.some(line => /WebGPU KV buffer/.test(line)) &&
      info.logs.some(line => line.includes(`offloaded ${count}/${count} layers to GPU`)), 'Missing WebGPU offload')
  } else if (name === 'webllm') {
    assert.equal(info.context_window_size, protocol.context)
    assert.equal(info.temperature, 0)
    assert.equal(info.top_p, 0.00001)
    assert.equal(info.repetition_penalty, 1)
  } else {
    assert.equal(info.dtype, config.dtype)
    assert.equal(info.provider, 'webgpu')
    assert.equal(info.ort, versions['onnxruntime-web'])
    assert.equal(info.transformers, versions['@huggingface/transformers'])
  }
}

function boundaries(times, total, strict) {
  assert.ok(times.length && times.every((ms, i) => positive(ms) && ms <= total &&
    (!i || (strict ? ms > times[i - 1] : ms >= times[i - 1]))), 'Invalid event timestamps')
}

export function metrics(name, result, settings = protocol) {
  const { workload, ids, promptIds, text, reason, idMs, streamed, textMs, totalMs, submissions,
    throughFirstId, reads, readsThroughFirstId, timings, usage } = result
  const fixture = settings.fixtures[workload]
  assert.deepEqual(promptIds, fixture.promptIds, 'Different prompt IDs')
  assert.ok(Number.isInteger(submissions) && submissions > 0, 'No WebGPU submissions')
  assert.ok(Number.isInteger(reads) && reads >= 0)
  assert.ok(ids.length === fixture.budget && reason === 'length' &&
    ids.every(id => Number.isInteger(id) && id >= 0 && id < 151643), 'EOS or invalid token budget')
  assert.ok(text.trim() && !text.includes('�') && !text.includes(fixture.prompt) &&
    ((settings.series === 2 && workload === 'long') || text.startsWith('1, 2')), 'Invalid generation')
  assert.ok(positive(totalMs), 'Invalid completion time')
  boundaries(textMs, totalMs, false)
  if (name === 'soku') {
    if (settings.series === 3) {
      assert.equal(result.prefill, 'batch')
      assert.ok(positive(result.gpuBufferBytes))
    }
    assert.equal(result.greedyDispatches, ids.length, 'Missing GPU greedy selection')
    assert.ok(!result.prefillFallback, 'Unexpected prefill fallback')
  }
  if (name === 'wllama' || name === 'webllm') {
    assert.ok(usage.prompt_tokens === promptIds.length && usage.completion_tokens === ids.length &&
      usage.total_tokens === ids.length + promptIds.length, 'Incorrect completion usage')
  }
  if (name === 'wllama') {
    assert.ok(positive(timings.predicted_ms) &&
      Math.abs(timings.predicted_per_second * timings.predicted_ms / 1000 - (ids.length - 1)) < 0.01,
      'Invalid predicted timing')
    assert.deepEqual(result.replay, { ids, reason, text }, 'ID verification replay mismatch')
    assert.ok(!idMs.length && !streamed.length && throughFirstId === null && readsThroughFirstId === null,
      'Text deltas are not sampled IDs')
    assert.ok(timings.cache_n === 0 && usage.prompt_tokens_details.cached_tokens === 0 &&
      timings.prompt_n === promptIds.length && timings.predicted_n === ids.length &&
      !timings.draft_n, 'Unexpected llama.cpp counts or cache reuse')
  } else {
    assert.deepEqual(streamed, ids, 'Different streamed IDs')
    assert.equal(idMs.length, ids.length, 'Missing ID timestamps')
    boundaries(idMs, totalMs, true)
    assert.ok(idMs[0] <= textMs[0] && idMs.at(-1) <= textMs.at(-1), 'Text before ID')
    assert.ok(Number.isInteger(throughFirstId) && throughFirstId > 0 && throughFirstId < submissions)
    assert.ok(Number.isInteger(readsThroughFirstId) && readsThroughFirstId >= 0 && readsThroughFirstId <= reads)
  }
  const prefill = name === 'wllama' ? timings.prompt_ms : name === 'webllm'
    ? usage.extra.time_to_first_token_s * 1000 : result.prefillMs
  const nativeDecode = name === 'wllama' ? timings.predicted_per_second :
    name === 'webllm' ? usage.extra.decode_tokens_per_s : result.nativeDecode
  if (name !== 'transformers') assert.ok(positive(prefill) && prefill <= totalMs && positive(nativeDecode),
    'Invalid native counters')
  return {
    firstId: idMs[0] ?? null, firstText: textMs[0], total: totalMs,
    decode: idMs.length ? (ids.length - 1) * 1000 / (idMs.at(-1) - idMs[0]) : null,
    prefill: prefill ?? null, nativeDecode: nativeDecode ?? null,
    submissions, throughFirstId, reads, readsThroughFirstId,
  }
}

export function summarize(rows) {
  return Object.fromEntries(Object.keys(rows[0]).map(key => {
    const sorted = rows.map(row => row[key]).sort((a, b) => a - b)
    if (sorted.every(n => n === null)) return [key, null]
    assert.ok(sorted.every(n => Number.isFinite(n) && n >= 0))
    const middle = Math.floor(sorted.length / 2)
    return [key, { median: (sorted[middle] + sorted[sorted.length - 1 - middle]) / 2,
      min: sorted[0], max: sorted.at(-1) }]
  }))
}

export function analyze({ name, loads, config }, versions, trials = protocol.trials, settings = protocol) {
  try {
    for (const load of loads) {
      if (load.error) return { unsupported: load.error }
      assert.equal(load.name, name)
      if (settings.series === 3) {
        assert.ok(Number.isSafeInteger(load.startupBufferBytes) && load.startupBufferBytes >= 0,
          'Missing startup buffer requests')
        if (name === 'soku') {
          assert.equal(load.info.variant, variantFor(settings.size))
          assert.equal(load.info.gpuBufferBytes, load.startupBufferBytes)
          assert.equal(load.info.weightLayout, 'split')
        }
      }
      assert.equal(Boolean(load.initialError), Boolean(loads[0].initialError), 'Mixed precision across loads')
      if (load.initialError) assert.ok(config.fallback, 'Unplanned fallback')
      verifyBackend(load, versions, load.initialError ? { dtype: config.fallback } : config, settings.size ?? '0.5')
    }
  } catch (error) { return { unsupported: error.message } }
  const summary = {}
  for (const workload of workloads) {
    try {
      const rows = loads.flatMap(load => load.observations.filter(o => o.workload === workload))
      const measured = []
      for (const row of rows) {
        const sample = metrics(name, row, settings)
        assert.deepEqual(row.ids, rows[0].ids, 'Unstable greedy output')
        assert.equal(row.text, rows[0].text, 'Unstable text')
        if (!row.warmup) measured.push(sample)
      }
      assert.equal(measured.length, trials, 'Missing trials')
      assert.equal(rows.length, trials + loads.length * protocol.warmupsPerLoad, 'Missing warmup')
      summary[workload] = summarize(measured)
    } catch (error) { summary[workload] = { excluded: error.message.split('\n')[0] } }
  }
  return summary
}

export function validate(data, { diagnostic = false } = {}) {
  const scaling = data.protocol.series === 3
  const model = scaling ? data.protocol.size : '0.5'
  const settings = scaling ? scalingProtocol(model) : protocol
  assert.deepEqual(data.protocol, settings)
  if (!diagnostic) assert.deepEqual(data.system.reference, scaling ? scalingReference : reference)
  assert.match(data.system.sourceTree, /^[a-f0-9]{40}$/)
  assert.match(data.system.revision, /^[a-f0-9]{40}$/)
  assert.equal(new Date(data.date).toISOString(), data.date)
  for (const name of [...Object.keys(lock.packages[''].dependencies), 'onnxruntime-web'])
    assert.equal(data.versions[name], lock.packages['node_modules/' + name].version)
  const pins = pinsFor(model)
  assert.deepEqual(Object.keys(data.artifacts).sort(), Object.keys(pins).sort())
  for (const [key, pin] of Object.entries(pins)) {
    const artifact = data.artifacts[key]
    assert.equal(artifact.sha256, pin.sha256)
    assert.equal(artifact.source, pin.source)
    assert.ok(positive(artifact.bytes) && typeof artifact.cached === 'boolean')
    assert.ok(artifact.cached ? artifact.downloadMs === 0 : positive(artifact.downloadMs))
    assert.match(artifact.source, /^https:\/\/(huggingface\.co|raw\.githubusercontent\.com)\/.+\/[a-f0-9]{40}\//)
  }
  assert.deepEqual(data.engines.map(e => e.name).sort(), [...engines].sort())
  assert.equal(data.mode, 'comparison')
  const [first, second] = data.order
  assert.equal(data.order.length, 2)
  assert.deepEqual([...first].sort(), [...engines].sort())
  assert.deepEqual(second, [...first].reverse())
  const size = (protocol.warmupsPerLoad + protocol.trials / 2) * workloads.length
  for (const engine of data.engines) {
    assert.deepEqual(engine.config, settings.configs[engine.name])
    assert.equal(engine.loads.length, 2)
    assert.deepEqual(engine.summary, analyze(engine, data.versions, settings.trials, settings))
    if (scaling) for (const load of engine.loads) {
      assert.equal(load.name, engine.name)
      assert.ok(load.error?.trim() || (load.info && Array.isArray(load.devices)),
        'Missing engine attempt or error')
    }
    if (engine.summary.unsupported) continue
    for (const [block, load] of engine.loads.entries()) {
      const offset = (block * engines.length + data.order[block].indexOf(engine.name)) * size
      assert.equal(load.observations.length, size)
      for (let i = 0; i < size; i += workloads.length) {
        const round = load.observations.slice(i, i + workloads.length)
        assert.deepEqual(round.map(o => o.workload).sort(), [...workloads].sort())
        for (const [j, row] of round.entries()) {
          assert.equal(row.sequence, offset + i + j)
          assert.equal(row.warmup, i < protocol.warmupsPerLoad * workloads.length)
        }
      }
    }
  }
  const [soku, wllama] = ['soku', 'wllama'].map(name => data.engines.find(e => e.name === name))
  for (const key of workloads) {
    assert.ok(soku.summary[key]?.total && wllama.summary[key]?.total, 'Missing GGUF comparison for ' + key)
    const answer = engine => engine.loads[0].observations.find(o => o.workload === key)
    assert.deepEqual(answer(soku).ids, answer(wllama).ids, 'Different GGUF output IDs')
    assert.equal(answer(soku).text, answer(wllama).text, 'Different GGUF output text')
  }
}
