import assert from 'node:assert/strict'
import oracle from '../../tests/oracle.json' with { type: 'json' }
import { hashes, filename } from '../../src/artifacts.js'
import lock from './package-lock.json' with { type: 'json' }
import digests from './hashes.json' with { type: 'json' }

export const engines = ['soku', 'wllama', 'webllm', 'transformers']
export const workloads = ['short', 'long']
export const fixtures = Object.fromEntries([oracle.q4_0, oracle.repeatedTags].map(({ prompt, promptIds }, i) =>
  [workloads[i], { prompt, promptIds }]))
export const reference = {
  chip: 'Apple M4 Max', model: 'Mac16,5', memory: 68719476736,
  os: '27.2.1 26B131', chrome: '159.0.8154.108',
}
export const protocol = {
  series: 1, batch: 1, context: 512, temperature: 0, budget: 17, trials: 7,
  prefixReuse: false, speculative: false, fixtures,
}

export function schedule(random = Math.random) {
  const pairs = engines.flatMap(name => workloads.map(workload => ({ name, workload })))
  const order = [...pairs] // first visit to each pair is a warmup
  for (let i = 0; i < protocol.trials; i++) {
    const remaining = [...pairs]
    while (remaining.length)
      order.push(remaining.splice(Math.floor(random() * remaining.length), 1)[0])
  }
  return order
}

const positive = n => Number.isFinite(n) && n > 0

function verifyBackend({ devices, info, name, inferenceRequests, readyMs }, versions) {
  assert.equal(inferenceRequests, 0, 'Unexpected inference request')
  assert.ok(positive(readyMs), 'Missing time to ready')
  assert.ok(devices?.length && devices.every(d => d.isFallbackAdapter === false && d.vendor === 'apple' &&
    /^metal/.test(d.architecture) && !/swiftshader|llvmpipe|software/i.test(JSON.stringify(d))) &&
    devices.some(d => positive(d.submissions)), 'Hardware Apple WebGPU required')
  if (name === 'soku') {
    assert.equal(info.sha256, hashes.q4_0)
    assert.equal(info.context, protocol.context)
    assert.equal(info.adapter.fallback, false)
  } else if (name === 'wllama') {
    assert.equal(info.n_ctx, protocol.context)
    assert.ok(info.logs.some(line => /using device WebGPU/.test(line)) &&
      info.logs.some(line => /offloaded 25\/25 layers to GPU/.test(line)), 'Missing WebGPU offload')
  } else if (name === 'webllm') {
    assert.equal(info.context_window_size, protocol.context)
    assert.equal(info.temperature, 0)
  } else {
    assert.equal(info.dtype, 'q4')
    assert.equal(info.provider, 'webgpu')
    assert.equal(info.ort, versions['onnxruntime-web'])
    assert.equal(info.transformers, versions['@huggingface/transformers'])
  }
}

export function metrics(name, result) {
  const { workload, ids, promptIds, text, reason, arrivalsMs, totalMs, submissions, timings } = result
  assert.deepEqual(promptIds, fixtures[workload].promptIds, 'Different prompt IDs')
  assert.ok(Number.isInteger(submissions) && submissions > 0, 'No WebGPU submissions')
  assert.ok(ids.length === protocol.budget && reason === 'length' &&
    ids.every(id => Number.isInteger(id) && id >= 0 && id < 151643), 'EOS or invalid token budget')
  assert.ok(text.trim() && !text.includes('�') && (workload !== 'short' || text.includes('1, 2')),
    'Invalid generation')
  assert.ok(arrivalsMs.length === ids.length && positive(totalMs) &&
    arrivalsMs.every((ms, i) => positive(ms) && ms <= totalMs && (!i || ms > arrivalsMs[i - 1])),
    'Invalid token boundaries')
  if (name === 'wllama') {
    assert.ok(result.usage.prompt_tokens === promptIds.length && result.generated === ids.length &&
      timings.cache_n === 0 && timings.prompt_n === promptIds.length &&
      timings.predicted_n === ids.length && result.usage.completion_tokens === ids.length &&
      !timings.draft_n, 'Unexpected llama.cpp counts or cache reuse')
  }
  const prefillMs = name === 'wllama' ? timings?.prompt_ms : result.prefillMs
  if (name !== 'transformers') assert.ok(positive(prefillMs), 'Invalid prefill')
  return {
    ttft: arrivalsMs[0], total: totalMs,
    prefill: prefillMs ? promptIds.length * 1000 / prefillMs : null,
    decode: (ids.length - 1) * 1000 / (arrivalsMs.at(-1) - arrivalsMs[0]),
  }
}

export function summarize(rows) {
  return Object.fromEntries(Object.keys(rows[0]).map(key => {
    const sorted = rows.map(row => row[key]).sort((a, b) => a - b)
    if (sorted.every(n => n === null)) return [key, null]
    assert.ok(sorted.every(positive))
    const middle = Math.floor(sorted.length / 2)
    return [key, { median: (sorted[middle] + sorted[sorted.length - 1 - middle]) / 2,
      min: sorted[0], max: sorted.at(-1) }]
  }))
}

export function analyze(engine, versions) {
  if (engine.error) return { unsupported: engine.error }
  try {
    verifyBackend(engine, versions)
  } catch (error) { return { unsupported: error.message } }
  const summary = {}
  for (const workload of workloads) {
    const trials = engine.observations.filter(o => o.workload === workload)
    try {
      assert.equal(trials.length, protocol.trials + 1, 'Missing warmup or trials')
      const rows = trials.map(row => metrics(engine.name, row))
      summary[workload] = summarize(rows.slice(1))
    } catch (error) { summary[workload] = { excluded: error.message.split('\n')[0] } }
  }
  return summary
}

export function validate(data) {
  assert.deepEqual(data.protocol, protocol)
  assert.deepEqual(data.system.reference, reference)
  assert.match(data.system.sourceTree, /^[a-f0-9]{40}$/)
  assert.match(data.system.revision, /^[a-f0-9]{40}$/)
  assert.equal(new Date(data.date).toISOString(), data.date)
  for (const name of [...Object.keys(lock.packages[''].dependencies), 'onnxruntime-web'])
    assert.equal(data.versions[name], lock.packages['node_modules/' + name].version)
  for (const [key, sha] of Object.entries({ ...digests, ['gguf/' + filename('q4_0')]: hashes.q4_0 })) {
    assert.equal(data.artifacts[key].sha256, sha)
    const artifact = data.artifacts[key]
    assert.ok(positive(artifact.bytes) && typeof artifact.cached === 'boolean')
    assert.ok(artifact.cached ? artifact.downloadMs === 0 : positive(artifact.downloadMs))
    assert.match(artifact.source, /^https:\/\/(huggingface\.co|raw\.githubusercontent\.com)\/.+\/[a-f0-9]{40}\//)
  }
  assert.deepEqual(data.engines.map(e => e.name).sort(), [...engines].sort())
  const pairs = schedule(() => 0).slice(0, engines.length * workloads.length)
  assert.equal(data.order.length, pairs.length * (protocol.trials + 1))
  for (let i = 0; i < data.order.length; i += pairs.length) {
    const round = data.order.slice(i, i + pairs.length)
    const keys = rows => rows.map(row => row.name + '/' + row.workload).sort()
    assert.deepEqual(keys(round), keys(pairs))
  }
  for (const engine of data.engines) {
    assert.deepEqual(engine.summary, analyze(engine, data.versions))
    if (engine.summary.unsupported) continue
    const expected = data.order.map(({ name, workload }, sequence) => ({ name, workload, sequence }))
      .filter(row => row.name === engine.name)
    assert.deepEqual(engine.observations.map(({ workload, sequence }) =>
      ({ name: engine.name, workload, sequence })), expected)
    assert.ok(positive(engine.libraryMs) && positive(engine.loadMs) &&
      Math.abs(engine.libraryMs + engine.loadMs - engine.readyMs) < 0.001)
    const order = engine.observations.map(o => o.workload)
    assert.deepEqual(order.slice(0, 2), workloads)
    assert.equal(order.length, 2 * (protocol.trials + 1))
    for (let i = 2; i < order.length; i += 2) assert.deepEqual(order.slice(i, i + 2).sort(), ['long', 'short'])
  }
  for (const key of workloads) {
    const comparable = data.engines.filter(e => e.summary[key]?.decode)
    assert.ok(comparable.some(e => e.name === 'soku') && comparable.length >= 2,
      'No external GPU comparison for ' + key)
  }
}
