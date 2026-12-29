import { generate, load, sampler } from '../../src/model.js'
import { gpuPrefill } from '../tiles/reuse.js'

const now = () => performance.now()
function check(value, message) {
  if (!value) throw Error(message)
}

function differences(prediction, reference) {
  check(reference.length === prediction.length, 'Wrong vocabulary size')
  let max = 0, sum = 0
  for (let i = 0; i < prediction.length; i++) {
    const error = Math.abs(prediction[i] - reference[i])
    max = Math.max(max, error)
    sum += error * error
  }
  const rms = Math.sqrt(sum / prediction.length)
  check(Number.isFinite(rms), 'Non-finite logits')
  return { max, rms }
}

export async function verify(model, prompt, context, steps, logits, mode, continuation = []) {
  const { prefill, forward, tokens } = model
  const greedy = sampler(0, 42)
  const ids = tokens.encode(prompt)
  const decisions = []
  let prediction = await prefill(ids)
  for (const [i, id] of continuation.entries()) prediction = await forward(id, ids.length + i, true)
  const n = prediction.length
  check(logits.length === n * steps.length, 'Incomplete oracle')
  for (const [i, [id, margin]] of steps.entries()) {
    const expected = logits.subarray(n * i, n * (i + 1))
    check(greedy(expected) === id, 'Invalid oracle')
    decisions.push({ id, margin, greedy: greedy(prediction), ...differences(prediction, expected) })
    if (i + 1 < steps.length) prediction = await forward(id, ids.length + continuation.length + i, true)
  }

  if (mode === 'oracle') return { decisions }
  // Cross a slab and a score tile. Poison the suffix, restart with a
  // different chunk size, then compare cached and fresh next-token logits.
  const boundary = Array.from({ length: context }, (_, i) => ids[i % ids.length])
  const prefix = boundary.slice(0, Math.min(513, context - 1))
  const first = await prefill(prefix)
  const next = await forward(42, prefix.length, true)
  await prefill([...prefix, 17])
  const reset = differences(await prefill(prefix, undefined, 31), first)
  const cached = differences(await prefill([...prefix, 42]), next)
  const last = await prefill(boundary.slice(0, -1))
  const final = greedy(await forward(greedy(last), context - 1, true))
  for (const task of [() => forward(1, context, true), () => prefill([...boundary, 1]),
    () => generate(model, { prompt, maxNewTokens: context - ids.length + 1 })]) {
    await task().then(() => { throw Error('Accepted overflow') }, e => check(/position|length|total/.test(e.message), e.message))
  }
  const abort = new AbortController()
  const start = now()
  const pending = prefill(boundary, abort.signal)
  abort.abort()
  check(await pending === undefined, 'Cancellation failed')
  const cancelMs = now() - start
  const restart = await generate(model, { prompt, maxNewTokens: 8 }, () => {})
  const fresh = await generate(model, { prompt, maxNewTokens: 8 }, () => {})
  check(String(restart.ids) === String(fresh.ids) && restart.ids[0] === decisions[0].greedy, 'Restart mismatch')
  return { decisions, reset, cached, final, cancelMs, restartMs: restart.ttftMs, restart: restart.ids }
}

export async function exercise({ variant, context, cases, steps, mode, block }, native) {
  const api = native?.api ?? navigator.gpu
  const adapter = await api.requestAdapter({ powerPreference: 'high-performance' })
  const source = { requestAdapter: () => ({
    info: adapter.info, features: adapter.features,
    requestDevice: options => adapter.requestDevice({ ...options,
      requiredFeatures: [...(options.requiredFeatures ?? []), 'timestamp-query'] }),
  }) }
  const memory = native ? () => process.memoryUsage().rss : () => performance.memory?.usedJSHeapSize
  const host = { metric: native ? 'rss' : 'usedJSHeapSize', before: memory() }
  const files = native?.files ?? [...document.querySelector('input').files]
  const model = await load(source, () => files, () => {
    host.maxSample = Math.max(host.maxSample ?? 0, memory() ?? 0)
  }, { expectedVariant: variant, context })
  try {
    const { gpu, info } = model
    await gpu.device.queue.onSubmittedWorkDone()
    host.loaded = memory()
    check(info.adapter.fallback === false && info.context === context, 'Hardware/context mismatch')
    const trials = []
    const rounds = [[0, cases.slice(0, 1)]]
    if (mode === 'verify' && context === 8192) rounds.push([1, cases.slice(-1)])
    if (block) rounds.push([block, block === 1 ? cases : [...cases].reverse()])
    if (mode === 'benchmark') rounds.push([1, cases], [2, [...cases].reverse()])
    for (const [round, order] of rounds) {
      for (const { prompt, promptIds, budget } of order) {
        let text = ''
        const start = now()
        const result = await generate(model, { prompt, maxNewTokens: budget }, piece => { text += piece })
        const totalMs = now() - start
        const { promptTokens, generated, ids, reason, ttftMs, prefillMs, decodeTokensPerSecond,
          gpuBufferBytes, submissions, batchPlan, batchFallback } = result
        check(String(result.promptIds) === String(promptIds) && submissions && batchPlan, 'Prompt or execution mismatch')
        check(text.trim() && !text.includes('\ufffd'), 'Invalid text')
        trials.push({ round, promptIds: block && result.promptIds, promptTokens, budget, generated, ids, text, reason, ttftMs, prefillMs, totalMs,
          decodeTokensPerSecond, gpuBufferBytes, submissions, batchPlan, batchFallback })
      }
    }
    const timers = []
    for (const { promptIds } of block || mode === 'benchmark' ? cases : []) {
      timers.push({ length: promptIds.length, ...await gpuPrefill(model, promptIds) })
    }
    let correctness
    if (steps) {
      const bytes = native?.logits ?? new Uint8Array(await (await fetch('/logits')).arrayBuffer())
      correctness = await verify(model, cases[0].prompt, context, steps,
        new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4), mode)
    }
    return { host, info, trials, timers, correctness, q6Lanes: gpu.q6Lanes, batchSetupMs: gpu.batchSetupMs }
  } finally {
    model.gpu.close()
  }
}
