import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import { checkpoints } from '../../src/artifacts.js'

export function observation(name, t) {
  const promptHash = createHash('sha256').update(JSON.stringify(t.promptIds)).digest('hex')
  if (name === 'wllama') {
    assert.equal(t.timings.cache_n, 0)
    assert.equal(t.usage.prompt_tokens_details.cached_tokens, 0)
    assert.equal(t.timings.prompt_n, Number(t.workload))
    assert.deepEqual(t.replay.ids, t.ids)
    assert.equal(t.replay.reason, t.reason)
    assert.equal(t.replay.text, t.text)
    return { ...t, promptHash, decodeTokensPerSecond: t.timings.predicted_per_second }
  }
  assert.deepEqual(t.streamed, t.ids)
  assert.equal(t.idMs.length, t.ids.length)
  return { ...t, promptHash, ttftMs: t.idMs[0],
    decodeTokensPerSecond: (t.ids.length - 1) * 1000 / (t.idMs.at(-1) - t.idMs[0]) }
}

export function validateBackend({ name, info, observations, devices, inferenceRequests }, variant, context) {
  if (observations) {
    assert.equal(inferenceRequests, 0)
    assert.ok(devices.some(d => d.isFallbackAdapter === false && d.submissions > 0))
    assert.equal(info.n_ctx ?? info.context_window_size, context)
    if (name === 'wllama') {
      assert.ok(info.logs.some(s => s.includes(`offloaded ${info.n_layer + 1}/${info.n_layer + 1} layers to GPU`)))
      assert.equal(info.threads, 8)
    }
  } else {
    assert.equal(info.adapter.fallback, false)
    assert.equal(info.context, context)
    const pins = checkpoints[variant].files.map(f => f.sha256)
    assert.deepEqual([info.sha256].flat(), pins)
  }
}
