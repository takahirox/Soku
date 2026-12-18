import test from 'node:test'
import assert from 'node:assert/strict'
import { generate } from '../src/model.js'
import { supportsBatch } from '../src/qwen.js'

test('batch needs Q4, enough workgroup storage and activation binding space', () => {
  const limits = { maxComputeWorkgroupStorageSize: 8192, maxBufferSize: 1 << 20,
    maxStorageBufferBindingSize: 1 << 20 }
  assert.ok(supportsBatch('q4_0', limits))
  assert.ok(!supportsBatch('f16', limits))
  for (const key of Object.keys(limits)) assert.ok(!supportsBatch('q4_0', { ...limits, [key]: 2048 }))
})

function mock(length) {
  const calls = []
  const prompt = Array.from({ length }, (_, i) => i)
  const tokens = { encode: () => prompt, decode: () => Uint8Array.of(65), eos: new Set([2]) }
  const forward = async (id, position, predict) => {
    calls.push([id, position, predict])
    return position < length ? [0, 1, 0] : [0, 0, 1]
  }
  return { calls, tokens, forward, gpu: {}, info: {} }
}

test('batch samples the last prompt once and decodes at the next position through EOS', async () => {
  const model = mock(496)
  model.prefill = async ids => {
    assert.deepEqual(ids, model.tokens.encode())
    return [0, 1, 0]
  }
  const result = await generate(model, { prompt: 'x', prefill: 'batch', maxNewTokens: 16 }, () => {})
  assert.deepEqual(model.calls, [[1, 496, true]])
  assert.deepEqual(result.ids, [1])
  assert.equal(result.reason, 'eos')
})

test('unsupported model uses serial prompt and only predicts on its last row', async () => {
  const model = mock(3)
  const result = await generate(model, { prompt: 'x', prefill: 'batch', maxNewTokens: 1 }, () => {})
  assert.deepEqual(model.calls, [[0, 0, false], [1, 1, false], [2, 2, true]])
  assert.equal(result.prefill, 'serial')
  assert.deepEqual(result.ids, [1])
})

test('invalid budget or mode never starts prefill', async () => {
  const model = mock(511)
  model.prefill = () => assert.fail()
  for (const options of [{ maxNewTokens: 2 }, { maxNewTokens: 0 }, { prefill: 'unknown' }])
    await assert.rejects(generate(model, { prompt: 'x', prefill: 'batch', ...options }), /512|mode/)
  assert.deepEqual(model.calls, [])
})

test('automatic prefill keeps short prompts, unknown GPUs and forced serial runs on the control', async () => {
  for (const [length, weightLayout, prefill, expected] of [
    [224, 'split', 'auto', 'serial'], [225, 'split', 'auto', 'batch'],
    [225, 'gguf', 'auto', 'serial'], [225, 'split', 'serial', 'serial'],
  ]) {
    const model = mock(length)
    model.info.weightLayout = weightLayout
    model.prefill = async () => [0, 1, 0]
    const result = await generate(model, { prompt: 'x', prefill, maxNewTokens: 1 }, () => {})
    assert.equal(result.prefill, expected)
    assert.equal(model.calls.length, expected === 'serial' ? length : 0)
  }
})
