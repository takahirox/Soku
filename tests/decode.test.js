import test from 'node:test'
import assert from 'node:assert/strict'
import { generate } from '../src/model.js'

function model() {
  const selector = {}
  const calls = []
  const tokens = { encode: () => [0, 1], decode: () => Uint8Array.of(65), eos: new Set([2]) }
  function prediction(output, id) {
    calls.push(output)
    return output ? id : Float32Array.of(0, 1, 2).map(i => i === id ? 1 : -100)
  }
  return {
    selector, calls, tokens, gpu: {}, greedy: async () => selector,
    forward: async (id, pos, predict, output) => predict && prediction(output, pos === 1 ? 1 : 2),
    prefill: async (ids, signal, chunk, output) => prediction(output, 1),
  }
}

test('default and explicit GPU greedy select the last prompt row and each subsequent prediction', async () => {
  for (const prefill of ['serial', 'batch']) {
    for (const options of [{}, { selection: 'gpu' }]) {
      const m = model()
      const result = await generate(m, { prompt: 'x', prefill, ...options }, () => {})
      assert.deepEqual(m.calls, [m.selector, m.selector])
      assert.deepEqual(result.ids, [1])
      assert.equal(result.reason, 'eos')
    }
  }
})

test('explicit CPU and stochastic sampling skip selector setup', async () => {
  for (const options of [{ selection: 'cpu' }, { temperature: 0.7 }, { selection: 'gpu', temperature: 0.7 }]) {
    const m = model()
    m.greedy = () => assert.fail()
    const result = await generate(m, { prompt: 'x', ...options }, () => {})
    assert.deepEqual(result.ids, [1])
    assert.deepEqual(m.calls, [undefined, undefined])
  }
})

test('greedy falls back to CPU when the selector is missing or unavailable', async () => {
  for (const greedy of [undefined, async () => undefined]) {
    const m = model()
    m.greedy = greedy
    const result = await generate(m, { prompt: 'x' }, () => {})
    assert.deepEqual(m.calls, [undefined, undefined])
    assert.deepEqual(result.ids, [1])
    assert.equal(result.reason, 'eos')
  }
})

test('invalid options, device loss and prediction errors cannot emit a token', async () => {
  const m = model()
  const run = options => generate(m, { prompt: 'x', ...options }, () => assert.fail())
  await assert.rejects(run({ selection: 'unknown' }), /selection/)
  await assert.rejects(run({ seed: -1 }), /seed/)
  m.forward = async (id, pos, predict, output) => {
    if (predict) {
      assert.equal(output, m.selector)
      throw Error('Non-finite logit')
    }
  }
  await assert.rejects(run(), /Non-finite/)
  m.greedy = async () => { throw Error('device lost') }
  await assert.rejects(run(), /device lost/)
})
