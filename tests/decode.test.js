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

test('explicit GPU greedy selects the last prompt row and each subsequent prediction', async () => {
  for (const prefill of ['serial', 'batch']) {
    const m = model()
    const result = await generate(m, { prompt: 'x', prefill, selection: 'gpu' }, () => {})
    assert.deepEqual(m.calls, [m.selector, m.selector])
    assert.deepEqual(result.ids, [1])
    assert.equal(result.reason, 'eos')
  }
})

test('CPU and stochastic sampling skip selector setup, unavailable selector falls back', async () => {
  for (const options of [{}, { selection: 'cpu' }, { selection: 'gpu', temperature: 0.7 }, { selection: 'gpu' }]) {
    const m = model()
    m.greedy = options.selection === 'gpu' && !options.temperature ? async () => undefined : () => assert.fail()
    const result = await generate(m, { prompt: 'x', ...options }, () => {})
    assert.deepEqual(result.ids, [1])
    assert.deepEqual(m.calls, [undefined, undefined])
  }
})

test('invalid options, device loss and prediction errors cannot emit a token', async () => {
  const m = model()
  const run = options => generate(m, { prompt: 'x', selection: 'gpu', ...options }, () => assert.fail())
  await assert.rejects(run({ selection: 'unknown' }), /selection/)
  await assert.rejects(run({ seed: -1 }), /seed/)
  m.forward = async () => { throw Error('Non-finite logit') }
  await assert.rejects(run(), /Non-finite/)
  m.greedy = async () => { throw Error('device lost') }
  await assert.rejects(run(), /device lost/)
})
