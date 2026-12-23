import test from 'node:test'
import assert from 'node:assert/strict'
import { narrow, dot4, normalized } from './products.js'
import { models } from '../src/gguf.js'
import { supported } from '../src/panels.js'
import { precisionArms } from '../bench/tiles/precision.js'

test('binary16 epilogues, rounded products, gradual underflow and overflow recovery', () => {
  assert.deepEqual([0, -0, 1 + 2 ** -11, 1e6, -1e6].map(narrow), [0, -0, 1, 65504, -65504])
  assert.deepEqual([...normalized(new Float32Array([0, -0]), [1, 1])], [0, -0])
  const a = [1 + 2 ** -10, 0, 0, 0], w = [0.75, 0, 0, 0]
  assert.equal(dot4(a, w, true), 0.75 + 2 ** -10)
  assert.equal(dot4(a, w, false), 0.75 + 3 * 2 ** -12)
  assert.equal(dot4([2 ** -14, 0, 0, 0], [2 ** -11, 0, 0, 0], true), 0)
  assert.equal(dot4([2 ** -14, 0, 0, 0], [2 ** -10, 0, 0, 0], true), 2 ** -24)
  assert.equal(dot4([65504, 0, 0, 0], [2, 0, 0, 0], true), 131008)
  assert.equal(dot4([65504, 1, 1, 1], [1, 1, 1, 1], true), 65507)
})

test('direct storage and half products require compatible half panels and fusion', () => {
  const { D } = precisionArms('3')
  const valid = (plan, features = new Set(['shader-f16'])) =>
    supported(plan, models['3b'], { maxComputeWorkgroupStorageSize: 16384 }, features)
  assert.ok(valid(D))
  assert.ok(!valid(D, new Set()))
  for (const patch of [{ half: false }, { reuse: true }, { ffn: 'joint' }, { precision: { products: 'other' } }])
    assert.ok(!valid({ ...D, ...patch }))
})
