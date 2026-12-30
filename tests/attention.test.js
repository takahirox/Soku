import test from 'node:test'
import assert from 'node:assert/strict'
import { attentionArms } from '../bench/attention/plans.js'
import { reference } from '../bench/attention/operators.js'
import { attentionPlan, registerTiles } from '../src/attention.js'
import { models } from '../src/gguf.js'

test('softmax uses the absolute prefix and shares KV within each head group', () => {
  const config = { heads: 4, kvHeads: 2, headSize: 1 }
  const q = [1, -1, 1, 0, 1, -1, 1, 0]
  const k = [1000, 5, -1000, 5, 1000, 5, 1e9, 1e9]
  const v = [2, 6, 4, 12, 10, 18, 100, 200]
  assert.deepEqual([...reference(config, q, k, v, 1)], [2, 4, 9, 9, 6, 4, 12, 12])
})

test('attention plans respect exact storage and lane limits for every Q4 model', () => {
  for (const key of ['q4_0', '1.5b', '3b']) {
    const config = models[key]
    for (const [name, bytes] of [['shared', 2176], ['blocked', config.headSize * 64 + 256],
      ['combined', config.headSize * 64 + 512]]) {
      const lanes = name === 'shared' ? config.headSize : 64
      const limits = { maxComputeWorkgroupStorageSize: bytes, maxComputeWorkgroupSizeX: lanes,
        maxComputeInvocationsPerWorkgroup: lanes }
      assert.equal(attentionPlan(name, config, limits).bytes, bytes)
      for (const [limit, value] of Object.entries(limits))
        assert.equal(attentionPlan(name, config, { ...limits, [limit]: value - 1 }), undefined)
    }
  }
})

test('attention trials vary only attention on the fused production projections', () => {
  for (const size of ['0.5', '1.5', '3']) {
    const { A, ...candidates } = attentionArms(size)
    assert.equal(A.qkv, true)
    assert.equal(A.ffn, 'swiglu')
    assert.equal(A.half, true)
    assert.equal(A.capacity, 64)
    assert.deepEqual(attentionArms(size, true), { A, P: null })
    for (const [arm, { attention, ...projections }] of Object.entries(candidates)) {
      assert.equal(attention, { S: 'shared', B: 'blocked', C: 'combined' }[arm])
      assert.deepEqual(projections, A)
    }
  }
})

test('two-row KV panels cover odd groups exactly and reject insufficient limits', () => {
  for (const key of ['7b', '14b']) for (const keys of [8, 16]) {
    const config = { ...models[key], context: 8192 }
    const span = config.heads / config.kvHeads
    const lanes = 2 * span * keys
    const limits = { maxComputeWorkgroupStorageSize: 512 * (keys + (keys === 8 ? 2 * span : 0)) + lanes * 8,
      maxComputeWorkgroupSizeX: lanes, maxComputeInvocationsPerWorkgroup: lanes, maxComputeWorkgroupsPerDimension: 4096 }
    const name = 'group' + keys
    const plan = attentionPlan(name, config, limits, { output: true })
    assert.deepEqual([plan.rows, plan.span, plan.lanes, plan.bytes], [2, span, lanes, limits.maxComputeWorkgroupStorageSize])
    for (const [limit, value] of Object.entries(limits))
      assert.equal(attentionPlan(name, config, { ...limits, [limit]: value - 1 }), undefined)
    assert.equal(attentionPlan(name, { ...config, heads: config.heads - 1 }, limits), undefined)
    assert.match(attentionPlan(name, config, limits, { cache: true }).code, /keys: array<vec4h>/)
  }
})

test('register stripes fit the portable limits and require half storage for 32 keys', () => {
  for (const key of ['7b', '14b']) for (const [name, { rows, keys }] of Object.entries(registerTiles)) {
    const config = { ...models[key], context: 8192 }
    const span = config.heads / config.kvHeads
    const lanes = rows * span / 2 * Math.min(16, keys)
    const bytes = (keys === 32 ? 256 : 512) * keys + rows * span * (keys * 4 + 8)
    const limits = { maxComputeWorkgroupStorageSize: bytes, maxComputeWorkgroupSizeX: lanes,
      maxComputeInvocationsPerWorkgroup: lanes, maxComputeWorkgroupsPerDimension: 8192 / rows }
    assert.ok(bytes <= 16384 && lanes <= 256)
    for (const cache of [false, true]) {
      const plan = attentionPlan(name, config, limits, { cache })
      if (keys === 32 && !cache) {
        assert.equal(plan, undefined)
        continue
      }
      assert.deepEqual([plan.rows, plan.span, plan.lanes, plan.bytes], [rows, span, lanes, bytes])
      for (const [limit, value] of Object.entries(limits))
        assert.equal(attentionPlan(name, config, { ...limits, [limit]: value - 1 }, { cache }), undefined)
    }
  }
})
