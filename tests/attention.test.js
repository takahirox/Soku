import test from 'node:test'
import assert from 'node:assert/strict'
import { reference } from '../bench/attention/operators.js'
import { attentionPlan } from '../src/attention.js'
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
