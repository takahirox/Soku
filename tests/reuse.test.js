import assert from 'node:assert/strict'
import test from 'node:test'
import { attentionPlan, headTiles } from '../src/attention.js'
import { models } from '../src/gguf.js'
import { tiledQ4 } from '../src/q4.js'
import { rowsPerShard } from '../src/qwen.js'
import { reuseArms } from '../bench/tiles/reuse.js'
import { selectedPlan } from '../bench/tiles/precision.js'

test('unpack each shard independently, including offset views and all binary16 patterns', () => {
  const n = 128, stride = n / 32
  const source = new Uint8Array((rowsPerShard + 16) * stride * 18 + 4).subarray(2, -2)
  const view = new DataView(source.buffer, source.byteOffset)
  for (let b = 0; b < source.length / 18; b++) {
    view.setUint16(18 * b, b, true)
    for (let i = 2; i < 18; i++) source[18 * b + i] = b * 37 + (b >>> 7) + i
  }
  const copy = source.slice()
  for (const depth of [1, 2]) {
    const { pack } = tiledQ4(n, depth)
    for (const shard of [source.subarray(0, -16 * stride * 18), source.subarray(-16 * stride * 18)]) {
      const scratch = new Uint8Array(shard.length + 8).fill(71)
      const result = pack(shard, scratch.subarray(4))
      assert.equal(result.length, shard.length)
      assert.equal(scratch[3], 71)
      assert.equal(scratch.at(-4), 71)
      const unpacked = new Uint8Array(shard.length)
      for (let b = 0; b < shard.length / 18; b++) {
        const tile = Math.floor(b / stride / 16)
        const panel = Math.floor((b % stride) / depth)
        const channel = Math.floor(b / stride) % 16
        const p = ((tile * stride / depth + panel) * 16 + channel) * depth + b % depth
        const scale = result.length / 18 * 16 + p * 2
        unpacked.set(result.subarray(scale, scale + 2), b * 18)
        unpacked.set(result.subarray(p * 16, p * 16 + 16), b * 18 + 2)
      }
      assert.deepEqual(unpacked, shard)
    }
    assert.throws(() => pack(source.subarray(18 * stride)), /complete/)
    assert.throws(() => pack(source, source.subarray(2)), /staging/)
  }
  assert.deepEqual(source, copy)
  assert.throws(() => tiledQ4(96, 2))
  assert.throws(() => tiledQ4(n, 3))
})

test('cross-head workgroups fit exact limits and never span KV heads', () => {
  const config = models['3b']
  for (const [name, [span, rows, stage]] of Object.entries(headTiles)) {
    const lanes = 16 * span * rows
    const limits = { maxComputeWorkgroupStorageSize: 8192 + lanes * 8 + (stage ? span * rows * 512 : 0),
      maxComputeInvocationsPerWorkgroup: lanes, maxComputeWorkgroupSizeX: lanes }
    const plan = attentionPlan(name, config, limits)
    assert.equal(plan.bytes, limits.maxComputeWorkgroupStorageSize)
    assert.equal(plan.rows * plan.span * 16, lanes)
    for (const [key, value] of Object.entries(limits))
      assert.equal(attentionPlan(name, config, { ...limits, [key]: value - 1 }), undefined)
    assert.equal(attentionPlan(name, models.q4_0, limits), undefined)
  }
})

test('3B factorial keeps the production projection and precision choices', () => {
  const { A, B, C, D } = reuseArms('3', 'final')
  const base = selectedPlan('3')
  assert.equal(A, null)
  assert.deepEqual(B, { ...base, packing: 2 })
  assert.deepEqual(C, { ...base, attention: 'h4' })
  assert.deepEqual(D, { ...B, attention: C.attention })
  const alt = reuseArms('3', 'alternate')
  assert.deepEqual(alt.B, { ...base, packing: 1 })
  assert.deepEqual(alt.C, { ...base, attention: 'h8' })
  assert.deepEqual(alt.D, { ...alt.B, attention: alt.C.attention })
  for (const size of ['0.5', '1.5', '3'])
    assert.deepEqual(reuseArms(size, 'production'), { A: null, P: selectedPlan(size) })
})
