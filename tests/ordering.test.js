import assert from 'node:assert/strict'
import test from 'node:test'
import { orders } from '../src/ordering.js'
import { downResources } from '../src/down.js'
import { gateResources } from '../src/gate.js'
import { geometry } from '../src/panels.js'
import { coordinates } from './ordering.js'
import { slabArms, slabPlan, liveChunk } from '../bench/tiles/slabs.js'

test('token bands enumerate each channel, row tile and K partition exactly once', () => {
  for (const order of orders) for (const width of [1, 7, 64, 344]) for (const parts of [1, 2, 4, 8])
    for (let tiles = 1; tiles <= 16; tiles++) {
      const ids = coordinates(width, tiles, parts, order)
      assert.equal(ids.length, width * tiles * parts)
      assert.equal(new Set(ids).size, ids.length)
      assert.ok(ids.every(i => i >= 0 && i < ids.length))
    }
})

test('slab limits include the entire eight-part scratch and both dispatch axes', () => {
  for (const capacity of [64, 128, 256]) {
    const bytes = capacity * 65536
    const limits = { maxStorageBufferBindingSize: bytes, maxBufferSize: bytes,
      maxComputeInvocationsPerWorkgroup: 64, maxComputeWorkgroupSizeX: 64,
      maxComputeWorkgroupStorageSize: 6144, maxComputeWorkgroupsPerDimension: capacity }
    const down = (order, change) => downResources({ order, parts: 8 }, geometry(16, 32, 64),
      11008, 2048, capacity, { ...limits, ...change })
    for (const order of orders) {
      assert.equal(down(order).scratchBytes, bytes)
      for (const key of Object.keys(limits)) assert.equal(down(order, { [key]: limits[key] - 1 }), undefined)
    }
    assert.equal(down('invalid'), undefined)
    assert.equal(gateResources({ order: 'invalid' }, geometry(32), 2048, 11008, capacity, limits), undefined)
  }
  const arms = slabArms('3', 'capacity')
  assert.deepEqual([42, 128, 129, 225, 256, 480].map(n => liveChunk(arms.Adaptive, n)), [64, 64, 128, 128, 128, 256])
  assert.equal(arms.Fixed.capacity, 256)
  assert.equal(liveChunk(arms.Fixed, 480), 64)
  assert.deepEqual(arms.A, slabPlan())
  assert.deepEqual(arms.P, slabPlan())
})

test('only optimized 3B defaults to 128 and production measures it against frozen 64', async () => {
  const { defaultPrefillPlan } = await import('../src/model.js')
  const { down: { shape, ...down }, shapes, tiles, ...base } = defaultPrefillPlan('3b')
  assert.equal(tiles.attention, 'pair32')
  assert.equal(shapes.ffn_down.channels, 16) // narrow fallback
  assert.deepEqual({ ...base, down, shapes: { ...shapes, ffn_down: shape } }, { ...slabPlan(128), prune: true })
  assert.equal(defaultPrefillPlan('fp16'), undefined)
  for (const mode of ['production', 'edges']) {
    assert.deepEqual(slabArms('3', mode), { A: slabPlan(64), P: null })
    for (const [size, variant] of [['0.5', 'q4_0'], ['1.5', '1.5b']]) {
      const plan = defaultPrefillPlan(variant)
      assert.equal(plan.capacity, 64)
      assert.deepEqual(slabArms(size, mode), { A: plan, P: null })
    }
  }
})
