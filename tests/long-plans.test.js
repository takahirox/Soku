import assert from 'node:assert/strict'
import test from 'node:test'
import { plans, schedule } from '../bench/long/plans.js'
import { defaultPrefillPlan } from '../src/model.js'
import { models } from '../src/gguf.js'
import { downResources } from '../src/down.js'
import { selectBatch } from '../src/qwen.js'

test('long factorial preserves main and isolates attention and slab length', () => {
  for (const name of ['7b', '14b']) {
    const { main, chunk128, chunk256, wide, tuned, tuned256, group16, shared16, pair, paired } = plans(name)
    assert.deepEqual(defaultPrefillPlan(name), name === '7b' ? shared16 : plans(name).shared8)
    assert.equal(main.capacity, 64)
    assert.equal(main.attention, 'combined')
    assert.equal(main.tiles, undefined)
    assert.deepEqual(chunk128, { ...main, capacity: 128 })
    assert.deepEqual(chunk256, { ...main, capacity: 256 })
    assert.deepEqual(tuned, { ...wide, capacity: 128 })
    assert.deepEqual(tuned256, { ...wide, capacity: 256 })
    for (const [alone, combined, attention] of [[group16, shared16, 'group16'], [pair, paired, 'pair32']]) {
      assert.deepEqual(alone, { ...main, attention })
      assert.deepEqual(combined, { ...tuned, tiles: { ...tuned.tiles, attention } })
    }
  }
  const { main, current } = plans('3b')
  assert.deepEqual(main, current)
  const names = ['main', 'tuned', 'group16', 'shared16']
  const rounds = schedule(names)
  assert.equal(rounds.length, 3)
  for (const order of rounds) assert.deepEqual([...order].sort(), [...names].sort())
  assert.throws(() => schedule(['main', 'main']))
})

test('long graphs respect scratch and slab limits independently', () => {
  for (const name of ['7b', '14b']) {
    const config = models[name]
    const { width, hidden } = config
    const plan = plans(name).tuned256
    const limits = { maxComputeWorkgroupStorageSize: 16384, maxComputeWorkgroupSizeX: 256,
      maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBuffersPerShaderStage: 8, maxStorageBufferBindingSize: 256 * width * 32, maxBufferSize: 1 << 27 }
    const fit = l => downResources(plan.down, plan.down.shape, hidden, width, 256, l)
    assert.equal(fit(limits).scratchBytes, limits.maxStorageBufferBindingSize)
    assert.equal(fit({ ...limits, maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize - 1 }), undefined)
    assert.equal(selectBatch('q4_0', { ...limits, maxBufferSize: hidden * 256 * 4 - 1 }, config, plan).capacity, 128)
  }
})

test('cache and register trials change only the intended settings from #73', () => {
  for (const name of ['7b', '14b']) {
    const arms = plans(name)
    const { control, cache } = arms
    assert.deepEqual(control, name === '7b' ? arms.shared16 : arms.shared8)
    assert.deepEqual(cache, { ...control, epilogue: { ...control.epilogue, cache: true } })
    for (const attention of ['reg8', 'reg16', 'reg4x16', 'reg32']) {
      const tiles = { ...control.tiles, attention }
      if (attention !== 'reg32') assert.deepEqual(arms[attention], { ...control, tiles })
      else assert.equal(arms[attention], undefined)
      assert.deepEqual(arms[attention + 'half'], { ...cache, tiles })
    }
  }
})
