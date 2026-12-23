import assert from 'node:assert/strict'
import test from 'node:test'
import { combinations } from '../bench/tiles/combined.js'
import { selectedPlan } from '../bench/tiles/precision.js'
import { isolate } from '../bench/tiles/workload.js'

function harness(batchPlan) {
  const device = {
    features: new Set(),
    queue: { onSubmittedWorkDone() {}, writeBuffer() {} },
    createCommandEncoder: () => ({ beginComputePass: () => ({ end() {} }) }),
  }
  const gpu = { batchPlan, device, submit() {}, check() {} }
  const groups = {}
  function kernel(label) {
    groups[label] = new Set()
    return { bindings: [{}], run: (_, y) => groups[label].add(y) }
  }
  return { model: { gpu }, groups, kernel }
}

test('combined and precision operator timings dispatch 32 rows on the 3B plan', async () => {
  const { B, J } = combinations('3b')
  for (const [plan, expected] of [
    [B, { rms: 32, swiglu: 32, 'batch.qkv': 2, ffn_gate: 1 }],
    [J, { rms: 32, swiglu: 32, 'batch.joint': 1, attn_q: 2 }],
    [selectedPlan('3'), { rms: 32, 'batch.qkv': 2, 'batch.swiglu': 1, ffn_down: 2 }],
  ]) {
    const { model, groups, kernel } = harness(plan)
    const projections = Object.fromEntries(Object.keys(expected).map(label => [label, kernel(label)]))
    const result = await isolate({ model, projections }, false, true)
    assert.equal(result.rows, 32)
    for (const [label, count] of Object.entries(expected))
      assert.deepEqual([...groups[label]], [count], label)
  }
})

test('isolated RoPE dispatches one group per prompt row and one for table setup', async () => {
  for (const label of ['rope', 'rope.lookup']) {
    const { model, groups, kernel } = harness(selectedPlan('3'))
    const rotations = { [label]: kernel(label) }
    if (label === 'rope.lookup') rotations['rope.init'] = kernel('rope.init')
    const result = await isolate({ model, rotations }, false, false, true)
    assert.deepEqual([...groups[label]], [42, 33, 64])
    assert.deepEqual(Object.keys(result.samples).slice(0, 3), ['0/42', '192/33', '448/64'])
    if (rotations['rope.init']) assert.deepEqual([...groups['rope.init']], [1])
  }
})
