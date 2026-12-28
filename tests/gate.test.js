import assert from 'node:assert/strict'
import test from 'node:test'
import { gateKernel, gateResources, gateTiles } from '../src/gate.js'
import { geometry } from '../src/panels.js'
import { split } from '../src/q4.js'

const limits = {
  maxComputeInvocationsPerWorkgroup: 64, maxComputeWorkgroupSizeX: 64,
  maxComputeWorkgroupStorageSize: 6144, maxComputeWorkgroupsPerDimension: 344,
  maxStorageBufferBindingSize: 22544384, maxBufferSize: 22544384,
  maxBindingsPerBindGroup: 5, maxStorageBuffersPerShaderStage: 4,
  maxUniformBuffersPerShaderStage: 1, maxUniformBufferBindingSize: 8,
}
const shape = geometry(32, 32, 32)
const resources = (options, overrides) => gateResources(options, shape, 2048, 11008, 64, { ...limits, ...overrides })

test('gate setup checks bindings, dispatch, staging and the entire pair scratch', () => {
  assert.equal(resources({ parts: 4 }).scratchBytes, 22544384)
  for (const [key, value] of Object.entries(limits))
    assert.equal(resources({ parts: 4 }, { [key]: value - 1 }), undefined, key)
  for (const invalid of [{ parts: 8 }, { parts: 3 }, { tail: 'unknown' }, { fma: 1 }])
    assert.equal(resources(invalid), undefined)
  assert.equal(gateResources({ parts: 4 }, shape, 96, 64, 64, limits), undefined)
})

test('gate dispatch covers every live row once per partition then reduces once', () => {
  for (const capacity of [64, 128, 256]) for (const tail of ['fixed', 'mask', 'prefix', 'adaptive']) for (const parts of [1, 2, 4]) {
    const gpu = { kernel(label, code, bindings, x) {
      if (label === 'gate.reduce') return (pass, y) => pass.push(['reduce', x, y])
      assert.equal(bindings[2], parts > 1 ? 'scratch' : 'out')
      assert.equal(code.includes('exp('), parts === 1)
      assert.equal(code.match(/workgroupBarrier/g).length, 2)
      assert.equal(code.includes('step.x'), bindings[4] === 'step')
      const [, offset, rows] = code.match(/let token = (?:(\d+)u \+ )?group.y (?:\/ \d+u )?\* (\d+)u;/)
      return (pass, y) => pass.push([Number(offset ?? 0), +rows, x, y])
    } }
    const plan = gateResources({ parts, tail }, shape, 2048, 11008, capacity,
      { ...limits, maxBufferSize: 2 ** 27, maxStorageBufferBindingSize: 2 ** 27 })
    const run = gateKernel(gpu, split, 2048, 11008, shape, plan,
      ['input', 'gate', 'out', 'up'], 'scratch', 'step')
    for (let length = 1; length <= capacity; length++) {
      const pass = []
      run(pass, length)
      if (parts > 1) assert.deepEqual(pass.pop(), ['reduce', 43, length])
      const visits = Array(length).fill(0)
      for (const [offset, rows, x, y] of pass) {
        assert.equal(x, 344)
        for (let i = 0; i < y; i++) for (let j = 0; j < rows; j++) {
          const row = offset + Math.floor(i / parts) * rows + j
          assert.ok(row < capacity)
          if (row < length) visits[row]++
        }
      }
      assert.ok(visits.every(v => v === parts))
      assert.equal(gateTiles(length, tail).reduce((sum, t) => sum + t.live, 0), length)
    }
  }
})

test('FMA-ready gate pads both panels without adding a barrier', () => {
  const options = { fma: true, panel: 'padded' }
  assert.equal(resources(options), undefined)
  assert.equal(resources({ panel: 'major' }), undefined)
  assert.equal(resources({ fma: true, panel: 'unknown' }), undefined)
  const plan = resources(options, { maxComputeWorkgroupStorageSize: 6656 })
  const code = split.combined(2048, 'swiglu', shape, true, 0, { norm: true, gate: true }, true, plan)
  assert.equal(code.match(/array<vec4h, 288>/g).length, 2)
  assert.equal(code.match(/workgroupBarrier/g).length, 2)
  assert.match(code, /let uwx = vec4f\(upWeights\[base/)
})
