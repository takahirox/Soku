import assert from 'node:assert/strict'
import test from 'node:test'
import { downKernel, downResources } from '../src/down.js'
import { geometry } from '../src/panels.js'
import { split } from '../src/q4.js'
import { screens } from '../bench/tiles/down.js'

const limits = {
  maxComputeInvocationsPerWorkgroup: 128, maxComputeWorkgroupSizeX: 128,
  maxComputeWorkgroupStorageSize: 16384, maxComputeWorkgroupsPerDimension: 128,
  maxStorageBufferBindingSize: 4194304, maxBufferSize: 4194304,
}
const narrow = geometry(16, 16, 64)
const plan = (options, overrides = {}, shape = narrow) =>
  downResources(options, shape, 11008, 2048, 64, { ...limits, ...overrides })

test('down schedules reject unsupported partitions, register tiles, grids and scratch', () => {
  for (const invalid of [{ parts: 3 }, { lanes: 128 }, { unroll: 3 }, { parts: 2, tree: true }])
    assert.equal(plan(invalid), undefined)
  for (const key of ['maxStorageBufferBindingSize', 'maxBufferSize'])
    assert.equal(plan({ parts: 8 }, { [key]: 4194303 }), undefined)
  for (const key of ['maxComputeWorkgroupSizeX', 'maxComputeInvocationsPerWorkgroup'])
    assert.equal(plan({ lanes: 128 }, { [key]: 127 }, geometry(16, 32, 64)), undefined)
  assert.equal(plan({}, { maxComputeWorkgroupsPerDimension: 127 }), undefined)
  assert.equal(plan({}, { maxComputeWorkgroupStorageSize: 4095 }), undefined)
  assert.equal(downResources({ parts: 8 }, narrow, 448, 2048, 64, limits), undefined)
  assert.equal(plan({ parts: 8 }).scratchBytes, 4194304)
  assert.equal(plan({ fma: true }).scratchBytes, 0)
})

test('down screen dispatches whole partial tiles, then reduces only live rows', () => {
  for (const { shape = narrow, ...options } of Object.values(screens).flat()) {
    const resources = plan(options, {}, shape)
    const { parts, fma, unroll } = resources
    const gpu = { kernel(label, code, bindings, x) {
      if (label === 'matmul.q4_0') {
        assert.equal(code.match(/= fma\(/g)?.length ?? 0, fma ? 4 * unroll * shape.rows / resources.stride : 0)
        assert.equal(bindings[2], parts > 1 ? 'scratch' : 'output')
      } else assert.deepEqual(bindings, ['scratch', 'output'])
      return (pass, y) => pass.push([label, x, y])
    } }
    const run = downKernel(gpu, split, 11008, 2048, 'add', shape, true, resources,
      ['input', 'weight', 'output'], 'scratch')
    for (const rows of [1, 32, 33, 63, 64]) {
      const pass = []
      run(pass, rows)
      assert.deepEqual(pass, [['matmul.q4_0', 2048 / shape.channels, Math.ceil(rows / shape.rows) * parts],
        ...(parts > 1 ? [['down.reduce', 8, rows]] : [])])
    }
  }
})

test('K-major split down accounts for pitch independently of split scratch', () => {
  const shape = geometry(16, 32, 64)
  const options = { fma: true, parts: 8, panel: 'padded' }
  const fit = bytes => plan(options, { maxComputeWorkgroupStorageSize: bytes }, shape)
  assert.equal(fit(6655), undefined)
  assert.equal(fit(6656).scratchBytes, 4194304)
  assert.equal(plan({ ...options, fma: false }), undefined)
  const code = split.panel(11008, 'write', shape, true, true, false, fit(6656))
  assert.match(code, /weights: array<vec4h, 576>/)
  assert.match(code, /let wx = vec4f\(weights\[base/)
  assert.equal(code.match(/workgroupBarrier/g).length, 2)
})
