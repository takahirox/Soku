import assert from 'node:assert/strict'
import test from 'node:test'
import { defaultPrefillPlan } from '../src/model.js'
import { ffnTile, projectionTile } from '../src/tiles.js'
import { gateKernel } from '../src/gate.js'
import { downKernel } from '../src/down.js'
import { split } from '../src/q4.js'
import { wideArms, expectedSlabPlan } from '../bench/tiles/wide.js'
import { fullTiles, projectionTiles, downWork, refineArms } from '../bench/tiles/refine.js'
import { gateWork } from '../bench/tiles/gate.js'

test('only 3B adopts the projection arm and preserves independent pre-#69 controls', () => {
  const base = wideArms('3').D
  const { A, P, B, C, D } = refineArms('3', base, 'final')
  assert.deepEqual(A, base)
  assert.deepEqual(P, base)
  assert.deepEqual(B.tiles.refine, { down: { full: fullTiles.balanced } })
  assert.deepEqual(C.tiles.refine, { qkv: projectionTiles.squareFma, output: projectionTiles.squareFma })
  assert.deepEqual(D.tiles.refine, { ...B.tiles.refine, ...C.tiles.refine })
  const production = refineArms('3', base, 'production')
  assert.deepEqual(production, { A, P, C: null })
  assert.deepEqual(expectedSlabPlan('3', production), C)
  assert.deepEqual(defaultPrefillPlan('3b').tiles, C.tiles)
  for (const [size, variant] of [['0.5', 'q4_0'], ['1.5', '1.5b']]) {
    assert.deepEqual(refineArms(size, base, 'production'), { A: null, P: null })
    assert.equal(defaultPrefillPlan(variant).tiles, undefined)
  }
})

const limits = { maxComputeWorkgroupStorageSize: 16384, maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupsPerDimension: 1024,
  maxBindingsPerBindGroup: 11, maxUniformBuffersPerShaderStage: 4 }

test('projection tiles require complete lane, matrix and bias ranges and one extra QKV uniform', () => {
  for (const shape of Object.values(projectionTiles)) {
    const fit = overrides => projectionTile(shape, 2048, 256, 128, { ...limits, ...overrides })
    const tile = fit()
    assert.equal(tile.bytes, (shape.rows + shape.channels) * shape.depth * 2)
    for (const [key, value] of Object.entries({ maxComputeWorkgroupStorageSize: tile.bytes,
      maxComputeInvocationsPerWorkgroup: tile.lanes, maxComputeWorkgroupSizeX: tile.lanes,
      maxComputeWorkgroupsPerDimension: 2560 / tile.channels, maxBindingsPerBindGroup: 11,
      maxUniformBuffersPerShaderStage: 4 })) assert.equal(fit({ [key]: value - 1 }), undefined)
    assert.equal(projectionTile(shape, 2048, 255, 128, limits), undefined)
  }
})

test('every mixed FFN length uses disjoint offsets and a single live reduction', () => {
  const base = defaultPrefillPlan('3b')
  const gpu = { kernel(label, code, buffers, x) {
    return (pass, y) => pass.push({ label, x, y, code, buffers })
  } }
  for (const pair of [true, false]) for (const prefix of [false, true])
  for (const full of [undefined, ...Object.values(fullTiles)]) {
    const [name, n, m] = pair ? ['gate', 2048, 11008] : ['down', 11008, 2048]
    const fit = t => ffnTile(t, pair, n, m, 128, limits)
    const plan = { ...base[name], parts: pair ? 1 : 8, capacity: 128, tile: fit(base.tiles[name]),
      full: fit(full), prefix, panels: n / 64 }
    if (full) assert.ok(plan.full)
    const shape = base.down.shape
    const run = pair ? gateKernel(gpu, split, n, m, base.shapes.ffn_gate, plan, [], null, 'step') :
      downKernel(gpu, split, n, m, 'add', shape, true, plan, [], 'scratch', { lanes: 128 })
    for (let length = 1; length <= 128; length++) {
      const pass = []
      run(pass, length)
      const work = pair ? gateWork(length, n, m, plan) : downWork(length, n, m, plan, shape)
      assert.deepEqual(pass.map(({ x, y }) => [x, y]), work.groups)
      if (!pair) {
        const finish = pass.pop()
        assert.equal(finish.label, 'down.norm')
        assert.equal(finish.y, length)
        assert.equal(finish.buffers[0], 'scratch')
      }
      let row = 0
      for (const { code, buffers, y } of pass) {
        const [, start, rows] = code.match(/let token = (?:(\d+)u \+ )?group.y (?:\/ 8u )?\* (\d+)u;/)
        assert.equal(Number(start ?? 0), row)
        const large = length === 128 && full ? 128 : length % 64 === 0 || prefix && length >= 64 ? 64 : 0
        if (!row && large) assert.equal(+rows, large)
        if (!pair) {
          assert.equal(buffers[2], 'scratch')
          assert.ok(code.includes('part * ' + (rows === '128' ? 344 : 172) + 'u / 8u'))
        }
        row += +rows * y / plan.parts
        assert.ok(row <= 128)
      }
      assert.ok(row >= length && row - length < (pair ? 32 : 16))
    }
  }
})
