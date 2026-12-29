import assert from 'node:assert/strict'
import test from 'node:test'
import { defaultPrefillPlan } from '../src/model.js'
import { attentionPlan, bindAttention, kvTiles } from '../src/attention.js'
import { models } from '../src/gguf.js'
import { ffnTile, useTile } from '../src/tiles.js'
import { gateKernel } from '../src/gate.js'
import { downKernel } from '../src/down.js'
import { split } from '../src/q4.js'
import { expectedSlabPlan, gateTiles64, downTiles, wideArms } from '../bench/tiles/wide.js'
import { panelArms, slabArms } from '../bench/tiles/slabs.js'
import { epilogueArms } from '../bench/tiles/epilogue.js'
import { gateWork } from '../bench/tiles/gate.js'
import { attentionWork } from '../bench/tiles/wide-screen.js'

const limits = { maxComputeWorkgroupStorageSize: 16384, maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupsPerDimension: 1024 }

test('wide arms isolate each switch and leave production and small controls unforced', () => {
  const { A, P, B, C, D } = wideArms('3')
  assert.equal(A.tiles, undefined)
  assert.deepEqual(A, P)
  assert.equal(wideArms('3', 'production').D, null)
  assert.deepEqual(D.tiles, { ...B.tiles, ...C.tiles })
  assert.deepEqual(Object.keys(C.tiles), ['attention'])
  assert.equal(B.tiles.attention, undefined)
  for (const plan of [B, C, D]) {
    assert.equal(plan.capacity, 128)
    assert.equal(plan.prune, true)
  }
  const { refine, ...prior } = defaultPrefillPlan('3b').tiles
  assert.deepEqual(prior, D.tiles)
  for (const size of ['0.5', '1.5']) assert.deepEqual(wideArms(size), { A: null, P: null })
})

test('only unforced 3B arms expect the adopted FFN and attention tiles', () => {
  for (const [study, unforced] of [[slabArms, 'P'], [panelArms, 'C'], [epilogueArms, 'P'], [wideArms, 'D']]) {
    const arms = study('3', 'production')
    const expected = expectedSlabPlan('3', arms)
    assert.equal(arms[unforced], null)
    assert.deepEqual(expected.tiles, defaultPrefillPlan('3b').tiles)
    for (const [name, arm] of Object.entries(arms)) {
      const plan = arm ?? expected
      assert.equal(plan.tiles?.attention ?? plan.attention, name === unforced ? 'pair32' : 'combined')
      if (name !== unforced) assert.equal(plan.tiles, undefined)
    }
    for (const size of ['0.5', '1.5'])
      assert.equal(expectedSlabPlan(size, study(size, 'production')).tiles, undefined)
  }
})

test('large FFN tiles respect exact limits, FP32 FMA, split coverage and tail dispatches', () => {
  const config = wideArms('3').D
  for (const pair of [true, false]) for (const shape of Object.values(pair ? gateTiles64 : downTiles)) {
    const [n, m] = pair ? [2048, 11008] : [11008, 2048]
    const fit = overrides => ffnTile(shape, pair, n, m, 128, { ...limits, ...overrides })
    const tile = fit()
    assert.equal(tile.panels, n / tile.depth)
    assert.equal(fit({ maxComputeWorkgroupStorageSize: tile.bytes - 1 }), undefined)
    assert.equal(fit({ maxComputeWorkgroupsPerDimension: m / tile.channels - 1 }), undefined)
    for (const k of ['maxComputeWorkgroupSizeX', 'maxComputeInvocationsPerWorkgroup'])
      assert.equal(fit({ [k]: tile.lanes - 1 }), undefined)
    const gpu = { kernel(label, code, buffers, x) {
      return (pass, y) => pass.push({ label, x, y, code })
    } }
    const plan = { ...pair ? config.gate : config.down, parts: pair ? 1 : 8, capacity: 128, tile, panels: n / 64 }
    const run = pair ? gateKernel(gpu, split, n, m, config.shapes.ffn_gate, plan, [], null, 'step') :
      downKernel(gpu, split, n, m, 'add', config.shapes.ffn_down, true, plan, [], 'scratch', { lanes: 128 })
    for (let length = 1; length <= 128; length++) {
      const pass = []
      run(pass, length)
      const { x, y, code } = pass[0]
      if (useTile(tile, length)) {
        assert.deepEqual([x, y], [m / tile.channels, length / tile.rows * plan.parts])
        assert.match(code, /fma\(/)
        assert.ok(code.includes('@workgroup_size(' + tile.lanes + ')'))
        if (!pair) assert.ok(code.includes('part * ' + tile.panels + 'u / 8u'))
      }
      if (pair) assert.deepEqual(pass.map(p => [p.x, p.y]), gateWork(length, n, m, plan).groups)
      else {
        assert.equal(pass[1].label, 'down.norm')
        assert.equal(pass[1].y, length)
        if (!useTile(tile, length)) assert.equal(y, Math.ceil(length / 16) * 8)
      }
    }
  }
})

test('KV plans check storage, invocation and grid limits and preserve the one-row kernel', () => {
  for (const name of Object.keys(kvTiles)) {
    const fit = overrides => attentionPlan(name, models['3b'], { ...limits, ...overrides }, { output: true })
    const plan = fit()
    assert.equal(fit({ maxComputeWorkgroupStorageSize: plan.bytes - 1 }), undefined)
    assert.equal(fit({ maxComputeWorkgroupsPerDimension: 127 }), undefined)
    for (const k of ['maxComputeWorkgroupSizeX', 'maxComputeInvocationsPerWorkgroup'])
      assert.equal(fit({ [k]: plan.lanes - 1 }), undefined)
    const calls = []
    const gpu = { kernel: (label, code, bindings, x) => (_, y) => calls.push([code === plan.code, x, y]) }
    const run = bindAttention(gpu, [], 16, { ...plan, minRows: 64, short: attentionPlan('combined', models['3b'], limits) })
    for (const length of [1, 5, 63, 64, 128]) run(null, length)
    assert.deepEqual(calls, [[false, 16, 1], [false, 16, 2], [false, 16, 16], [true, 16, 16], [true, 16, 32]])
  }
  assert.equal(attentionWork('original', 0, 128, 16).barriers, 8704)
  assert.equal(attentionWork('direct64', 0, 128, 16).barriers, 1024)
  const work = attentionWork('pair32', 32, 3, 16)
  assert.equal(work.barriers, 16 * 4)
  assert.equal(work.logicalBytes.keys, (34 + 35) * 16 * 512)
})
