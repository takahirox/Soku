import test from 'node:test'
import assert from 'node:assert/strict'
import { connect } from '../src/gpu.js'
import { subgroupWidth } from '../src/subgroups.js'
import { subgroupRmsHalf } from '../src/kernels.js'
import { subgroupAttention } from '../src/attention.js'
import { split } from '../src/q4.js'
import { models } from '../src/gguf.js'
import { subgroupArms, subgroupBase } from '../bench/tiles/subgroups.js'

test('request only advertised optional features and retry on a fresh adapter retaining f16', async () => {
  for (const advertised of [false, true]) {
    const requests = []
    const api = { async requestAdapter() {
      const features = new Set(['shader-f16'])
      if (advertised) features.add('subgroups')
      return { features, async requestDevice({ requiredFeatures }) {
        requests.push(requiredFeatures)
        if (requiredFeatures.includes('subgroups')) throw Error('Unavailable')
        return { features: new Set(requiredFeatures), addEventListener() {}, lost: new Promise(() => {}),
          limits: { maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256,
            maxComputeWorkgroupStorageSize: 16384, maxComputeWorkgroupsPerDimension: 65535,
            maxStorageBuffersPerShaderStage: 8 } }
      } }
    } }
    const gpu = await connect(api, true, true)
    assert.equal(gpu.info.shaderF16, true)
    assert.ok(!gpu.info.subgroups)
    assert.deepEqual(requests, advertised ? [['shader-f16', 'subgroups'], ['shader-f16']] : [['shader-f16']])
  }
})

test('subgroup and invocation IDs form complete stripes independently of local numbering', () => {
  for (const size of [4, 8, 16, 32, 64, 128]) {
    assert.equal(subgroupWidth({ subgroupMinSize: size }), size < 16 ? 0 : Math.min(size, 32))
    for (const cols of [4, 8]) {
      for (const count of [Math.ceil(64 / size), Math.ceil(64 / size) + 1]) {
        const full = size >= cols && size * count === 64
        const lanes = new Set()
        for (let local = 0; local < 64; local++) {
          const rank = (local * 17 + 13) % 64
          const id = rank % count, sub = Math.floor(rank / count)
          const lane = full ? id * size + sub : local
          lanes.add(lane)
          if (!full) continue
          for (let k = 0; k < 16; k++) {
            const source = sub - lane % cols + k % cols
            assert.ok(source >= 0 && source < size)
            const owner = id * size + source
            assert.equal(Math.floor(owner / cols), Math.floor(lane / cols))
            assert.equal(k - k % cols + owner % cols, k)
          }
        }
        assert.equal(lanes.size, 64)
      }
    }
  }
})

test('only opt-in arms change the current adaptive gate and split-down graph', () => {
  const { A, B, C, D } = subgroupArms('3', 'final')
  assert.equal(A, null)
  assert.deepEqual(D.subgroups, { ...B.subgroups, ...C.subgroups })
  const { subgroups, ...base } = D
  assert.deepEqual(base, subgroupBase('3'))
  assert.deepEqual(base.gate, { tail: 'adaptive', fma: true })
  assert.equal(base.down.parts, 8)
  assert.equal(base.down.fma, true)
  assert.equal(subgroupRmsHalf.match(/workgroupBarrier/g).length, 1)
  assert.equal(subgroupAttention(models['3b'], 32).bytes, 0)
  const code = split.panel(11008, 'write', base.shapes.ffn_down, true, true, false, { shuffle: true })
  assert.match(code, /subgroupShuffle/)
  assert.doesNotMatch(code, /var<workgroup> inputs/)
})
