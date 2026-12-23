import test from 'node:test'
import assert from 'node:assert/strict'
import { connect } from '../src/gpu.js'
import { supported } from '../src/panels.js'
import { plan } from '../bench/mixed/plans.js'
import { models } from '../src/gguf.js'

test('panels require compatible dimensions, feature and workgroup memory', () => {
  const candidate = plan(true, { attn_k: 'deep' })
  const limits = { maxComputeWorkgroupStorageSize: 8192 }
  const features = new Set(['shader-f16'])
  assert.ok(supported(candidate, models['3b'], limits, features))
  assert.ok(!supported(candidate, models['3b'], limits, new Set()))
  assert.ok(!supported(candidate, models['3b'], { maxComputeWorkgroupStorageSize: 8191 }, features))
  assert.ok(!supported(candidate, { ...models['3b'], width: 96 }, limits, features))
  assert.ok(!supported({ ...candidate, half: false }, models['3b'], limits, features))
  assert.ok(supported(plan(false), models['3b'], limits, new Set()))
})

test('request shader-f16 only on demand and retry an optional device failure without it', async () => {
  const calls = []
  const features = new Set()
  const api = { requestAdapter: async () => ({ features, requestDevice: async options => {
    calls.push(options.requiredFeatures)
    if (options.requiredFeatures) throw Error('Optional device failed')
    return {
      limits: { maxStorageBuffersPerShaderStage: 5, maxComputeInvocationsPerWorkgroup: 64,
        maxComputeWorkgroupSizeX: 64, maxComputeWorkgroupsPerDimension: 32768,
        maxComputeWorkgroupStorageSize: 8192 },
      lost: new Promise(() => {}), addEventListener() {},
    }
  } }) }
  await connect(api, true)
  features.add('shader-f16')
  await connect(api)
  await connect(api, true)
  assert.deepEqual(calls, [undefined, undefined, ['shader-f16'], undefined])
})

test('combined plans bound storage, bias uniforms and the second FFN panel', async () => {
  const { canCombine, tuned, pairStorage } = await import('../src/panels.js')
  const config = models['3b']
  const plan = { ...tuned(config.width), ffn: 'swiglu', qkv: true }
  const limits = { maxStorageBuffersPerShaderStage: 7, maxUniformBuffersPerShaderStage: 3,
    maxBindingsPerBindGroup: 10, maxUniformBufferBindingSize: 8192, maxComputeWorkgroupStorageSize: 6144 }
  assert.equal(pairStorage(plan.shapes.ffn_gate, true), 6144)
  assert.ok(canCombine(plan, config, limits))
  for (const key in limits) assert.ok(!canCombine(plan, config, { ...limits, [key]: limits[key] - 1 }))
  assert.ok(!canCombine({ ...plan, reuse: true }, config, limits))
  assert.ok(!canCombine({ ...plan, half: false }, config, limits))
  assert.ok(canCombine({ ...plan, qkv: false, ffn: 'joint' }, config,
    { ...limits, maxStorageBuffersPerShaderStage: 5, maxUniformBuffersPerShaderStage: 1 }))
})
