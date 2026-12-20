import test from 'node:test'
import assert from 'node:assert/strict'
import { setupFusion } from '../src/qwen.js'
import { SetupError } from '../src/gpu.js'

const limits = {
  maxStorageBuffersPerShaderStage: 5, maxComputeInvocationsPerWorkgroup: 64,
  maxComputeWorkgroupSizeX: 64, maxComputeWorkgroupsPerDimension: 32768,
  maxComputeWorkgroupStorageSize: 4096,
}

test('FFN fusion respects compute limits and format independently of adapter names', async () => {
  const gpu = { device: { limits }, setupOptional: (_, build) => build() }
  assert.equal(await setupFusion(gpu, 'q4_0', () => true), true)
  for (const key of Object.keys(limits)) {
    const device = { limits: { ...limits, [key]: limits[key] - 1 } }
    assert.equal(await setupFusion({ ...gpu, device }, 'q4_0', assert.fail), undefined)
  }
  assert.equal(await setupFusion(gpu, 'f16', assert.fail), undefined)
})

test('FFN fallback covers healthy optional setup only', async () => {
  const gpu = { device: { limits }, setupOptional() { throw new SetupError('invalid pipeline') }, check() {} }
  assert.equal(await setupFusion(gpu, 'q4_0', assert.fail), undefined)
  gpu.check = () => { throw Error('device lost') }
  await assert.rejects(setupFusion(gpu, 'q4_0'), /device lost/)
  gpu.setupOptional = () => { throw Error('scope failure') }
  await assert.rejects(setupFusion(gpu, 'q4_0'), /scope failure/)
  gpu.setupOptional = (_, build) => build()
  const run = await setupFusion(gpu, 'q4_0', () => () => { throw Error('dispatch failed') })
  assert.throws(run, /dispatch failed/)
})
