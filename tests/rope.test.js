import assert from 'node:assert/strict'
import test from 'node:test'
import { models, context } from '../src/gguf.js'
import { supportsRopeTable } from '../src/qwen.js'

test('RoPE table needs one additional binding, a full table and the existing compute limits', () => {
  for (const config of Object.values(models)) {
    const bytes = context * config.headSize * 4
    const limits = {
      maxStorageBuffersPerShaderStage: 6, maxBindingsPerBindGroup: 7,
      maxStorageBufferBindingSize: bytes, maxBufferSize: bytes,
      maxComputeInvocationsPerWorkgroup: config.headSize, maxComputeWorkgroupSizeX: config.headSize,
      maxComputeWorkgroupsPerDimension: 32768, maxComputeWorkgroupStorageSize: 2048,
    }
    assert.ok(supportsRopeTable(limits, config))
    for (const [key, value] of Object.entries(limits))
      assert.equal(supportsRopeTable({ ...limits, [key]: value - 1 }, config), false, key)
    assert.equal(supportsRopeTable(limits, { headSize: 32 }), false)
  }
})
