import test from 'node:test'
import assert from 'node:assert/strict'
import { connect } from '../src/gpu.js'
import { generate } from '../src/model.js'
import { selectBatch, supportsBatch, tileStorage } from '../src/qwen.js'
import { models } from '../src/gguf.js'

const limits = {
  maxComputeWorkgroupStorageSize: 8192, maxBufferSize: 622592, maxStorageBufferBindingSize: 622592,
  maxStorageBuffersPerShaderStage: 5, maxComputeInvocationsPerWorkgroup: 64,
  maxComputeWorkgroupSizeX: 64, maxComputeWorkgroupsPerDimension: 32768,
}

test('batch requires Q4, the serial backend and sufficient space for the tile and activations', () => {
  assert.ok(supportsBatch('q4_0', limits))
  assert.ok(!supportsBatch('f16', limits))
  for (const [key, value] of Object.entries(limits))
    assert.ok(!supportsBatch('q4_0', { ...limits, [key]: value - 1 }), key)
})

function mock(length) {
  const calls = []
  const prompt = Array.from({ length }, (_, i) => i)
  const tokens = { encode: () => prompt, decode: () => Uint8Array.of(65), eos: new Set([2]) }
  const forward = async (id, position, predict) => {
    calls.push([id, position, predict])
    return position < length ? [0, 1, 0] : [0, 0, 1]
  }
  return { calls, tokens, forward, gpu: {}, info: {} }
}

test('batch samples the last prompt once and decodes at the next position through EOS', async () => {
  const model = mock(496)
  model.prefill = async ids => {
    assert.deepEqual(ids, model.tokens.encode())
    return [0, 1, 0]
  }
  const result = await generate(model, { prompt: 'x', prefill: 'batch', maxNewTokens: 16 }, () => {})
  assert.deepEqual(model.calls, [[1, 496, true]])
  assert.deepEqual(result.ids, [1])
  assert.equal(result.reason, 'eos')
})

test('unsupported model uses serial prompt and only predicts on its last row', async () => {
  const model = mock(3)
  const result = await generate(model, { prompt: 'x', prefill: 'batch', maxNewTokens: 1 }, () => {})
  assert.deepEqual(model.calls, [[0, 0, false], [1, 1, false], [2, 2, true]])
  assert.equal(result.prefill, 'serial')
  assert.deepEqual(result.ids, [1])
})

test('cancelling short prefill suppresses output and the next request restarts at zero', async () => {
  const model = mock(42)
  const controller = new AbortController()
  const prompts = []
  model.prefill = async (ids, signal) => {
    prompts.push(ids)
    if (signal) controller.abort()
    return [0, 1, 0]
  }
  const options = { prompt: 'x', maxNewTokens: 2 }
  const stopped = await generate(model, options, () => assert.fail(), controller.signal)
  assert.equal(stopped.reason, 'stopped')
  assert.deepEqual(stopped.ids, [])
  assert.deepEqual(model.calls, [])
  const reset = await generate(model, options, () => {})
  assert.deepEqual(prompts, [model.tokens.encode(), model.tokens.encode()])
  assert.deepEqual(model.calls, [[1, 42, true]])
  assert.deepEqual(reset.ids, [1])
})

test('invalid budget or mode never starts prefill', async () => {
  const model = mock(511)
  model.prefill = () => assert.fail()
  for (const options of [{ maxNewTokens: 2 }, { maxNewTokens: 0 }, { prefill: 'unknown' }])
    await assert.rejects(generate(model, { prompt: 'x', prefill: 'batch', ...options }), /512|mode/)
  assert.deepEqual(model.calls, [])
})

test('automatic Q4 prefill depends on length and capability across layouts and adapter identities', async () => {
  const adapters = [
    { vendor: 'nvidia', architecture: 'ampere' }, { vendor: 'amd', architecture: 'rdna-3' },
    { vendor: 'intel', architecture: 'xe' }, { vendor: 'apple', architecture: 'metal-3' },
    { vendor: 'unknown' }, { vendor: '', architecture: '', device: '' }, undefined,
  ]
  for (const adapter of adapters) for (const weightLayout of ['gguf', 'split']) {
    for (const [length, prefill, expected] of [
      [1, undefined, 'serial'], [8, 'auto', 'serial'], [15, undefined, 'serial'],
      [16, 'auto', 'batch'],
      [32, 'auto', 'batch'], [42, undefined, 'batch'], [224, 'auto', 'batch'],
      [225, 'auto', 'batch'], [480, undefined, 'batch'],
      [42, 'serial', 'serial'], [1, 'batch', 'batch'],
    ]) {
      const model = mock(length)
      model.info = { adapter, weightLayout }
      model.prefill = async () => [0, 1, 0]
      const result = await generate(model, { prompt: 'x', prefill, maxNewTokens: 1 }, () => {})
      assert.equal(result.prefill, expected)
      assert.equal(model.calls.length, expected === 'serial' ? length : 0)
    }
  }
})

test('FP16, limited and unavailable batch paths stay serial', async () => {
  for (const length of [42, 225]) for (const [format, available] of [
    ['f16', limits], ['q4_0', { ...limits, maxComputeWorkgroupStorageSize: 4096 }], ['q4_0', null],
  ]) {
    const model = mock(length)
    if (available && supportsBatch(format, available)) model.prefill = () => assert.fail()
    const result = await generate(model, { prompt: 'x', maxNewTokens: 1 }, () => {})
    assert.equal(result.prefill, 'serial')
    assert.equal(model.calls.length, length)
  }
})

async function backend() {
  const lost = Promise.withResolvers()
  const scopes = [], buffers = []
  const device = {
    limits, lost: lost.promise, addEventListener() {},
    pushErrorScope(filter) { scopes.push(filter) },
    async popErrorScope() { const filter = scopes.pop(); return this.errors?.[filter] ?? null },
    createBuffer({ size }) {
      const buffer = { size, destroy() { this.destroyed = true } }
      buffers.push(buffer)
      return buffer
    },
  }
  const gpu = await connect({ requestAdapter: async () => ({ requestDevice: async () => device }) })
  return { gpu, lost, scopes, buffers }
}

test('failed batch setup rolls back allocations and pipelines before replaying the entire prompt', async () => {
  for (const failure of ['throw', 'validation', 'out-of-memory', 'internal']) {
    const { gpu, scopes, buffers } = await backend()
    const model = mock(42)
    model.gpu = gpu
    gpu.buffer('serial', 8, null, 1)
    gpu.pipelines.set('serial', {})
    model.prefill = () => gpu.setupBatch(allocate => {
      allocate('residual', 32, null, 1)
      allocate('query', 32, null, 1)
      gpu.pipelines.set('batch', {})
      if (failure === 'throw') throw Error('injected failure')
      gpu.device.errors = { [failure]: Error('injected failure') }
    })
    const result = await generate(model, { prompt: 'x', maxNewTokens: 2 }, () => {})
    assert.equal(result.prefill, 'serial')
    assert.match(result.prefillFallback, /injected failure/)
    assert.deepEqual(scopes, [])
    assert.deepEqual(buffers.map(b => !!b.destroyed), [false, true, true])
    assert.deepEqual([...gpu.pipelines.keys()], ['serial'])
    assert.equal(result.gpuBufferBytes, 8)
    // Every visible KV slot must be overwritten from zero before decode.
    assert.deepEqual(model.calls, [...model.tokens.encode().map(i => [i, i, i === 41]), [1, 42, true]])
    assert.deepEqual(result.ids, [1])
  }
})

test('forced setup errors, device loss and execution failures cannot become successful fallback', async () => {
  for (const failure of ['forced', 'lost', 'execution']) {
    const { gpu, lost } = await backend()
    const model = mock(42)
    model.gpu = gpu
    model.prefill = async () => {
      if (failure === 'execution') throw Error('queue failed')
      await gpu.setupBatch(() => {
        if (failure === 'lost') lost.resolve({ message: 'removed' })
        throw Error('setup error')
      })
    }
    const prefill = failure === 'forced' ? 'batch' : 'auto'
    await assert.rejects(generate(model, { prompt: 'x', prefill }, () => {}),
      failure === 'lost' ? /device lost/ : failure === 'forced' ? /setup error/ : /queue failed/)
    assert.deepEqual(model.calls, [])
  }
})

test('Q4 plans bound padded scratch and both axes on each model', () => {
  for (const config of [models.q4_0, models['1.5b'], models['3b']]) {
    const plan = { tile: 32, capacity: 512 }
    const bytes = 512 * config.hidden * 4
    const device = { ...limits, maxBufferSize: bytes, maxStorageBufferBindingSize: bytes,
      maxComputeInvocationsPerWorkgroup: 128, maxComputeWorkgroupSizeX: 128 }
    const choose = (changes, shape = config) => selectBatch('q4_0', { ...device, ...changes }, shape, plan)
    assert.deepEqual(choose({}), plan)
    assert.deepEqual(selectBatch('q4_0', device, config), { tile: 16, capacity: 64 })
    assert.deepEqual(selectBatch('q4_0', { ...device, maxBufferSize: 64 * config.hidden * 4 - 1 }, config),
      { tile: 4, capacity: 32 })
    for (const key of ['maxBufferSize', 'maxStorageBufferBindingSize']) {
      for (const capacity of [256, 128, 64, 32])
        assert.deepEqual(choose({ [key]: 2 * capacity * config.hidden * 4 - 1 }), { tile: 32, capacity })
      assert.equal(choose({ [key]: 32 * config.hidden * 4 - 1 }), undefined)
    }
    assert.equal(choose({ maxComputeWorkgroupsPerDimension: 511 }), undefined)
    assert.equal(choose({}, { ...config, hidden: 8 * 32769 }), undefined)
    assert.equal(choose({}, { ...config, kv: config.kv + 8 }).tile, 4)
    assert.equal(selectBatch('f16', device, config, plan), undefined)
    for (const tile of [4, 8, 16, 32]) assert.ok(tileStorage(tile) <= 8192)
    assert.throws(() => selectBatch('q4_0', device, config, { tile: 16, capacity: 33 }))
  }
})
