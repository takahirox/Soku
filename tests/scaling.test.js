import assert from 'node:assert/strict'
import test from 'node:test'
import { formats, models, validate, vocab } from '../src/gguf.js'
import { defaultPrefillPlan } from '../src/model.js'
import { prepare, rowsPerShard, supportsBatch } from '../src/qwen.js'
import { attentionKernels } from '../src/kernels.js'
import { pinsFor } from '../bench/compare/pins.js'
import { scalingProtocol } from '../bench/compare/protocol.js'
import { checkpoints, hashes, filename, variantFor, controls as sizes } from '../src/artifacts.js'

// Model directories with byte ranges only. No weights or WebGPU needed.
function directory({ layers, heads, width, hidden, kv, kvHeads, output, trainedContext, vocab: count = vocab }) {
  const meta = {
    'general.architecture': 'qwen2', 'general.file_type': 2,
    'qwen2.block_count': layers, 'qwen2.context_length': trainedContext ?? 32768,
    'qwen2.embedding_length': width, 'qwen2.feed_forward_length': hidden,
    'qwen2.attention.head_count': heads, 'qwen2.attention.head_count_kv': kvHeads,
    'qwen2.rope.freq_base': 1000000, 'qwen2.attention.layer_norm_rms_epsilon': Math.fround(1e-6),
    'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'qwen2', 'tokenizer.ggml.eos_token_id': 151645,
    'tokenizer.ggml.tokens': { length: count }, 'tokenizer.ggml.token_type': { length: count },
    'tokenizer.ggml.merges': { length: 151387 },
  }
  const tensors = new Map()
  function add(name, shape, format = 'f32') {
    const [, block, bytes] = Object.values(formats).find(([key]) => key === format)
    const length = shape[0] * (shape[1] ?? 1) / block * bytes
    const data = { length, subarray: (start, end) => ({ length: end - start, start, end }) }
    tensors.set(name, { name, shape, format, data })
  }
  add('token_embd.weight', [width, count], 'q4_0')
  add('output.weight', [width, count], output)
  add('output_norm.weight', [width])
  for (let i = 0; i < layers; i++) {
    const prefix = 'blk.' + i + '.'
    add(prefix + 'attn_norm.weight', [width])
    add(prefix + 'ffn_norm.weight', [width])
    for (const [key, n] of [['q', width], ['k', kv], ['v', kv]]) {
      add(prefix + 'attn_' + key + '.bias', [n])
      add(prefix + 'attn_' + key + '.weight', [width, n], 'q4_0')
    }
    add(prefix + 'attn_output.weight', [width, width], 'q4_0')
    add(prefix + 'ffn_gate.weight', [width, hidden], 'q4_0')
    add(prefix + 'ffn_up.weight', [width, hidden], 'q4_0')
    add(prefix + 'ffn_down.weight', [hidden, width], 'q4_0')
  }
  return { meta, tensors }
}

test('model selection pins distinct checkpoints and competitor artifacts', () => {
  assert.throws(() => variantFor('35'))
  assert.throws(() => filename('3b-fp16'))
  assert.deepEqual(Object.keys(checkpoints), ['q4_0', '1.5b', '3b', '7b', '14b'])
  assert.deepEqual(Object.values(checkpoints).map(c => c.bytes), [428730208, 1066227232, 1997879712, 4431390848, 8517725856])
  for (const size of sizes) {
    const variant = variantFor(size)
    const pins = pinsFor(size)
    const { sha256, source } = pins['gguf/' + filename(variant)]
    const checkpoint = checkpoints[variant]
    assert.equal(sha256, hashes[variant])
    assert.equal(checkpoint.sha256, sha256)
    assert.equal(checkpoint.url, source)
    assert.ok(source.startsWith(`https://huggingface.co/Qwen/Qwen2.5-${size}B-Instruct-GGUF/resolve/`))
    assert.ok(source.endsWith('/' + filename(variant)))
    assert.equal(checkpoint.size, size)
    assert.equal(checkpoint.variant, variant)
    const protocol = scalingProtocol(size)
    assert.equal(protocol.configs.soku.expectedVariant, variant)
    assert.equal(protocol.fixtures.long.promptIds.length, 225)
    assert.ok(pins['onnx/onnx/model_' + protocol.configs.transformers.dtype + '.onnx'])
    for (const { source, sha256 } of Object.values(pins)) {
      assert.match(source, /\/[0-9a-f]{40}\//)
      assert.match(sha256, /^[0-9a-f]{64}$/)
    }
  }
})

for (const [variant, layers, width, hidden, heads, group] of [
  ['1.5b', 28, 1536, 8960, 12, 6], ['3b', 36, 2048, 11008, 16, 8],
]) {
  test(variant + ' checks metadata, output format, every layer and tensor', () => {
    const config = models[variant]
    assert.deepEqual(config, { layers, width, hidden, heads, headSize: 128, kvHeads: 2, kv: 256, output: 'q6_k' })
    const file = directory(config)
    assert.equal(validate(file, variant), config)
    assert.throws(() => validate(file, 'q4_0'), /block_count/)
    assert.throws(() => validate(file, 'unknown'), /variant/)
    for (const change of [
      f => { f.meta['qwen2.attention.head_count']++ },
      f => { f.meta['tokenizer.ggml.tokens'].length-- },
      f => { f.tensors.get('output.weight').format = 'q8_0' },
      f => { f.tensors.delete('output.weight') },
      f => { f.tensors.get('blk.0.attn_k.weight').shape[1] = 128 },
      f => { f.tensors.delete('blk.' + (layers - 1) + '.ffn_down.weight') },
      f => { f.tensors.set('other', {}) },
    ]) {
      const bad = directory(config)
      change(bad)
      assert.throws(() => validate(bad, variant))
    }
  })

  test(variant + ' attention, cache, dispatch limits and vocabulary shard boundaries', async t => {
    const config = models[variant]
    const { rotate, attention } = attentionKernels(config)
    assert.ok(rotate.includes('group.y * ' + heads + 'u') && rotate.includes('position * 256u'))
    assert.ok(attention.includes('group.x / ' + group + 'u') && attention.includes('@workgroup_size(128)'))
    const limits = { maxComputeWorkgroupStorageSize: 8192, maxBufferSize: 2 ** 28,
      maxStorageBufferBindingSize: 2 ** 27, maxStorageBuffersPerShaderStage: 5, maxComputeWorkgroupSizeX: 128,
      maxComputeInvocationsPerWorkgroup: 128, maxComputeWorkgroupsPerDimension: 32768 }
    assert.ok(supportsBatch('q4_0', limits, config))
    for (const change of [{ maxComputeWorkgroupSizeX: 64 }, { maxBufferSize: 32 * hidden * 4 - 1 }])
      assert.ok(!supportsBatch('q4_0', { ...limits, ...change }, config))
    const calls = []
    const gpu = {
      device: { limits, pushErrorScope() {}, popErrorScope() {} }, check() {}, info: {},
      buffer(label, size, data) {
        assert.ok(size <= limits.maxStorageBufferBindingSize)
        return { label, size, data }
      },
      staging() {}, kernel(label, code, bindings, groups) {
        calls.push({ label, bindings, groups })
        assert.ok(Number.isInteger(groups) && groups <= 32768)
      },
    }
    globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8 }
    t.after(() => { delete globalThis.GPUBufferUsage })
    await prepare(gpu, directory(config).tensors, () => {}, { config, fusion: false })
    const by = label => calls.filter(c => c.label === label)
    assert.equal(by('attention').length, layers)
    assert.ok(by('attention').every(c => c.groups === heads && c.bindings[2].size === 512 * 256 * 4))
    for (const label of ['embedding.q4_0', 'matvec.q6_k']) {
      const stride = label.startsWith('embedding') ? width / 32 * 18 : width / 256 * 210
      const parts = by(label)
      assert.equal(parts.length, 5)
      for (const [i, { groups, bindings }] of parts.entries()) {
        const first = i * rowsPerShard, count = Math.min(rowsPerShard, vocab - first)
        assert.equal(bindings[1].data.start, first * stride)
        assert.equal(bindings[1].data.end, (first + count) * stride)
        if (label.startsWith('embedding')) assert.equal(groups, width / 64)
        else {
          assert.equal(groups, count)
          assert.equal(bindings[2].offset, first * 4)
          assert.equal(bindings[2].size, count * 4)
        }
      }
    }
  })
}

test('default and optional epilogues share cache across graphs and stop at the last layer', async t => {
  const { subgroupBase } = await import('../bench/tiles/subgroups.js')
  const { SetupError } = await import('../src/gpu.js')
  const config = models['3b']
  const limits = { maxComputeWorkgroupStorageSize: 16384, maxBufferSize: 2 ** 28,
    maxStorageBufferBindingSize: 2 ** 27, maxStorageBuffersPerShaderStage: 8, maxComputeWorkgroupSizeX: 256,
    maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupsPerDimension: 65535,
    maxUniformBuffersPerShaderStage: 12, maxUniformBufferBindingSize: 65536, maxBindingsPerBindGroup: 16 }
  globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8 }
  t.after(() => { delete globalThis.GPUBufferUsage })
  const epilogue = { output: true, cache: true, lanes: 256 }
  for (const fault of ['default', 'projectionLimit', 'retry128', 'limits128', 'none', 'wide', 'retry', 'limits', 'feature', 'lanes', 'storage', 'allocation', 'binding', 'lost']) {
    const calls = []
    const pruned = fault === 'default' || fault === 'projectionLimit'
    const production = pruned || ['retry128', 'limits128', 'lost'].includes(fault)
    const capacity = production ? 128 : ['wide', 'retry', 'limits'].includes(fault) ? 256 : 64
    const gpu = {
      device: { limits: { ...limits }, features: new Set(['shader-f16']), pushErrorScope() {}, popErrorScope() {} },
      check() {}, info: {}, staging() {},
      buffer: (label, size) => ({ label, size }),
      setupOptional(name, build) {
        assert.equal(name, 'epilogue')
        if (fault === 'lost') throw Error('device lost')
        if (fault === 'allocation') throw new SetupError('allocation')
        const result = build((name, size) => {
          if (fault.startsWith('retry') && name === 'down partials' && size > 4194304) {
            calls.length = 0
            throw new SetupError('allocation')
          }
          return this.buffer(name, size)
        })
        if (fault === 'binding') {
          calls.length = 0
          throw new SetupError('binding')
        }
        return result
      },
      kernel(label, code, bindings, groups) { calls.push({ label, code, bindings, groups }) },
    }
    if (fault === 'projectionLimit') gpu.device.limits.maxBindingsPerBindGroup = 10
    if (fault === 'limits128') gpu.device.limits.maxStorageBufferBindingSize = 8388607
    if (fault === 'limits') gpu.device.limits.maxStorageBufferBindingSize = 16000000
    if (fault === 'feature') gpu.device.features.clear()
    if (fault === 'lanes') gpu.device.limits.maxComputeWorkgroupSizeX = 128
    if (fault === 'storage') gpu.device.limits.maxComputeWorkgroupStorageSize = 8192
    const result = prepare(gpu, directory(config).tensors, () => {}, {
      config, fusion: false, prefillPlan: production ? defaultPrefillPlan('3b') : { ...subgroupBase('3'), capacity, epilogue },
    })
    if (fault === 'lost') {
      await assert.rejects(result, /device lost/)
      continue
    }
    await result
    const by = label => calls.filter(c => c.label === label)
    const attention = by('attention')
    if (/^(retry|limits)/.test(fault)) assert.ok(gpu.epilogueFallback)
    if (fault !== 'none' && capacity === 64) {
      assert.ok(gpu.epilogueFallback)
      assert.equal(attention.length, 36)
      assert.ok(attention.every(a => a.bindings[2].size === 524288 && !a.code.includes('f16')))
      continue
    }
    if (fault === 'projectionLimit') assert.equal(gpu.epilogueFallback, 'Unsupported refined tiles')
    const actual = fault === 'wide' ? 256 : pruned ? 128 : 64
    assert.equal(by('down.reduce')[0].bindings[0].size, actual * 8 * 2048 * 4)
    const variants = pruned ? 2 : 1
    assert.equal(attention.length, 36 * (1 + variants))
    for (let i = 0; i < 36; i++) for (let v = 0; v < variants; v++) {
      const batch = attention[36 + i * variants + v]
      for (const j of [2, 3]) {
        assert.equal(attention[i].bindings[j], batch.bindings[j])
        assert.equal(attention[i].bindings[j].size, production ? 524288 : 262144)
      }
      assert.equal(batch.bindings[4].size, actual * 4096)
      if (!production) assert.match(batch.code, /panel\[i\] = vec4f/)
    }
    const norms = by('down.norm')
    assert.equal(norms.length, 35)
    assert.equal(by('down.reduce').length, 1)
    assert.equal(by('rms').length, 36 * 3 + 2)
    for (const [i, { bindings, groups }] of norms.entries()) {
      assert.equal(groups, 1)
      assert.equal(bindings[0], by('down.reduce')[0].bindings[0])
      assert.equal(bindings[2].label, 'blk.' + (i + 1) + '.attn_norm.weight')
      const final = pruned && i === 34
      const count = fault === 'default' ? 2 : 1
      const projections = final ? by('batch.kv') : by('batch.qkv').slice((i + 1) * count, (i + 2) * count)
      assert.equal(projections.length, count)
      for (const projection of projections) assert.equal(bindings[3], projection.bindings[0])
      if (final) {
        assert.equal(by('batch.qkv').length, 35 * count)
        assert.equal(by('batch.q')[0].bindings[0], bindings[3])
        assert.equal(by('rope.kv')[0].bindings[3], attention.at(-1).bindings[2])
        assert.equal(by('rope.q')[0].bindings[0], attention.at(-1).bindings[0])
      }
    }
    for (const { code } of by('matmul.q4_0').filter(c => c.bindings[1].label.endsWith('attn_output.weight'))) {
      assert.match(code, /x: array<vec4h>/)
      assert.doesNotMatch(code, /halfDot/)
    }
  }
})


for (const [variant, group, kvHeads] of [['7b', 7, 4], ['14b', 5, 8]]) {
  test(variant + ' validates GQA, full vocabulary and aligned 8192-token bindings', async t => {
    const config = models[variant]
    assert.equal(config.heads / kvHeads, group)
    assert.equal(config.kv, kvHeads * 128)
    const parsed = directory(config)
    assert.equal(validate(parsed, variant), config)
    parsed.meta['qwen2.attention.head_count_kv'] = 2
    assert.throws(() => validate(parsed, variant), /head_count_kv/)
    const limits = { maxComputeWorkgroupStorageSize: 16384, maxBufferSize: 2 ** 28,
      maxStorageBufferBindingSize: 2 ** 27, maxStorageBuffersPerShaderStage: 8, maxComputeWorkgroupSizeX: 256,
      maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupsPerDimension: 65535 }
    let rows = 0, heads = 0
    const gpu = {
      device: { limits, pushErrorScope() {}, popErrorScope() {} }, check() {}, info: {},
      buffer(label, size) {
        assert.ok(size <= limits.maxStorageBufferBindingSize)
        return { label, size }
      },
      staging() {}, kernel(label, code, bindings, groups) {
        if (label === 'matvec.q6_k') {
          assert.equal(bindings[2].offset, rows * 4)
          assert.equal(bindings[2].offset % 256, 0)
          assert.equal(bindings[2].size, groups * 4)
          rows += groups
        }
        if (label === 'attention') {
          assert.ok(code.includes('group.x / ' + group + 'u'))
          assert.match(code, /base \+= 512u/)
          assert.equal(bindings[2].size, 8192 * config.kv * 4)
          heads += groups
        }
      },
    }
    globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8 }
    t.after(() => { delete globalThis.GPUBufferUsage })
    await prepare(gpu, parsed.tensors, () => {}, { config, context: 8192, fusion: false })
    assert.equal(rows, 152064)
    assert.equal(heads, config.heads * config.layers)
  })
}

test('odd-group graphs share the requested cache and fall back before dispatch on limited adapters', async t => {
  globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8 }
  t.after(() => { delete globalThis.GPUBufferUsage })
  for (const name of ['7b', '14b']) for (const mode of ['full', 'storage', 'half', 'cache', 'failure']) {
    const config = models[name]
    const limits = { maxBufferSize: 2 ** 28, maxStorageBufferBindingSize: 2 ** 27,
      maxStorageBuffersPerShaderStage: 8, maxComputeWorkgroupSizeX: 256, maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupsPerDimension: 65535, maxComputeWorkgroupStorageSize: mode === 'storage' ? 9216 : 16384,
      maxUniformBuffersPerShaderStage: 12, maxUniformBufferBindingSize: 65536, maxBindingsPerBindGroup: 16 }
    const { SetupError } = await import('../src/gpu.js')
    const attention = []
    const plan = defaultPrefillPlan(name)
    if (mode !== 'full') plan.epilogue.cache = true
    let failed = false
    const gpu = {
      info: {}, device: { limits, features: new Set(mode === 'half' ? [] : ['shader-f16']),
        pushErrorScope() {}, popErrorScope() {} },
      check() {}, staging() {}, buffer: (label, size) => ({ label, size }),
      setupOptional: (_, build) => {
        const pair = build(gpu.buffer)
        if (mode === 'failure' && !failed) {
          assert.equal(attention[0].bindings[2].size, config.kv * 8192 * 2)
          failed = true
          attention.length = 0
          throw new SetupError('binding')
        }
        return pair
      },
      kernel(label, code, bindings, groups) {
        if (label === 'attention') attention.push({ code, bindings, groups })
      },
    }
    await prepare(gpu, directory(config).tensors, () => {}, {
      config, context: 8192, fusion: false, prefillPlan: plan,
    })
    const perLayer = mode === 'half' ? 0 : mode === 'storage' ? 1 : 2
    assert.equal(attention.length, config.layers * (1 + perLayer))
    assert.equal(Boolean(gpu.epilogueFallback), !['full', 'cache'].includes(mode))
    for (let i = 0; i < config.layers; i++) {
      const serial = attention[i]
      assert.equal(serial.bindings[2].size, config.kv * 8192 * (mode === 'cache' ? 2 : 4))
      for (let j = 0; j < perLayer; j++) {
        const batch = attention[config.layers + i * perLayer + j]
        assert.equal(batch.groups, j === 0 && perLayer === 2 ? config.kvHeads : config.heads)
        for (const k of [2, 3]) assert.equal(batch.bindings[k], serial.bindings[k])
      }
    }
  }
})
