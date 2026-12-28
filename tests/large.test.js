import test from 'node:test'
import assert from 'node:assert/strict'
import { checkpoints } from '../src/artifacts.js'
import { models } from '../src/gguf.js'
import { capacityFor, generate, load } from '../src/model.js'
import { prepare } from '../src/qwen.js'
import { chunkBytes, inspect, mergeShards, readFiles } from '../src/shards.js'
import { attentionPlan } from '../src/attention.js'

test('split metadata covers every tensor exactly once', () => {
  const part = (index, name, overrides) => ({
    meta: { 'split.no': index, 'split.count': 2, 'split.tensors.count': 2, ...overrides },
    tensors: new Map([[name, {}]]),
  })
  const first = part(0, 'a'), last = part(1, 'b')
  assert.equal(mergeShards([first, last]).tensors.size, 2)
  for (const parts of [[first], [last, first], [first, first], [first, part(1, 'a')],
    [first, part(1, 'b', { 'split.tensors.count': 3 })], [first, part(1, 'b', { 'general.architecture': 'other' })]])
    assert.throws(() => mergeShards(parts), /split|Duplicate|Inconsistent/)
})

test('incomplete, duplicate and mixed snapshots never reach GPU setup', async () => {
  const [a, b] = checkpoints['7b'].files.map(({ bytes: size }) => ({ size }))
  for (const files of [[a], [a, a], [a, { size: b.size - 1 }], [a, { size: checkpoints['14b'].files[0].bytes }]])
    await assert.rejects(readFiles(files, () => {}), /shard/)
})

test('verification is bounded, checks short reads and propagates cancellation', async () => {
  const reads = []
  const file = { size: chunkBytes + 13, slice(a, b) {
    reads.push(b - a)
    return { arrayBuffer: () => new ArrayBuffer(b - a) }
  } }
  await assert.rejects(inspect(file, undefined, () => {}), /SHA-256/)
  assert.deepEqual(reads, [chunkBytes, 13])
  const controller = new AbortController()
  await assert.rejects(inspect(file, undefined, () => controller.abort(), controller.signal), /abort/i)
  assert.equal(reads.length, 3)
  await assert.rejects(inspect({ ...file, slice: () => new Blob() }, undefined, () => {}), /Truncated/)
})

test('full cache capacity and adapter binding limits are enforced before allocations', async () => {
  for (const variant of ['7b', '14b']) {
    const config = models[variant]
    assert.equal(capacityFor(variant), 4096)
    assert.equal(capacityFor(variant, 8192), 8192)
    assert.equal(attentionPlan('shared', { ...config, context: 4096 }, {}), undefined)
    const limits = { maxBufferSize: 2 ** 28, maxStorageBufferBindingSize: config.kv * 8192 * 4 - 1 }
    await assert.rejects(prepare({ device: { limits }, info: {} }, new Map(), () => {}, { config, context: 8192 }), /KV buffer/)
  }
  for (const context of [511, 8193, 4096.1, NaN, Infinity])
    await assert.rejects(load(null, assert.fail, undefined, { context }), /capacity/)
  const model = { info: { context: 4096 }, tokens: { encode: () => Array(3969).fill(1) } }
  await assert.rejects(generate(model, { prompt: 'x', maxNewTokens: 128 }), /4096 total/)
})

test('a failed split download aborts its writer and removes staging', async t => {
  const { loadQ4 } = await import('../web/checkpoint.js')
  const removed = []
  let aborted = 0
  const root = {
    removeEntry: async name => removed.push(name),
    async getFileHandle(name, options) {
      if (!options) throw new DOMException('Missing', 'NotFoundError')
      return { createWritable: async () => ({ write: async () => {}, abort: async () => { aborted++ } }) }
    },
  }
  globalThis.window = new EventTarget()
  t.after(() => { delete globalThis.window })
  const original = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
  t.after(() => Object.defineProperty(globalThis, 'navigator', original))
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: {
    locks: { request: (_, options, run) => run() }, storage: { getDirectory: async () => root },
  } })
  t.mock.method(globalThis, 'fetch', async () => new Response('GGUF'))
  await assert.rejects(loadQ4(null, checkpoints['7b'], { signal: new AbortController().signal,
    status() {}, notice() {}, progress() {} }), /Incomplete/)
  assert.equal(aborted, 1)
  assert.equal(removed.length, 2)
  assert.ok(removed.every(n => n.endsWith('.part')))
})

test('only quiet, monitored runs may contribute timings', async () => {
  const { quiet } = await import('../bench/long/report.js')
  const trace = (...samples) => ({ samples: samples.map(n => ['', 0, n]) })
  assert.equal(quiet(trace(12, 150, 60, 300, 300, 120)), true)
  assert.equal(quiet(trace(12, 151, 60, 20)), false)
  assert.equal(quiet(trace(12, 50, 60, 300, 300, 220)), false)
  assert.equal(quiet({ ...trace(0, 0, 0, 0), excluded: true }), false)
})
