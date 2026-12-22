import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { filename, hashes } from '../src/artifacts.js'
import { api } from '../src/native.js'
import { connect } from '../src/gpu.js'
import { parseGGUF, validate } from '../src/gguf.js'
import * as original from '../src/kernels.js'
import { prepare } from '../src/qwen.js'
import { sampler } from '../src/model.js'
import oracle from '../tests/oracle.json' with { type: 'json' }
import { splitQ4, split } from '../src/q4.js'

const bytes = await readFile('models/' + filename('q4_0'))
assert.equal(createHash('sha256').update(bytes).digest('hex'), hashes.q4_0)
const parsed = parseGGUF(bytes)
validate(parsed, 'q4_0')

// Invert in byte units, independently of the packer's half-word indexing.
function roundTrip(source, packed) {
  const restored = Buffer.alloc(source.length)
  const scales = source.length / 18 * 16
  for (let i = 0, j = 0; i < source.length; i += 18, j += 16) {
    restored[i] = packed[scales + j / 8]
    restored[i + 1] = packed[scales + j / 8 + 1]
    for (let k = 0; k < 16; k++) restored[i + 2 + k] = packed[j + k]
  }
  assert.ok(restored.equals(source), 'Q4 round trip')
}

const gpu = await connect(api)
const { device } = gpu
console.log(gpu.info)
let matrices = 0, shards = 0, weights = 0
async function compare(source, n, rows) {
  const packed = splitQ4(source)
  roundTrip(source, packed)
  // Interpret 128 contiguous rows as one wide embedding to bound readback.
  const width = n * 128
  assert.equal(rows % 128, 0)
  const step = gpu.buffer('step', 8, null, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
  const output = gpu.buffer('unpacked', width * 4)
  const stage = gpu.staging(output.size)
  const buffers = [source, packed].map(data => gpu.buffer('shard', data.length, data))
  const kernels = [original.embedding('q4_0', width), split.embedding(width)].map((code, i) =>
    gpu.kernel('unpack', code, [step, buffers[i], output], width / 64))
  async function read(run) {
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    run(pass)
    pass.end()
    encoder.copyBufferToBuffer(output, 0, stage, 0, stage.size)
    device.queue.submit([encoder.finish()])
    return Buffer.from((await gpu.read(stage)).buffer)
  }
  for (let row = 0; row < rows; row += 128) {
    device.queue.writeBuffer(step, 0, new Uint32Array([row / 128, 0]))
    const expected = await read(kernels[0])
    assert.ok(expected.equals(await read(kernels[1])), 'GPU unpack at local row ' + row)
  }
  for (const b of [step, output, stage, ...buffers]) b.destroy()
  weights += n * rows
  shards++
}

try {
  for (const { data, format, shape: [n, rows] } of parsed.tensors.values()) {
    if (format !== 'q4_0') continue
    matrices++
    const stride = n / 32 * 18
    for (let row = 0; row < rows; row += 32768) {
      const count = Math.min(rows - row, 32768)
      await compare(data.subarray(row * stride, (row + count) * stride), n, count)
    }
  }
  assert.equal(matrices, 169)
  assert.equal(shards, 173)
  gpu.check()
  console.log('PASS exact bytes and GPU unpack', { matrices, shards, weights })
} finally {
  gpu.close()
}

// Exercise the unmodified GGUF storage on hardware that normally repacks.
const originalGpu = await connect(api)
try {
  const model = await prepare(originalGpu, parsed.tensors, () => {}, { q4: null })
  assert.equal(model.weightLayout, 'gguf')
  assert.equal(model.weightBytes, 422782464)
  if (model.prefill) {
    const ids = oracle.q4_0.promptIds
    let serial
    for (const [i, id] of ids.entries()) serial = await model.forward(id, i, i === ids.length - 1)
    const batched = await model.prefill(ids)
    const greedy = sampler(0, 42)
    assert.equal(greedy(serial), oracle.q4_0.steps[0][0])
    assert.equal(greedy(batched), greedy(serial))
    let max = 0
    for (const [i, ref] of serial.entries()) {
      const delta = Math.abs(ref - batched[i])
      assert.ok(delta <= 2e-4 * (1 + Math.abs(ref)), 'GGUF prefill logit ' + i)
      max = Math.max(max, delta)
    }
    console.log('PASS original GGUF prefill max absolute error', max)
  }
} finally {
  originalGpu.close()
}
