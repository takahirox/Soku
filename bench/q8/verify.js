import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { filename, hashes } from '../../src/artifacts.js'
import { parseGGUF, validate, width, vocab } from '../../src/gguf.js'
import { matvec } from '../../src/kernels.js'
import { connect } from '../../src/gpu.js'
import { api } from '../../src/native.js'
import { layout } from './layout.js'

const x = Float32Array.from({ length: width }, (_, i) => Math.sin(i * 0.8) / 32)
const chunk = width * 128
const gpu = await connect(api)
const { device } = gpu
const input = gpu.buffer('input', x.byteLength, new Uint8Array(x.buffer))
const step = gpu.buffer('offset', 4, null, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
const output = gpu.buffer('unpacked', chunk * 4)
const stage = gpu.staging(output.size)

async function read(run, buffer, staging) {
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginComputePass()
  run(pass)
  pass.end()
  gpu.copyReadback(encoder, buffer, staging)
  gpu.submit(encoder)
  return gpu.read(staging)
}

// Reconstruct GGUF by byte, independently of the halfword packer.
function invert(packed) {
  const bytes = Buffer.alloc(packed.length)
  const scales = packed.length / 34 * 32
  for (let i = 0, j = 0; i < bytes.length; i += 34, j += 32) {
    bytes[i] = packed[scales + j / 16]
    bytes[i + 1] = packed[scales + j / 16 + 1]
    for (let k = 0; k < 32; k++) bytes[i + 2 + k] = packed[j + k]
  }
  return bytes
}

const maxima = { reference: 0, baseline: 0 }
function compare(actual, expected, key) {
  for (let i = 0; i < expected.length; i++) {
    const delta = Math.abs(actual[i] - expected[i])
    assert.ok(Number.isFinite(delta) && delta <= 2e-4 * (1 + Math.abs(expected[i])), key + ' row ' + i)
    maxima[key] = Math.max(maxima[key], delta)
  }
}

async function verify(source, rows) {
  const y = gpu.buffer('projection', rows * 4)
  const staging = gpu.staging(y.size)
  const view = new DataView(source.buffer, source.byteOffset, source.byteLength)
  const expected = new Float32Array(chunk)
  const reference = new Float64Array(rows)
  let baseline
  for (const candidate of [null, layout(false), layout(true)]) {
    const data = candidate?.pack ? candidate.pack(source) : source
    if (candidate?.pack) assert.ok(invert(data).equals(source), 'Q8 round trip')
    const weights = gpu.buffer('shard', data.length, data)
    if (candidate) {
      const run = gpu.kernel('unpack', `
${candidate.unpack}
@group(0) @binding(0) var<uniform> offset: u32;
@group(0) @binding(2) var<storage, read_write> y: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  y[id.x] = terms(offset + id.x / 8u, id.x % 8u);
}`, [step, weights, output], chunk / 256)
      for (let first = 0; first < rows * width; first += chunk) {
        device.queue.writeBuffer(step, 0, new Uint32Array([first / 32]))
        for (let i = 0; i < chunk; i += 32) {
          const base = (first + i) / 32 * 34
          const scale = view.getFloat16(base, true)
          for (let j = 0; j < 32; j++) expected[i + j] = scale * view.getInt8(base + 2 + j)
        }
        const actual = await read(run, output, stage)
        assert.ok(Buffer.from(actual.buffer).equals(Buffer.from(expected.buffer)), 'Q8 unpack at ' + first)
      }
    } else {
      for (let r = 0; r < rows; r++) {
        let sum = 0
        for (let i = 0; i < width; i++) {
          const base = Math.floor((r * width + i) / 32) * 34
          sum += x[i] * view.getFloat16(base, true) * view.getInt8(base + 2 + i % 32)
        }
        reference[r] = sum
      }
    }
    for (const variant of candidate ? [candidate, layout(!!candidate.pack, 16)] : [null]) {
      const code = variant ? variant.matvec(width) : matvec('q8_0', width)
      const run = gpu.kernel('projection', code, [input, weights, y], rows / (variant?.rows ?? 1))
      const actual = await read(run, y, staging)
      compare(actual, reference, 'reference')
      if (variant) compare(actual, baseline, 'baseline')
      else baseline = actual
    }
    weights.destroy()
  }
  y.destroy()
  staging.destroy()
}

try {
  const fixture = Buffer.alloc(chunk / 32 * 34)
  for (let b = 0; b < chunk / 32; b++) {
    fixture.writeUInt16LE([0x2400, 0xa800, 0x8000, 0x0001][b % 4], b * 34)
    for (let j = 0; j < 32; j++) fixture.writeInt8(((b * 3 + j * 11) & 255) - 128, b * 34 + 2 + j)
  }
  await verify(fixture, 128)
  console.log('PASS independent Q8 fixture', maxima)
  const bytes = await readFile('models/' + filename('q4_0'))
  assert.equal(createHash('sha256').update(bytes).digest('hex'), hashes.q4_0)
  const parsed = parseGGUF(bytes)
  validate(parsed, 'q4_0')
  const tensors = [...parsed.tensors.values()].filter(t => t.format === 'q8_0')
  assert.deepEqual(tensors.map(t => t.name), ['output.weight'])
  const stride = width / 32 * 34
  for (let first = 0; first < vocab; first += 32768) {
    const count = Math.min(32768, vocab - first)
    await verify(tensors[0].data.subarray(first * stride, (first + count) * stride), count)
    console.log('PASS exact bytes, unpack and projection', first, count, maxima)
  }
  gpu.check()
} finally { gpu.close() }
