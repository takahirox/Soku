import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { filename, hashes } from '../../src/artifacts.js'
import { parseGGUF, validate, width, hidden } from '../../src/gguf.js'
import { matvec, swiglu } from '../../src/kernels.js'
import { split, gguf } from '../../src/q4.js'
import { connect } from '../../src/gpu.js'
import { api } from '../../src/native.js'

// Decode the original bytes by column, independent of WGSL words and tiles.
const f = Math.fround
function reference(bytes, x) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  return Float32Array.from({ length: hidden }, (_, row) => {
    let sum = 0
    for (let i = 0; i < width; i++) {
      const base = Math.floor((row * width + i) / 32) * 18
      const code = view.getUint8(base + 2 + i % 16)
      const weight = ((i % 32 < 16 ? code & 15 : code >> 4) - 8) * view.getFloat16(base, true)
      sum = f(sum + f(weight * x[i]))
    }
    return sum
  })
}

function fixture(salt) {
  const data = Buffer.alloc(width * hidden / 32 * 18)
  for (let b = 0; b < data.length / 18; b++) {
    data.writeUInt16LE([0, 0x8000, 1, 0x2400, 0xa800, 0x2000, 0x3000][(b + salt) % 7], b * 18)
    for (let j = 0; j < 16; j++) data[b * 18 + 2 + j] = (b * 13 + j * 17 + salt * 29) & 255
  }
  return data
}

const gpu = await connect(api)
const { device } = gpu
const maxima = { gate: 0, up: 0, activated: 0, fused: 0, difference: 0 }
function compare(key, actual, expected) {
  assert.equal(actual.length, hidden)
  for (let i = 0; i < hidden; i++) {
    const delta = Math.abs(actual[i] - expected[i])
    assert.ok(Number.isFinite(delta) && delta <= 2e-4 * (1 + Math.abs(expected[i])),
      key + ' row ' + i + ' got ' + actual[i] + ' expected ' + expected[i])
    maxima[key] = Math.max(maxima[key], delta)
  }
}

const staging = gpu.staging(hidden * 4)
async function read(runs, output) {
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginComputePass()
  for (const run of runs) run(pass)
  pass.end()
  gpu.copyReadback(encoder, output, staging)
  gpu.submit(encoder)
  return gpu.read(staging)
}

async function verify(name, gate, up, x) {
  const g = reference(gate, x), u = reference(up, x)
  const expected = g.map((v, i) => f(v / f(1 + f(Math.exp(-v)))) * u[i])
  const input = gpu.buffer('input', x.byteLength, new Uint8Array(x.buffer))
  for (const layout of [gguf, split]) {
    const [a, b] = [gate, up].map(w => gpu.buffer('weights', w.length, layout.pack ? layout.pack(w) : w))
    const [y, z, out] = ['gate', 'up', 'combined'].map(label => gpu.buffer(label, hidden * 4))
    const fused = gpu.kernel('fused', layout.fused(width), [input, a, out, b], hidden / 8)
    const actual = await read([fused], out)
    compare('fused', actual, expected)
    for (const control of layout === gguf ? [null, gguf] : [split]) {
      const project = (w, dst) => gpu.kernel('project',
        control ? control.matvec(width) : matvec('q4_0', width), [input, w, dst], hidden / (control ? 8 : 1))
      const gateRun = project(a, y), upRun = project(b, z)
      compare('gate', await read([gateRun], y), g)
      compare('up', await read([upRun], z), u)
      const baseline = await read([gateRun, upRun, gpu.kernel('swiglu', swiglu, [y, z], hidden / 64)], y)
      compare('activated', baseline, expected)
      compare('difference', actual, baseline)
    }
    for (const buffer of [a, b, y, z, out]) buffer.destroy()
  }
  input.destroy()
  console.log('PASS', name, maxima)
}

try {
  const a = fixture(0), b = fixture(3)
  const vector = fn => Float32Array.from({ length: width }, (_, i) => fn(i))
  await verify('zero', a, b, vector(() => 0))
  await verify('edges', a, b, vector(i => [0, 15, 16, 31, 32, 63, 64, width - 1].includes(i) ? i % 2 ? 2 : -3 : 0))
  await verify('alternating', a, b, vector(i => i % 2 ? 0.25 : -0.25))
  const bytes = await readFile('models/' + filename('q4_0'))
  assert.equal(createHash('sha256').update(bytes).digest('hex'), hashes.q4_0)
  const parsed = parseGGUF(bytes)
  validate(parsed, 'q4_0')
  for (const layer of [0, 23]) {
    const weights = name => parsed.tensors.get(`blk.${layer}.ffn_${name}.weight`).data
    await verify('official layer ' + layer, weights('gate'), weights('up'), vector(i => Math.sin(i * 0.83)))
  }
  gpu.check()
} finally { gpu.close() }
