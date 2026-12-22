// Independent reference data, arithmetic and indexing. The small inputs are
// O(1). Allow 2e-4 absolute plus 2e-4 relative for f32 reduction order, fused
// multiply-add and shader trig/exp approximations. Packed loads must be exact.
import assert from 'node:assert/strict'
import { api } from '../src/native.js'
import { models } from '../src/gguf.js'
import { connect } from '../src/gpu.js'
import { split, tileRows } from '../src/q4.js'
import { control } from '../bench/control.js'
import * as wgsl from '../src/kernels.js'

const gpu = await connect(api)
const { device } = gpu
console.log('WebGPU', gpu.info)
const f32 = Math.fround
const vector = (n, fn) => Float32Array.from({ length: n }, (_, i) => fn(i))
const input = a => gpu.buffer('input', a.byteLength, new Uint8Array(a.buffer, a.byteOffset, a.byteLength))
const output = n => gpu.buffer('output', 4 * n)
const kernel = (code, args, groups) => gpu.kernel('test', code, args, groups)

async function compare(name, passes, buffer, expected, tolerance = 2e-4) {
  const stage = gpu.staging(buffer.size)
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginComputePass()
  for (const run of passes) run(pass)
  pass.end()
  encoder.copyBufferToBuffer(buffer, 0, stage, 0, buffer.size)
  device.queue.submit([encoder.finish()])
  const actual = await gpu.read(stage)
  assert.equal(actual.length, expected.length)
  let max = 0
  for (let i = 0; i < actual.length; i++) {
    const delta = Math.abs(actual[i] - expected[i])
    assert.ok(Number.isFinite(actual[i]) && Number.isFinite(expected[i]) && delta <= tolerance * (1 + Math.abs(expected[i])),
      `${name}[${i}]: GPU ${actual[i]} vs reference ${expected[i]}`)
    max = Math.max(max, delta)
  }
  if (name) console.log(name, 'max absolute error', max)
  return actual
}

function dot(a, b) {
  let sum = 0
  for (let i = 0; i < a.length; i++) sum = f32(sum + f32(a[i] * b[i]))
  return sum
}
function matrix(format, salt, n = 64) {
  const rows = 64
  const values = new Float32Array(rows * n)
  const stride = { f16: 64, q4_0: 18, q8_0: 34 }[format]
  const packed = new DataView(new ArrayBuffer(values.length / 32 * stride))
  for (let block = 0; block < values.length / 32; block++) {
    const start = block * stride
    const scale = block % 2 ? -1 / 32 : 1 / 16
    if (format !== 'f16') packed.setFloat16(start, scale, true)
    for (let j = 0; j < 32; j++) {
      const i = block * 32 + j
      const raw = (j * 11 + block * 3 + salt) % 256
      if (format === 'f16') {
        values[i] = (raw - 128) / 1024
        packed.setFloat16(start + j * 2, values[i], true)
      } else if (format === 'q8_0') {
        values[i] = (raw - 128) * scale
        packed.setInt8(start + 2 + j, raw - 128)
      } else {
        const nibble = (raw + Math.floor(j / 16) * 7) % 16
        values[i] = (nibble - 8) * scale
        const pos = start + 2 + j % 16
        packed.setUint8(pos, packed.getUint8(pos) | (j < 16 ? nibble : nibble * 16))
      }
    }
  }
  return {
    buffer: input(packed), bytes: new Uint8Array(packed.buffer), values,
    multiply: x => vector(rows, r => dot(values.subarray(r*n, (r+1)*n), x)),
  }
}
const uniform = gpu.buffer('step', 8, null, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
const position = t => device.queue.writeBuffer(uniform, 0, new Uint32Array([0, t]))

async function projections() {
  // Independent Q6_K encoder, with alternating half-word alignment and
  // negative block/sub-block scales. Cover every code and plane.
  const packed = new DataView(new ArrayBuffer(2 * 210))
  const expected = vector(512, i => {
    const base = Math.floor(i / 256) * 210
    const scale = base ? -1 / 128 : 1 / 64
    packed.setFloat16(base + 208, scale, true)
    const sub = Math.floor(i / 16) * 8 - 128
    packed.setInt8(base + 192 + Math.floor(i % 256 / 16), sub)
    const code = (i * 11 + Math.floor(i / 32)) % 64
    const half = Math.floor(i % 256 / 128)
    const plane = Math.floor(i % 128 / 32)
    const low = base + half * 64 + (plane % 2) * 32 + i % 32
    const high = base + 128 + half * 32 + i % 32
    packed.setUint8(low, packed.getUint8(low) | ((code & 15) << (plane >= 2 ? 4 : 0)))
    packed.setUint8(high, packed.getUint8(high) | ((code >> 4) << (plane * 2)))
    return scale * sub * (code - 32)
  })
  const expanded = output(512)
  await compare('q6_k unpack', [
    kernel(wgsl.embedding('q6_k', 512), [uniform, input(packed), expanded], 8),
  ], expanded, expected, 0)
  const x = vector(64, i => Math.sin(i * 0.8)), xb = input(x), y = output(64)
  for (const format of ['q4_0', 'q8_0', 'f16']) {
    const w = matrix(format, 7)
    const all = output(w.values.length)
    await compare(format + ' unpack', [
      kernel(wgsl.embedding(format, w.values.length), [uniform, w.buffer, all], 64),
    ], all, w.values, 0)
    await compare(format + ' matvec', [
      kernel(wgsl.matvec(format, 64), [xb, w.buffer, y], 64),
    ], y, w.multiply(x))
    if (format === 'q4_0') {
      for (const layout of [control, split]) {
        const label = layout.pack ? 'split' : 'word control'
        const buffer = layout.pack ? input(layout.pack(w.bytes)) : w.buffer
        await compare(label + ' unpack', [
          kernel(layout.embedding(w.values.length), [uniform, buffer, all], 64),
        ], all, w.values, 0)
        for (const mode of ['write', 'bias', 'add']) {
          const result = input(x)
          const args = [xb, buffer, result]
          if (mode === 'bias') args.push(input(x))
          await compare(label + ' ' + mode, [
            kernel(layout.matvec(64, mode), args, 8),
          ], result, w.multiply(x).map((v, i) => mode === 'write' ? v : v + x[i]))
        }
      }
    }
  }
  for (const n of [896, 4864]) {
    const w = matrix('q4_0', 7, n)
    const values = vector(n, i => Math.sin(i * 0.8) / 8)
    const weights = input(split.pack(w.bytes))
    await compare('split matvec ' + n, [
      kernel(split.matvec(n, 'write'), [input(values), weights, y], 8),
    ], y, w.multiply(values))
  }
  const scale = vector(64, i => (i+1)/64)
  const rms = Math.sqrt(dot(x, x) / x.length + 1e-6)
  await compare('RMSNorm', [kernel(wgsl.rms, [xb, input(scale), y], 1)], y,
    x.map((a, i) => a * scale[i] / rms))

  const gate = matrix('f16', 10), up = matrix('q4_0', 4), down = matrix('f16', 11)
  const g = output(64), u = output(64)
  const a = gate.multiply(x), b = up.multiply(x)
  const mlp = down.multiply(a.map((v, i) => v * b[i] / (1 + Math.exp(-v))))
  await compare('SwiGLU MLP and residual', [
    kernel(wgsl.matvec('f16', 64), [xb, gate.buffer, g], 64),
    kernel(wgsl.matvec('q4_0', 64), [xb, up.buffer, u], 64),
    kernel(wgsl.swiglu, [g, u], 1),
    kernel(wgsl.matvec('f16', 64, 'add'), [g, down.buffer, xb], 64),
  ], xb, mlp.map((v, i) => v + x[i]))
}

const query = t => vector(896, i => Math.cos(i * 0.43 + t))
const key = t => vector(128, i => Math.sin(i * 0.13 - t))
const value = t => vector(128, i => Math.cos(i * 0.1 - t * 0.3))

function rope(x, t) {
  return x.map((v, i) => {
    const angle = t / 1e6 ** ((i % 32) / 32)
    const other = i % 64 < 32 ? -x[i+32] : x[i-32]
    return v * Math.cos(angle) + other * Math.sin(angle)
  })
}

// Recompute the entire prefix from raw K/V every time, without a cache.
function uncached(t, final = t) {
  const q = rope(query(final), t)
  const keys = Array.from({ length: t + 1 }, (_, j) => rope(key(j === t ? final : j), j))
  const values = keys.map((_, j) => value(j === t ? final : j))
  const out = new Float32Array(896)
  for (let h = 0; h < 14; h++) {
    const offset = h < 7 ? 0 : 64
    const scores = keys.map(k => dot(q.slice(h*64, h*64+64), k.slice(offset, offset+64)) / 8)
    const weights = scores.map(s => f32(Math.exp(s - Math.max(...scores))))
    const sum = weights.reduce((a, b) => f32(a+b))
    for (let j = 0; j < 64; j++)
      out[h*64+j] = dot(weights, values.map(v => v[offset+j])) / sum
  }
  return out
}

async function cached() {
  // Poison future slots to expose a missing causal mask or reset.
  const keys = input(vector(512*128, () => 37)), values = input(vector(512*128, () => 23))
  const y = output(896)
  for (const t of [0, 1, 2, 3, 0]) {
    position(t)
    const q = input(query(t))
    await compare('RoPE ' + t, [
      kernel(wgsl.rotate, [uniform, q, input(key(t)), input(value(t)), keys, values], 14),
    ], q, rope(query(t), t))
    await compare('cached GQA vs full causal prefix ' + t, [
      kernel(wgsl.attention, [uniform, q, keys, values, y], 14),
    ], y, uncached(t))
  }
  // Cross the workgroup width and exercise the final address in both caches.
  const t = 511
  const prefix = new Float32Array(512 * 128), history = new Float32Array(512 * 128)
  for (let i = 0; i < t; i++) {
    prefix.set(rope(key(i), i), i * 128)
    history.set(value(i), i * 128)
  }
  position(t)
  const q = input(query(t)), ks = input(prefix), vs = input(history)
  await compare('last KV slot vs full causal prefix', [
    kernel(wgsl.rotate, [uniform, q, input(key(t)), input(value(t)), ks, vs], 14),
    kernel(wgsl.attention, [uniform, q, ks, vs, y], 14),
  ], y, uncached(t))
}

async function batched() {
  const rows = 7, padded = 8, n = 896
  const times = (run, count = rows) => pass => run(pass, count)
  const ids = new Uint32Array([64, 63, 3, 127, 0, 98, 16])
  const w = matrix('q4_0', 13, n), other = matrix('q4_0', 8, n)
  const samples = vector(n * padded, i => Math.cos(i * 0.021) / 8)
  const bias = vector(64, i => Math.sin(i))
  const residual = vector(64 * padded, i => Math.cos(i))
  for (const layout of [control, split]) {
    const label = layout.pack ? 'split' : 'gguf'
    const packed = m => layout.pack ? input(layout.pack(m.bytes)) : m.buffer
    const out = output(n * rows), tokens = input(ids)
    await compare(label + ' gather', [w, other].map((m, i) =>
      times(kernel(layout.gather(n, 64 * i, 64), [tokens, packed(m), out], n / 64))),
    out, vector(n * rows, i => {
      const id = ids[Math.floor(i / n)]
      return (id < 64 ? w : other).values[(id % 64) * n + i % n]
    }), 0)
    for (const mode of ['write', 'bias', 'add']) {
      const y = input(residual)
      const args = [input(samples), packed(w), y]
      if (mode === 'bias') args.push(input(bias))
      const expected = residual.slice()
      for (let r = 0; r < padded; r++) {
        const dot = w.multiply(samples.subarray(r*n, (r+1)*n))
        expected.set(dot.map((v, i) => v + (mode === 'bias' ? bias[i] :
          mode === 'add' ? residual[r*64+i] : 0)), r*64)
      }
      await compare(label + ' tiled ' + mode, [
        times(kernel(layout.matmul(n, mode), args, 8), Math.ceil(rows / tileRows)),
      ], y, expected)
    }
  }
  const scale = vector(n, i => i / n)
  const normalized = output(n * rows)
  const expected = new Float32Array(n * rows)
  for (let r = 0; r < rows; r++) {
    const x = samples.subarray(r*n, (r+1)*n)
    const rms = Math.sqrt(dot(x, x) / n + 1e-6)
    expected.set(x.map((v, i) => v * scale[i] / rms), r*n)
  }
  await compare('batch RMS', [times(kernel(wgsl.rms, [input(samples), input(scale), normalized], 1))],
    normalized, expected)
  await compare('batch SwiGLU', [times(kernel(wgsl.swiglu, [normalized, input(samples)], n / 64))],
    normalized, expected.map((v, i) => v * samples[i] / (1 + Math.exp(-v))))
}

async function causal() {
  const keys = input(vector(512*128, () => 37)), values = input(vector(512*128, () => 23))
  // Reuse the same cache across chunks. Only perturb the final token, then
  // require bit-identical results for every earlier query in that chunk.
  async function chunk(start, count, perturb = false) {
    position(start)
    const stack = (fn, size) => {
      const data = new Float32Array(count * size)
      for (let i = 0; i < count; i++) {
        const t = start + i
        data.set(fn(t + (perturb && i === count-1 ? 1 : 0), t), i * size)
      }
      return data
    }
    const q = input(stack(query, 896)), k = input(stack(key, 128)), v = input(stack(value, 128))
    const y = output(count * 896)
    await compare('batch RoPE at ' + start, [
      pass => kernel(wgsl.rotate, [uniform, q, k, v, keys, values], 14)(pass, count),
    ], q, stack((i, t) => rope(query(i), t), 896))
    const expected = stack((i, t) => uncached(t, i), 896)
    return compare('batch GQA at ' + start, [
      pass => kernel(wgsl.attention, [uniform, q, keys, values, y], 14)(pass, count),
    ], y, expected)
  }
  await chunk(0, 1)
  const original = await chunk(1, 5)
  const changed = await chunk(1, 5, true)
  assert.deepEqual(original.slice(0, -896), changed.slice(0, -896))
  assert.notDeepEqual(original.slice(-896), changed.slice(-896))
}

try {
  position(0)
  await projections()
  await cached()
  await batched()
  await blockedProjections()
  await causal()
} finally {
  gpu.close()
}

// Cover every distinct matrix shape and epilogue. Check every live output
// against the four-row kernel and independently decode sampled CPU columns
// at channel boundaries. Reuse the same synthetic GGUF in both layouts.
async function blockedProjections() {
  for (const { width, hidden, kv } of [models.q4_0, models['1.5b'], models['3b']]) {
    for (const [n, channels, mode] of [
      [width, width, 'bias'], [width, kv, 'bias'], [width, width, 'add'],
      [width, hidden, 'write'], [hidden, width, 'add'],
    ]) {
      const rows = 35, padded = 64
      const packed = new DataView(new ArrayBuffer(n * channels / 32 * 18))
      for (let b = 0; b < n * channels / 32; b++) {
        packed.setFloat16(b * 18, (b % 5 - 2) / 128, true)
        for (let j = 0; j < 16; j++) packed.setUint8(b * 18 + j + 2, (b * 31 + j * 17 + (b >>> 7)) % 256)
      }
      const x = vector(n * padded, i => Math.sin(i * 0.037) / 8)
      const initial = vector(channels * padded, i => Math.cos(i * 0.21))
      const bias = initial.slice(0, channels)
      const xb = input(x), bb = input(bias)
      const bytes = new Uint8Array(packed.buffer)
      let reference
      for (const layout of [control, split]) {
        const weight = input(layout.pack ? layout.pack(bytes) : bytes)
        for (const tile of [4, 8, 16, 32]) {
          const y = input(initial)
          const args = [xb, weight, y]
          if (mode === 'bias') args.push(bb)
          const stage = gpu.staging(y.size)
          const encoder = device.createCommandEncoder()
          const pass = encoder.beginComputePass()
          kernel(layout.matmul(n, mode, tile), args, channels / (tile === 4 ? 8 : 32))(pass, Math.ceil(rows / tile))
          pass.end()
          gpu.copyReadback(encoder, y, stage)
          gpu.submit(encoder)
          const values = await gpu.read(stage)
          reference ??= values
          for (let i = 0; i < rows * channels; i++)
            assert.ok(Math.abs(values[i] - reference[i]) <= 2e-4 * (1 + Math.abs(reference[i])))
          for (const r of [0, 7, 16, 31, 34]) for (const c of [0, 3, 31, 32, channels - 1]) {
            let sum = 0
            for (let k = 0; k < n; k++) {
              const base = Math.floor((c * n + k) / 32) * 18
              const codes = packed.getUint8(base + 2 + k % 16)
              const w = ((k % 32 < 16 ? codes & 15 : codes >> 4) - 8) * packed.getFloat16(base, true)
              sum = f32(sum + f32(x[r * n + k] * w))
            }
            const i = r * channels + c
            const expected = sum + (mode === 'add' ? initial[i] : mode === 'bias' ? bias[c] : 0)
            assert.ok(Math.abs(values[i] - expected) <= 2e-4 * (1 + Math.abs(expected)))
          }
          stage.destroy()
          y.destroy()
        }
        weight.destroy()
      }
      xb.destroy()
      bb.destroy()
      console.log('Q4 tiles and layouts', n, channels, mode)
    }
  }
}
