import { parseGGUF } from '../../src/gguf.js'
import { analyzeProducts, halfDot, policies } from '../../src/products.js'
import { gguf, split } from '../../src/q4.js'

function check(ok, message) {
  if (!ok) throw Error(message)
}

const arms = ['fp32', ...policies, 'checked-short']
const repeats = 16
const rows = 32

// Every invocation consumes a different sequence of resident vectors.
// The two conversion controls sum the same two operands without multiplying.
function micro(policy) {
  const convert = policy.startsWith('convert')
  const code = convert ? `
fn widen(v: vec4h) -> vec4f {
  ${policy === 'convert-direct' ? 'return vec4f(v);' : `let bits = bitcast<vec2u>(v);
  return vec4f(unpack2x16float(bits.x), unpack2x16float(bits.y));`}
}
fn halfDot(a: vec4h, w: vec4h) -> f32 {
  let p = widen(a) + widen(w);
  return (p.x + p.y) + (p.z + p.w);
}` : policy === 'fp32' ? '' : halfDot(policy)
  return `enable f16;
@group(0) @binding(0) var<storage, read> xs: array<vec4h>;
@group(0) @binding(1) var<storage, read> ws: array<vec4h>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
${code}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  var sum = 0.0;
  for (var k = 0u; k < 256u; k++) {
    let a = xs[(id.x + k * 64u) % arrayLength(&xs)];
    let w = ws[(id.x * 3u + k * 64u) % arrayLength(&ws)];
    sum += ${policy === 'fp32' ? 'dot(vec4f(a), vec4f(w))' : 'halfDot(a, w)'};
  }
  y[id.x] = sum;
}`
}

function peak(values) {
  let max = 0
  for (const v of values) max = Math.max(max, Math.abs(v))
  check(Number.isFinite(max), 'Nonfinite operand or output')
  return max
}

function stats(times) {
  const sorted = times.toSorted((a, b) => a - b)
  const i = sorted.length / 2
  return { min: sorted[0], median: (sorted[i - 1] + sorted[i]) / 2, max: sorted.at(-1) }
}

export async function screenArithmetic({ model: { gpu }, projections, info }, bytes, expected) {
  const { device, batchPlan } = gpu
  const { width, kv, hidden, layers } = info.config
  const { shapes, precision } = batchPlan
  check(device.features.has('timestamp-query') && batchPlan.half && !gpu.batchFallback &&
    batchPlan.qkv && batchPlan.ffn === 'swiglu' && batchPlan.attention === expected.attention &&
    JSON.stringify(shapes) === JSON.stringify(expected.shapes) &&
    JSON.stringify(precision) === JSON.stringify(expected.precision), 'Expected timed production graph')
  const { tensors } = parseGGUF(bytes)
  const bounds = analyzeProducts(tensors, layers, 'short').bounds[0]
  const layout = info.weightLayout === 'split' ? split : gguf
  const querySet = device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = gpu.staging(16)
  async function read(buffer, type = Float32Array) {
    const staging = gpu.staging(buffer.size)
    const encoder = device.createCommandEncoder()
    gpu.copyReadback(encoder, buffer, staging)
    gpu.submit(encoder)
    const data = await gpu.read(staging, type)
    staging.destroy()
    return data
  }
  const samples = {}
  async function measure(label, variants, bindings, x, y, type, length, range) {
    const runs = {}, results = {}
    const out = bindings[2]
    const names = Object.keys(variants)
    for (const name of names) {
      runs[name] = gpu.kernel(label, variants[name], bindings, x)
      results[name] = { times: [] }
    }
    const schedule = []
    for (let round = -1; round < names.length; round++) {
      const order = round < 0 ? names : [...names.slice(round), ...names.slice(0, round)]
      if (round >= 0) schedule.push(order)
      for (const name of order) {
        const encoder = device.createCommandEncoder()
        encoder.clearBuffer(out)
        const pass = encoder.beginComputePass({
          timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
        })
        for (let i = 0; i < repeats; i++) runs[name](pass, y)
        pass.end()
        encoder.resolveQuerySet(querySet, 0, 2, resolve, 0)
        gpu.copyReadback(encoder, resolve, stage)
        gpu.submit(encoder)
        const [start, end] = await gpu.read(stage, BigUint64Array)
        const ms = Number(end - start) / 1e6 / repeats
        check(ms > 0, 'Invalid timestamp')
        if (round < 0) results[name].warmup = ms
        else results[name].times.push(ms)
      }
    }
    let reference
    for (const name of names) {
      const encoder = device.createCommandEncoder()
      encoder.clearBuffer(out)
      const pass = encoder.beginComputePass()
      runs[name](pass, y)
      pass.end()
      gpu.submit(encoder)
      const values = (await read(out, type)).subarray(0, length)
      const max = peak(values)
      check(max > 0, 'Empty result')
      if (name === 'fp32' || name === 'convert-direct') reference = values
      let delta = 0, squares = 0, changed = 0
      for (let i = 0; i < length; i++) {
        const d = Math.abs(values[i] - reference[i])
        delta = Math.max(delta, d)
        squares += d * d
        if (d) changed++
      }
      Object.assign(results[name], stats(results[name].times), { max, delta, changed, rms: Math.sqrt(squares / length) })
    }
    const diff = (a, b) => results[a].median - results[b].median
    const guardPacked = diff('guarded', 'packed'), guardDirect = diff('guarded-direct', 'direct')
    samples[label] = { range, x, y, length, schedule, results, guardPacked, guardDirect,
      packingGuarded: diff('guarded', 'guarded-direct'), packingPlain: diff('packed', 'direct'),
      interaction: guardPacked - guardDirect, reduction: diff('reduce', 'fp32') }
  }
  const output = size => gpu.buffer('observed', size, null,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
  const upload = data => gpu.buffer('resident', data.byteLength, new Uint8Array(data.buffer))
  const variants = (names, build) => Object.fromEntries(names.map(name => [name, build(name)]))
  for (const [label, key, shape, channels] of [
    ['batch.qkv', 'qkv', shapes.attn_q, width + 2 * kv],
    ['batch.swiglu', 'ffn', shapes.ffn_gate, hidden],
    ['ffn_down', 'down', shapes.ffn_down, width],
  ]) {
    const bindings = [...projections[label].bindings]
    const input = key === 'down' ? precision?.gate : precision?.norm
    const n = key === 'down' ? hidden : width
    const activations = Float16Array.from((await read(bindings[0], input ? Float16Array : Float32Array))
      .subarray(0, n * rows), v => Math.min(65504, Math.max(-65504, v)))
    const range = { activation: peak(activations), weightBound: bounds[key] }
    check(range.activation * range.weightBound <= 15360, 'Unsafe diagnostic short dot')
    const narrow = key === 'ffn' && precision?.gate
    const type = narrow ? Float16Array : Float32Array
    const m = key === 'ffn' ? hidden : width
    bindings[2] = output(64 * m * type.BYTES_PER_ELEMENT)
    if (key === 'ffn') {
      const { data } = tensors.get('blk.0.ffn_gate.weight')
      const view = new DataView(data.buffer, data.byteOffset, data.length)
      const weights = Float16Array.from({ length: n * rows }, (_, i) => {
        const b = Math.floor(i / 32) * 18
        const pair = data[b + 2 + i % 16]
        return ((i % 32 < 16 ? pair & 15 : pair >> 4) - 8) * view.getFloat16(b, true)
      })
      await measure('micro', variants([...arms, 'convert-direct', 'convert-packed'], micro),
        [upload(activations), upload(weights), output(8192 * 4)], 128, 1, Float32Array, 8192,
        { ...range, weight: peak(weights), dotsPerInvocation: 256 })
    }
    const codes = variants(arms, name => {
      const policy = name === 'fp32' ? false : name
      return key === 'down' ? layout.panel(hidden, 'add', shape, true, input, policy) :
        layout.combined(width, key === 'qkv' ? 'qkv' : 'swiglu', shape, true, kv,
          policy ? { ...precision, products: 'all', policy } : precision)
    })
    const groups = rows / shape.rows
    check(Number.isInteger(groups) && groups * shape.rows === 32, 'Wrong projection rows')
    await measure(label, codes, bindings, channels / shape.channels, groups, type, rows * m, range)
  }
  return { info, batchPlan, timer: 'timestamp-query', rows, repeats, samples }
}
