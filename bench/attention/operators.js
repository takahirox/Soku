import { attentionKernels } from '../../src/kernels.js'
import { attentionPlan, groupTiles, registerTiles, headTiles, subgroupAttention } from '../../src/attention.js'
import { context as defaultContext, models } from '../../src/gguf.js'
import { connect } from '../../src/gpu.js'

// Scalar, double-precision, independently indexed reference. Normalize
// explicitly before multiplying by V. Only the absolute prefix exists.
export function reference({ heads, headSize, kvHeads }, q, k, v, start) {
  const output = new Float64Array(q.length)
  for (let i = 0; i < q.length; i += headSize) {
    const row = Math.floor(i / headSize / heads)
    const group = Math.floor((i / headSize % heads) * kvHeads / heads)
    const weights = []
    const index = t => (t * kvHeads + group) * headSize
    for (let t = 0; t <= start + row; t++) {
      let dot = 0
      for (let j = 0; j < headSize; j++) dot += q[i + j] * k[index(t) + j]
      weights.push(dot / Math.sqrt(headSize))
    }
    const max = Math.max(...weights)
    const exp = weights.map(w => Math.exp(w - max))
    const sum = exp.reduce((a, b) => a + b)
    for (const [t, p] of exp.entries())
      for (let j = 0; j < headSize; j++) output[i + j] += p / sum * v[index(t) + j]
  }
  return output
}

async function exercise(gpu, config, groups) {
  const { device } = gpu
  const { heads, width, kv, headSize } = config
  const context = config.context ?? defaultContext
  const count = 64
  const step = gpu.buffer('step', 8, null, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
  const buffer = size => gpu.buffer('input', size * 4, null, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
  const q = buffer(width * count), k = buffer(kv * context), v = buffer(kv * context)
  const out = gpu.buffer('output', q.size, null, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
  const result = gpu.staging(q.size)
  const plans = [{ name: 'reference', code: attentionKernels(config).attention, rows: 1, bytes: defaultContext * 4 },
    ...['shared', 'blocked', 'combined', ...Object.keys(headTiles),
      ...(context > defaultContext ? ['pair32', 'pair64', ...Object.keys(groupTiles)] : [])].map(name => attentionPlan(name, config, device.limits)).filter(Boolean)]
  const half = context > defaultContext && device.features.has('shader-f16')
  const kh = half && buffer(kv * context / 2), vh = half && buffer(kv * context / 2)
  if (context > defaultContext) {
    for (const name of Object.keys(registerTiles)) {
      const plan = attentionPlan(name, config, device.limits)
      if (plan) plans.push(plan)
    }
    if (half) for (const name of [...Object.keys(groupTiles), ...Object.keys(registerTiles)]) {
      const plan = attentionPlan(name, config, device.limits, { cache: true })
      if (!plan) throw Error('Unsupported half panel ' + name)
      plans.push({ ...plan, cache: true, name: name + 'half' })
    }
  }
  if (groups) plans.splice(0, 2)
  if (gpu.info.subgroups) {
    plans.splice(0, plans.length, plans.find(p => p.name === 'combined'), subgroupAttention(config, 16),
      { ...subgroupAttention(config, 32), name: 'subgroup32' })
  }
  const kernels = plans.map(({ name, code, rows, bytes, span = 1, lanes, stage, cache }) => {
    const run = gpu.kernel(name, code, [step, q, cache ? kh : k, cache ? vh : v, out], heads / span)
    return { name, bytes, cache, tile: { rows, span, lanes, stage, groupsX: heads / span }, encode: (pass, n) => run(pass, Math.ceil(n / rows)) }
  })
  const timestamps = device.features.has('timestamp-query')
  const querySet = timestamps && device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = timestamps && device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = timestamps && gpu.staging(16)
  const repeats = context > defaultContext ? 2 : 32
  async function time(encode, n) {
    await device.queue.onSubmittedWorkDone()
    const start = performance.now()
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass(timestamps ? {
      timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
    } : {})
    for (let j = 0; j < repeats; j++) encode(pass, n)
    pass.end()
    if (timestamps) {
      encoder.resolveQuerySet(querySet, 0, 2, resolve, 0)
      gpu.copyReadback(encoder, resolve, stage)
    }
    gpu.submit(encoder)
    if (timestamps) {
      const [a, b] = await gpu.read(stage, BigUint64Array)
      return Number(b - a) / 1e6 / repeats
    }
    await device.queue.onSubmittedWorkDone()
    gpu.check()
    return (performance.now() - start) / repeats
  }

  const cases = []
  async function test(start, rows, timed = false, extreme = false) {
    const live = start + rows
    const vector = (n, seed) => Float32Array.from({ length: n }, (_, i) => Math.sin(i * seed + i % 37))
    const query = vector(width * rows, 0.13), keys = vector(context * kv, 0.33), values = vector(context * kv, 0.57)
    if (extreme) {
      query.fill(100)
      for (let t = 0; t < live; t++) keys.fill(t % 17 === 16 ? 100 : -100, t * kv, (t + 1) * kv)
    }
    keys.fill(1e6, live * kv)
    values.fill(1e6, live * kv)
    const expected = reference(config, query, keys, values, start)
    for (const [buffer, data] of [[step, new Uint32Array([rows, start])], [q, query], [k, keys], [v, values]])
      device.queue.writeBuffer(buffer, 0, data)
    let rounded
    if (half) {
      const K = new Float16Array(keys), V = new Float16Array(values)
      device.queue.writeBuffer(kh, 0, new Uint8Array(K.buffer))
      device.queue.writeBuffer(vh, 0, new Uint8Array(V.buffer))
      rounded = reference(config, query, new Float32Array(K), new Float32Array(V), start)
    }
    const samples = {}
    for (const { name, bytes, tile, encode, cache } of kernels) {
      const encoder = device.createCommandEncoder()
      encoder.clearBuffer(out)
      const pass = encoder.beginComputePass()
      encode(pass, rows)
      pass.end()
      gpu.copyReadback(encoder, out, result)
      gpu.submit(encoder)
      const actual = await gpu.read(result)
      let max = 0
      for (let i = 0; i < actual.length; i++) {
        const target = (cache ? rounded : expected)[i] ?? 0
        const error = Math.abs(actual[i] - target)
        if (!(error <= (i < expected.length ? 2e-4 * (1 + Math.abs(target)) : 0)))
          throw Error(JSON.stringify({ name, start, rows, headSize, i, target, value: actual[i] }))
        max = Math.max(error, max)
      }
      samples[name] = { bytes, max, tile, groupsY: Math.ceil(rows / tile.rows) }
      if (timed) Object.assign(samples[name], { warmup: await time(encode, rows), ms: [] })
    }
    if (timed) {
      for (let round = 0; round < 8; round++) for (let j = 0; j < kernels.length; j++) {
        const { name, encode } = kernels[(round + j) % kernels.length]
        const ms = await time(encode, rows)
        if (!(ms > 0)) throw Error('Invalid operator timing')
        samples[name].ms.push(ms)
      }
      for (const sample of Object.values(samples)) {
        const sorted = [...sample.ms].sort((a, b) => a - b)
        Object.assign(sample, { min: sorted[0], median: (sorted[3] + sorted[4]) / 2, maxMs: sorted.at(-1),
          wins: sample.ms.filter((v, i) => v < samples[context > defaultContext || config === models['3b'] ? 'combined' : 'reference'].ms[i]).length })
      }
    }
    cases.push({ start, rows, extreme, samples })
  }
  if (context > defaultContext) {
    for (const [start, rows] of [[511, 3], [4095, 2], [8191, 1]]) await test(start, rows)
    await test(0, 17, false, true)
    for (const end of [4096, 8192]) await test(end - 7, 7, groups)
    if (groups) for (const end of [3840, 7936]) await test(end - 64, 64, true)
    return { heads, headSize, repeats, timer: timestamps ? 'timestamp-query' : 'host', cases }
  }
  await test(0, 1)
  await test(0, 19, false, true)
  for (let start = 0; start < context; start += 32) await test(start, 5)
  for (const [start, rows] of [[0, 42], [0, 63], [0, 64], [64, 1], [448, 63], [192, 33], [416, 64], [448, 32], [511, 1]])
    await test(start, rows, true)
  return { heads, headSize, timer: timestamps ? 'timestamp-query' : 'host', repeats, cases }
}

export async function operators(api, subgroups = false, groups = false) {
  const adapter = await api.requestAdapter({ powerPreference: 'high-performance' })
  const gpu = await connect({ requestAdapter: () => ({
    info: adapter.info, features: adapter.features, requestDevice: () => adapter.requestDevice({
      requiredFeatures: [...(adapter.features.has('timestamp-query') ? ['timestamp-query'] : []),
        ...(!subgroups && adapter.features.has('shader-f16') ? ['shader-f16'] : []),
        ...(subgroups && adapter.features.has('subgroups') ? ['subgroups'] : [])],
    }),
  }) }, false, subgroups)
  try {
    if (gpu.info.fallback !== false) throw Error('Hardware required')
    const results = { adapter: gpu.info }
    if (!groups) for (const variant of subgroups ? ['3b'] : ['q4_0', '1.5b', '3b']) results[variant] = await exercise(gpu, models[variant])
    if (!subgroups) for (const variant of ['7b', '14b'])
      results[variant] = await exercise(gpu, { ...models[variant], context: 8192 }, groups)
    return results
  } finally { gpu.close() }
}
