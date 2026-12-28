import { connect } from '../../src/gpu.js'
import { prepare } from '../../src/qwen.js'
import { parseGGUF, validate, vocab } from '../../src/gguf.js'
import { hashes } from '../../src/artifacts.js'
import { q6Layout } from '../../src/q6.js'
import { matvec } from '../../src/kernels.js'
import { attentionPlan, subgroupAttention, useSubgroup } from '../../src/attention.js'
import { subgroupWidth } from '../../src/subgroups.js'
import { subgroupBase } from './subgroups.js'

export const thresholds = [128, 192, 256, 320, 384]

export function schedule(names, rounds) {
  return Array.from({ length: rounds }, (_, i) => {
    const offset = i % names.length
    const order = [...names.slice(offset), ...names.slice(0, offset)]
    return Math.floor(i / names.length) % 2 ? order.reverse() : order
  })
}

export function stats(values) {
  const sorted = values.toSorted((a, b) => a - b)
  const i = Math.floor(sorted.length / 2)
  return { min: sorted[0], median: (sorted[i] + sorted[sorted.length - 1 - i]) / 2, max: sorted.at(-1) }
}

export function slabPaths(plan, length) {
  const chunk = plan.chunk ?? 64
  return Array.from({ length: Math.ceil(length / chunk) }, (_, i) => {
    const start = chunk * i, rows = Math.min(chunk, length - start)
    const enabled = plan.subgroups?.adaptive ? useSubgroup(plan.subgroups.adaptive, start, rows) :
      plan.attention === 'subgroup'
    const attention = rows < plan.attentionMinRows ? plan.shortAttention : plan.attention
    return { start, rows, kernel: enabled ? 'subgroup' : attention,
      groupsY: enabled ? rows : Math.ceil(rows / plan.attentionRows) }
  })
}

// Capture resident inputs after a real prefill. Only replay the final
// operator in each case. Keep all five vocabulary shards in one GPU pass.
export async function screenHead(api, read, variant, ids) {
  const bytes = await read()
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)).toHex()
  if (hash !== hashes[variant]) throw Error('Wrong checkpoint')
  const parsed = parseGGUF(bytes)
  const config = validate(parsed, variant)
  const { width, heads } = config
  const adapter = await api.requestAdapter({ powerPreference: 'high-performance' })
  const gpu = await connect({ requestAdapter: () => ({
    info: adapter.info, features: adapter.features, requestDevice: ({ requiredFeatures }) =>
      adapter.requestDevice({ requiredFeatures: [...requiredFeatures, 'timestamp-query'] }),
  }) }, true, variant === '3b')
  const { device } = gpu
  const samples = [], shards = []
  let attention
  const kernel = gpu.kernel.bind(gpu)
  gpu.kernel = (label, code, args, groups) => {
    if (label === 'matvec.q6_k') shards.push(args)
    if (label === 'attention') attention = args
    return kernel(label, code, args, groups)
  }
  try {
    if (gpu.info.fallback !== false) throw Error('Hardware required')
    const model = await prepare(gpu, parsed.tensors, () => {}, { config, prefillPlan: { ...subgroupBase(variant.slice(0, -1)), q6Lanes: 0 } })
    const querySet = device.createQuerySet({ type: 'timestamp', count: 2 })
    const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
    const stage = gpu.staging(16)
    async function measure(label, length, names, repeats, count, build) {
      const out = gpu.buffer(label, count * 4, null, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
      const result = gpu.staging(out.size)
      const order = schedule(names, 8)
      const results = {}
      let reference
      for (const name of names) {
        const start = performance.now()
        const run = build(name, out)
        results[name] = { run, times: [], setupMs: performance.now() - start }
      }
      for (const [round, arms] of [names, ...order].entries()) for (const name of arms) {
        const sample = results[name]
        const start = performance.now()
        const enc = device.createCommandEncoder()
        enc.clearBuffer(out)
        const pass = enc.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } })
        const n = round || label === 'attention' ? repeats : 1
        for (let i = 0; i < n; i++) sample.run(pass)
        pass.end()
        enc.resolveQuerySet(querySet, 0, 2, resolve, 0)
        gpu.copyReadback(enc, resolve, stage)
        if (!round) gpu.copyReadback(enc, out, result)
        gpu.submit(enc)
        const [a, b] = await gpu.read(stage, BigUint64Array)
        const ms = Number(b - a) / 1e6 / n
        if (!(ms > 0)) throw Error('Invalid timestamp')
        if (round) sample.times.push(ms)
        else {
          sample.firstMs = performance.now() - start
          sample.firstGPU = ms
          const values = await gpu.read(result)
          reference ??= values
          let max = 0
          for (let i = 0; i < count; i++)
            max = Math.max(max, Math.abs(values[i] - reference[i]) / (1 + Math.abs(reference[i])))
          if (!(max <= 0.002 && values.some(x => x !== 0))) throw Error('Resident replay mismatch ' + max)
          sample.maxScaledError = max
        }
      }
      for (const sample of Object.values(results)) {
        delete sample.run
        const paired = sample.times.map((t, i) => t - results.A.times[i])
        Object.assign(sample, stats(sample.times), { delta: stats(paired), wins: paired.filter(t => t < 0).length })
      }
      samples.push({ label, length, count, repeats, order, results })
      result.destroy()
      out.destroy()
    }
    await model.prefill(ids.slice(0, 225))
    if (gpu.batchFallback || shards.length !== 5) throw Error('Unexpected graph')
    await measure('q6_k', 225, ['A', 'L8', 'L16', 'L32'], 3, vocab, (name, out) => {
      const layout = name === 'A' ? null : q6Layout(+name.slice(1))
      const code = layout ? layout.matvec(width) : matvec('q6_k', width)
      const runs = shards.map(([x, w, y]) => kernel(name, code, [x, w, { ...y, buffer: out }], y.size / 4 / (layout?.rows ?? 1)))
      return pass => { for (const run of runs) run(pass) }
    })
    const lanes = subgroupWidth(gpu.info)
    if (gpu.info.subgroups && lanes) {
      for (const length of [42, 64, 128, 192, 225, 256, 320, 384, 385, 400, 448, 480]) {
        const rows = length % 64 || 64
        await model.prefill(ids.slice(0, length))
        await measure('attention', length, ['A', 'S'], 64, width * 64, (name, out) => {
          const plan = name === 'A' ? attentionPlan('combined', config, device.limits) : subgroupAttention(config, lanes)
          const run = kernel(name, plan.code, [...attention.slice(0, 4), out], heads)
          return pass => run(pass, Math.ceil(rows / plan.rows))
        })
      }
    }
    return { hash, config, ids, adapter: gpu.info, batchPlan: gpu.batchPlan, timer: 'timestamp-query', samples }
  } finally { gpu.close() }
}

export function headArms(size, mode, lanes, threshold, minRows) {
  // Freeze #56 after adoption. Only the production comparison leaves
  // the selected head unforced. In factorial runs P repeats A.
  const A = { ...subgroupBase(size), q6Lanes: 0 }
  if (mode === 'production') return { A, P: null }
  const P = A
  if (size === '0.5') return { A, P }
  const B = { ...A, q6Lanes: lanes }
  if (size === '1.5') return { A, B, P }
  const adaptive = threshold => ({ ...A, subgroups: { attention: true, adaptive: { threshold, minRows } } })
  const S = { ...A, subgroups: { attention: true } }
  if (mode === 'cross') return { A, S, ...Object.fromEntries(thresholds.map(t => ['T' + t, adaptive(t)])) }
  const C = adaptive(threshold)
  const D = { ...B, subgroups: C.subgroups }
  return mode === 'edges' ? { A, S, C, D } : { A, B, C, D, P }
}
