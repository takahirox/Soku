import { subgroupBase } from './subgroups.js'
import { schedule, stats } from './head.js'
import { reduction } from '../../src/down.js'
import { attentionPlan } from '../../src/attention.js'
import { attentionKernels, rmsHalf } from '../../src/kernels.js'
import { split } from '../../src/q4.js'

const storage = { B1: { output: true }, B2: { cache: true }, Both: { output: true, cache: true } }

export function epilogueArms(size, mode, lanes, policy) {
  const base = subgroupBase(size)
  if (mode === 'production' || size !== '3') return { A: base, P: null }
  // Freeze the pre-adoption A and duplicate P after selecting D.
  const arm = epilogue => ({ ...base, epilogue })
  if (mode === 'storage' || mode === 'screen')
    return { A: base, B1: arm(storage.B1), B2: arm(storage.B2), Both: arm(storage.Both), P: base }
  if (![64, 128, 256].includes(lanes) || !Object.hasOwn(storage, policy)) throw Error('Choose lanes and storage')
  return { A: base, B: arm({ lanes }), C: arm(storage[policy]), D: arm({ lanes, ...storage[policy] }), P: base }
}

// Take snapshots of layer 34 during untimed prefill. Its scratch and
// activations are overwritten by layer 35. No copies inside timed passes.
export async function screenEpilogue({ model, info }, ids) {
  const { gpu } = model
  const { device } = gpu
  const { config } = info
  const { width, heads } = config
  if (info.weightLayout !== 'split' || width !== 2048 || !device.features.has('timestamp-query'))
    throw Error('Expected hardware 3B and timestamps')
  const kernel = gpu.kernel.bind(gpu)
  const captured = {}
  let layer = -1
  gpu.kernel = (label, code, args, groups) => {
    const run = kernel(label, code, args, groups)
    if (label === 'rope') layer++
    if (label === 'rms' && args[1].label === 'blk.35.attn_norm.weight') captured.weight = args[1]
    if (layer !== 34) return run
    const copies = []
    function save(name, src) {
      const dst = captured[name] = gpu.buffer(name, src.size)
      copies.push(kernel('snapshot', `
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) i: vec3u) {
  dst[i.x] = src[i.x];
}`, [src, dst], src.size / 256))
    }
    if (label === 'rope') {
      const [step, q, k, v, keys, values] = args
      Object.assign(captured, { step, keys, values })
      save('q', q)
      save('k', k)
      save('v', v)
    }
    if (label === 'matmul.q4_0' && args[1].label.endsWith('attn_output.weight')) {
      captured.projection = args[1]
      save('x', args[2].buffer)
    }
    if (label === 'down.reduce') {
      save('partials', args[0])
      save('residual', args[1].buffer)
    }
    return (pass, rows) => {
      for (const copy of copies) copy(pass)
      run(pass, rows)
    }
  }
  const querySet = device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = gpu.staging(16)
  const samples = []
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  async function read(src) {
    const dst = gpu.staging(src.size)
    const enc = device.createCommandEncoder()
    gpu.copyReadback(enc, src, dst)
    gpu.submit(enc)
    const result = await gpu.read(dst)
    dst.destroy()
    return result
  }
  async function measure(label, length, variants, repeats, build) {
    const names = Object.keys(variants)
    const order = schedule(names, 8)
    const results = {}, runs = {}, buffers = []
    const allocate = size => {
      const dst = gpu.buffer(label, size, null, usage)
      buffers.push(dst)
      return dst
    }
    for (const name of names) {
      const start = performance.now()
      runs[name] = Array.from({ length: repeats }, () => build(variants[name], allocate))
      results[name] = { times: [], setupMs: performance.now() - start }
    }
    let reference
    for (const [i, arms] of [names, ...order].entries()) for (const name of arms) {
      const enc = device.createCommandEncoder()
      for (const { copies } of runs[name]) for (const [src, dst] of copies)
        enc.copyBufferToBuffer(src, 0, dst, 0, src.size)
      const pass = enc.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } })
      for (const run of runs[name]) run.encode(pass)
      pass.end()
      enc.resolveQuerySet(querySet, 0, 2, resolve, 0)
      gpu.copyReadback(enc, resolve, stage)
      gpu.submit(enc)
      const [a, b] = await gpu.read(stage, BigUint64Array)
      const ms = Number(b - a) / 1e6 / repeats
      if (!(ms > 0)) throw Error('Invalid operator timestamp')
      if (i) results[name].times.push(ms)
      else {
        results[name].warmup = ms
        const values = await read(runs[name][0].out)
        reference ??= values
        let max = 0
        for (let j = 0; j < (length % 64 || 64) * width; j++)
          max = Math.max(max, Math.abs(values[j] - reference[j]))
        if (!Number.isFinite(max) || !values.some(x => x !== 0)) throw Error('Invalid replay')
        results[name].maxResidualDelta = max
      }
    }
    for (const result of Object.values(results)) {
      const delta = result.times.map((t, i) => t - results.A.times[i])
      Object.assign(result, stats(result.times), { delta: stats(delta), wins: delta.filter(t => t < 0).length })
    }
    samples.push({ label, length, repeats, order, results })
    for (const b of buffers) b.destroy()
  }
  for (const length of [42, 64, 225, 480]) {
    await model.prefill(ids.slice(0, length))
    gpu.kernel = kernel
    const { batchPlan } = gpu
    if (gpu.batchFallback || batchPlan.down.parts !== 8 || batchPlan.attention !== 'combined')
      throw Error('Unexpected screen control')
    const rows = length % 64 || 64
    const { partials, residual, weight, q, k, v, step, keys, values, projection, x } = captured
    await measure('reduce+rms', length, { A: 0, L64: 64, L128: 128, L256: 256 }, 32, (lanes, allocate) => {
      const out = allocate(residual.size), norm = allocate(out.size / 2)
      const reduce = kernel('reduce', reduction(width, 'add', batchPlan.down, lanes),
        lanes ? [partials, out, weight, norm] : [partials, out], lanes ? 1 : width / 256)
      const rms = !lanes && kernel('rms', rmsHalf, [out, weight, norm], 1)
      return { out, copies: [[residual, out]], encode(pass) {
        reduce(pass, rows)
        if (rms) rms(pass, rows)
      } }
    })
    const half = []
    for (const src of [keys, values]) {
      const data = Float16Array.from(await read(src), v => Math.max(-65504, Math.min(65504, v)))
      half.push(gpu.buffer('prefix', data.byteLength, new Uint8Array(data.buffer)))
    }
    await measure('rope+attention+projection', length, { A: {}, ...storage }, 16, (policy, allocate) => {
      const out = allocate(x.size), query = allocate(q.size)
      const attention = allocate(q.size / (policy.output ? 2 : 1))
      const cache = policy.cache ? half : [keys, values]
      const rotate = kernel('rotate', attentionKernels(config, false, policy.cache).rotate, [step, query, k, v, ...cache], heads)
      const plan = attentionPlan('combined', config, device.limits, policy)
      const attend = kernel('attention', plan.code, [step, query, ...cache, attention], heads)
      const shape = batchPlan.shapes.attn_output
      const project = kernel('project', split.panel(width, 'add', shape, true, policy.output, false, policy.output && { guarded: true }),
        [attention, projection, out, ...(policy.output ? [step] : [])], width / shape.channels)
      return { out, copies: [[q, query], [x, out]], encode(pass) {
        rotate(pass, rows)
        attend(pass, Math.ceil(rows / plan.rows))
        project(pass, Math.ceil(rows / shape.rows))
      } }
    })
    for (const b of half) b.destroy()
  }
  return { info, batchPlan: gpu.batchPlan, timer: 'timestamp-query', samples }
}
