import { orders } from '../../src/ordering.js'
import { gateKernel } from '../../src/gate.js'
import { downKernel } from '../../src/down.js'
import { split } from '../../src/q4.js'
import { subgroupBase } from './subgroups.js'
import { gateWork } from './gate.js'
import { schedule, stats } from './head.js'

export function slabPlan(capacity = 64, gate, down) {
  const base = subgroupBase('3')
  return { ...base, capacity, epilogue: { lanes: 128, output: true },
    gate: { ...base.gate, ...(gate && { order: gate }) },
    down: { ...base.down, ...(down && { order: down }) } }
}

// Freeze the two independent trial switches after the resident screen.
// After adoption, freeze the two pre-#65 controls. Only production C
// and the smaller controls request the unforced default.
export function panelArms(size, mode) {
  if (size !== '3') return { A: null, P: null }
  const base = slabPlan(128)
  if (mode === 'production') return { A: base, P: base, C: null }
  const B = { ...base, down: { ...base.down, panel: 'major' } }
  return { A: base, P: base, B, C: { ...base, prune: true }, D: { ...B, prune: true } }
}

export function slabArms(size, mode, chunk, policy) {
  if (size !== '3') return { A: subgroupBase(size), P: null }
  if (mode === 'production' || (mode === 'edges' && !policy)) return { A: slabPlan(), P: null }
  // Freeze both independent 64-row loads in the original #61 experiments.
  if (mode === 'screen') return { A: slabPlan(256) }
  if (mode === 'capacity') return {
    A: slabPlan(), B: slabPlan(128), C: slabPlan(256), Fixed: { ...slabPlan(256), chunk: 64 },
    Adaptive: { ...slabPlan(256), chunk: 'adaptive' }, P: slabPlan(),
  }
  const [gate, down] = policy.split(',')
  if (![128, 256].includes(chunk) || !orders.includes(gate) || !orders.includes(down))
    throw Error('Choose capacity and gate,down order')
  return { A: slabPlan(), B: slabPlan(chunk), C: slabPlan(64, gate, down), D: slabPlan(chunk, gate, down), P: slabPlan() }
}

export function liveChunk(plan, length) {
  return plan?.chunk === 'adaptive' ? (length <= 128 ? 64 : length <= 256 ? 128 : 256) : plan?.chunk
}

// Capture the eager graph's last FFN during setup. Replay after the last
// layer has produced real inputs. Replace destinations and scratch only.
export function captureFFN(device, buffers) {
  const bind = device.createBindGroup.bind(device)
  device.createBindGroup = desc => {
    const args = desc.entries.map(e => e.resource.buffer)
    // Keep the last QKV input live by directing only the last FFN
    // normalization and its consumers to a separate capture buffer.
    if (buffers.refine) {
      if (desc.label === 'batch.qkv') buffers.qkv = args
      if (desc.label === 'matmul.q4_0' && args[1].label.endsWith('attn_output.weight')) buffers.output = args
      if (desc.label === 'rms' && args[1].label === 'blk.35.ffn_norm.weight' && args[2].size === 128 * 2048 * 2) {
        buffers.norm = device.createBuffer({ size: args[2].size, usage: GPUBufferUsage.STORAGE })
        desc.entries[2].resource.buffer = buffers.norm
      }
      if (buffers.norm && ['batch.swiglu', 'gate.tail'].includes(desc.label))
        desc.entries[0].resource.buffer = args[0] = buffers.norm
    }
    if (desc.label === 'attention') buffers.attention = args
    if (desc.label === 'batch.swiglu') buffers.gate = args
    if (desc.label === 'gate.tail') buffers.step = args[4]
    if (desc.label === 'matmul.q4_0' && args[1].label.endsWith('ffn_down.weight')) buffers.down = args
    if (desc.label === 'down.norm') buffers.weight = args[2]
    return bind(desc)
  }
}

export async function screenSlabs({ model, info, buffers }, ids, panels = false) {
  const variants = panels ? ['original', 'major', 'padded'] : orders
  const tuning = order => panels ? { panel: order === 'original' ? undefined : order } : { order }
  const { gpu } = model
  const { device } = gpu
  const { width, hidden } = info.config
  const { gate, down, step, weight } = buffers
  if (width !== 2048 || hidden !== 11008 || !device.features.has('timestamp-query') ||
      info.weightLayout !== 'split' || gate[2] !== down[0] || gpu.epilogueFallback)
    throw Error('Expected optimized hardware 3B')
  const queries = device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = gpu.staging(16)
  const allocate = size => gpu.buffer('replay', size, null,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
  const scratch = allocate(256 * 8 * width * 4)
  const residual = allocate(256 * width * 4)
  const norm = allocate(256 * width * 2)
  const activation = allocate(256 * hidden * 2)
  const samples = [], repeats = 8
  for (const rows of [16, 32, 33, 42, 63, 64, 65, 128, 225, 256]) {
    await model.prefill(ids.slice(0, rows))
    const plan = gpu.batchPlan
    if (plan.capacity !== 256 || plan.gate.tail !== 'adaptive' || !plan.gate.fma ||
        !plan.down.fma || plan.down.parts !== 8 || plan.epilogue.lanes !== 128 || !plan.epilogue.output)
      throw Error('Unexpected replay graph')
    for (const label of ['gate', 'down']) {
      const pair = label === 'gate'
      const output = pair ? activation : residual
      const read = gpu.staging(output.size)
      const results = {}, runs = {}
      const rotations = schedule(variants, panels ? 12 : 8)
      const work = pair ? gateWork(rows, width, hidden, plan.gate) : {
        computed: Math.ceil(rows / 16) * 16, groups: [[width / 32, Math.ceil(rows / 16) * 8], [1, rows]] }
      for (const order of variants) {
        const start = performance.now()
        runs[order] = pair ?
          gateKernel(gpu, split, width, hidden, plan.shapes.ffn_gate, { ...plan.gate, ...tuning(order) },
            [gate[0], gate[1], output, gate[3]], null, step) :
          downKernel(gpu, split, hidden, width, 'add', plan.shapes.ffn_down, true, { ...plan.down, ...tuning(order) },
            [down[0], down[1], output], scratch, { lanes: 128, weight, norm })
        results[order] = { setupMs: performance.now() - start, times: [] }
      }
      let reference
      for (const [i, rotation] of [variants, ...rotations].entries()) for (const order of rotation) {
        const result = results[order]
        const encoder = device.createCommandEncoder()
        encoder.clearBuffer(output)
        const pass = encoder.beginComputePass({ timestampWrites: {
          querySet: queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } })
        const grids = []
        const trace = {
          setPipeline: p => pass.setPipeline(p), setBindGroup: (j, b) => pass.setBindGroup(j, b),
          dispatchWorkgroups(x, y) { grids.push([x, y]); pass.dispatchWorkgroups(x, y) },
        }
        for (let j = 0; j < repeats; j++) runs[order](j ? pass : trace, rows)
        pass.end()
        encoder.resolveQuerySet(queries, 0, 2, resolve, 0)
        gpu.copyReadback(encoder, resolve, stage)
        if (!i) gpu.copyReadback(encoder, output, read)
        gpu.submit(encoder)
        const [a, b] = await gpu.read(stage, BigUint64Array)
        const ms = Number(b - a) / 1e6 / repeats
        if (!(ms > 0) || JSON.stringify(grids) !== JSON.stringify(work.groups)) throw Error('Invalid replay')
        if (i) result.times.push(ms)
        else {
          result.warmup = ms
          const values = (await gpu.read(read, pair ? Float16Array : Float32Array)).slice(0, rows * (pair ? hidden : width))
          reference ??= values
          if (!values.some(v => v !== 0) || !values.every((v, j) => Number.isFinite(v) && v === reference[j]))
            throw Error('Schedule changed output ' + label + ' ' + rows + ' ' + order)
        }
      }
      for (const result of Object.values(results)) {
        const delta = result.times.map((v, i) => v - results.original.times[i])
        Object.assign(result, stats(result.times), { delta: stats(delta), wins: delta.filter(d => d < 0).length })
      }
      samples.push({ label, rows, work, rotations, results })
      read.destroy()
    }
  }
  return { info, ids: ids.slice(0, 256), batchPlan: gpu.batchPlan, timer: 'timestamp-query', repeats, samples }
}

// Record physical grids during warmup only. The last pass in prefill is
// prediction. Each subsequent command encoder belongs to one decode step.
export function traceGrids(device) {
  const create = device.createCommandEncoder
  const submissions = []
  device.createCommandEncoder = function (...args) {
    const encoder = create.apply(this, args)
    const begin = encoder.beginComputePass
    const passes = []
    submissions.push(passes)
    encoder.beginComputePass = function (...options) {
      const pass = begin.apply(this, options)
      const set = pass.setPipeline, dispatch = pass.dispatchWorkgroups
      const grids = {}
      passes.push(grids)
      let label
      pass.setPipeline = function (pipeline) {
        label = pipeline.label
        set.call(this, pipeline)
      }
      pass.dispatchWorkgroups = function (x, y = 1, z = 1) {
        const key = [label, x, y, z].join('/')
        grids[key] = (grids[key] ?? 0) + 1
        dispatch.call(this, x, y, z)
      }
      return pass
    }
    return encoder
  }
  return () => {
    device.createCommandEncoder = create
    return submissions
  }
}
