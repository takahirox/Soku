import { downWork, fullTiles, projectionTiles } from './refine.js'
import { attentionPlan, kvTiles } from '../../src/attention.js'
import { downKernel } from '../../src/down.js'
import { gateKernel } from '../../src/gate.js'
import { split } from '../../src/q4.js'
import { ffnTile, projectionKernel, projectionTile, useTile } from '../../src/tiles.js'
import { gateWork } from './gate.js'
import { schedule, stats } from './head.js'
import { downTiles, gateTiles64 } from './wide.js'

// Count source-level FP32 vectors, including the second row of a
// partially live pair only when that row actually reads K or V.
export function attentionWork(name, start, rows, heads) {
  const { keys, stage = false, pair, share } = kvTiles[name] ?? { keys: 16 }
  const groups = Math.ceil(rows / 4)
  let barriers = 0, visits = 0
  for (let r = 0; r < rows; r += 4) {
    const end = start + Math.min(rows, r + 4)
    const panels = Math.ceil(end / keys)
    barriers += (keys === 16 ? 4 : share ? 3 : 2) * panels - 1 + Number(stage && keys !== 16)
    const step = keys === 16 ? 4 : pair ? 2 : 1
    for (let i = r; i < r + 4 && i < rows; i += step)
      visits += Math.min(start + i + step, end)
  }
  const scores = rows * (start + (rows + 1) / 2)
  return { groups: [[heads, groups]], barriers: barriers * heads, logicalBytes: {
    queries: (stage ? rows : scores) * heads * 512,
    keys: visits * heads * 512, values: visits * heads * 512, output: rows * heads * 256,
  } }
}

export async function screenWide({ model, info, buffers }, ids) {
  const { gpu } = model
  const { device } = gpu
  const { width, hidden, heads, kv } = info.config
  const { gate, down, weight, step, attention, refine, qkv } = buffers
  if (width !== 2048 || hidden !== 11008 || !device.features.has('timestamp-query') ||
      info.weightLayout !== 'split' || gate[2] !== down[0] || gpu.epilogueFallback || attention[0] !== step)
    throw Error('Expected resident 3B graph')
  const queries = device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = gpu.staging(16)
  const allocate = size => gpu.buffer('replay', size, null,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
  const scratch = allocate(128 * 8 * width * 4)
  const residual = allocate(128 * width * 4)
  const norm = allocate(128 * width * 2)
  const activation = allocate(128 * hidden * 2)
  const projected = refine && [width, kv, kv].map(m => allocate(128 * m * 4))
  if (refine && (qkv[0] === gate[0] || gate[0] !== buffers.norm || buffers.output[0] !== attention[4]))
    throw Error('Overwritten projection input')
  const samples = []
  // Use the unpruned graph for capture only. Last-layer Q and normalized
  // activations then contain the entire final live slab.
  for (const length of refine ? [64, 95, 128, 225, 480] : [42, 64, 96, 128, 129, 225, 256, 384, 480]) {
    const start = Math.floor((length - 1) / 128) * 128
    const rows = length - start
    await model.prefill(ids.slice(0, length))
    const plan = gpu.batchPlan
    if (plan.capacity !== 128 || plan.prune || plan.gate.tail !== 'adaptive' || !plan.gate.fma ||
        !plan.down.fma || plan.down.parts !== 8 || plan.epilogue.lanes !== 128 || !plan.epilogue.output)
      throw Error('Unexpected capture plan')
    for (const label of refine ? ['gate', 'down', 'qkv', 'output'] : start ? ['attention'] : ['gate', 'down', 'attention']) {
      const attn = label === 'attention', pair = label === 'gate'
      const projection = label === 'qkv' || label === 'output'
      const combined = label === 'qkv'
      const repeats = attn ? 64 : 8
      const output = attn ? norm : pair ? activation : residual
      const outputs = combined ? projected : [output]
      const reads = outputs.map(out => gpu.staging(out.size))
      const results = {}, runs = {}
      const candidates = projection ? projectionTiles : refine ?
        (rows === 128 ? fullTiles : rows > 64 ? { prefix: true } : {}) : attn ? kvTiles : pair ? gateTiles64 : downTiles
      const variants = ['original', ...Object.keys(candidates)]
      const rotations = schedule(variants, 2 * variants.length)
      for (const name of variants) {
        const before = performance.now()
        let work, tile
        if (projection) {
          const m = combined ? width + 2 * kv : width
          const args = combined ? [...qkv] : [...buffers.output]
          args[2] = outputs[0]
          if (combined) [args[5], args[6]] = projected.slice(1)
          if (name === 'original') {
            tile = plan.shapes[combined ? 'attn_q' : 'attn_output']
            const code = combined ? split.combined(width, 'qkv', tile, true, kv, plan.precision) :
              split.panel(width, 'add', tile, true, true, false, { guarded: true })
            const run = gpu.kernel(label, code, args, m / tile.channels)
            runs[name] = (pass, length) => run(pass, Math.ceil(length / tile.rows))
          } else {
            tile = projectionTile(candidates[name], width, combined ? kv : 0, 128, device.limits)
            if (!tile) throw Error('Unsupported projection ' + name)
            runs[name] = projectionKernel(gpu, split, width, combined ? kv : 0, tile, args, false, step)
          }
          const count = Math.ceil(rows / tile.rows)
          const live = combined && name === 'original' ? count * tile.rows : rows
          work = { groups: [[m / tile.channels, count]], logicalBytes: {
            weights: count * width * m / 32 * 18, inputs: live * width * 2 * m / tile.channels,
            output: live * m * 4, residualRead: combined ? 0 : live * m * 4, bias: combined ? live * m * 4 : 0,
          } }
        } else if (attn) {
          const kernel = attentionPlan(name === 'original' ? 'combined' : name, info.config, device.limits, plan.epilogue)
          const run = gpu.kernel('attention', kernel.code, [...attention.slice(0, 4), output], heads)
          runs[name] = pass => run(pass, Math.ceil(rows / 4))
          work = attentionWork(name, start, rows, heads)
          tile = { ...candidates[name], bytes: kernel.bytes, lanes: kernel.lanes }
        } else {
          const n = pair ? width : hidden, m = pair ? hidden : width
          const base = pair ? gateTiles64.balanced : downTiles.tall
          const fit = t => ffnTile(t, pair, n, m, 128, device.limits)
          tile = fit(refine && (name === 'original' || name === 'prefix') ? base : candidates[name])
          if (name !== 'original' && !tile) throw Error('Unsupported screen geometry')
          const schedule = { ...plan[label], tile }
          if (name === 'prefix') Object.assign(schedule, { prefix: true, capacity: plan.capacity })
          if (tile?.rows === 128) Object.assign(schedule, { tile: fit(base), full: tile })
          runs[name] = pair ?
            gateKernel(gpu, split, n, m, plan.shapes.ffn_gate, schedule, [gate[0], gate[1], output, gate[3]], null, step) :
            downKernel(gpu, split, n, m, 'add', plan.shapes.ffn_down, true, schedule,
              [down[0], down[1], output], scratch, { lanes: 128, weight, norm })
          const shape = useTile(tile, rows) ? tile : plan.shapes['ffn_' + label]
          work = pair ? gateWork(rows, n, m, schedule) : downWork(rows, n, m, schedule, plan.shapes.ffn_down)
          work.large = Boolean(useTile(tile, rows) || schedule.prefix)
          work.matmulBarriers = work.tiles.reduce((sum, t) => sum + 2 * n / (t.depth ?? shape.depth) *
            (m / (t.channels ?? shape.channels)) * t.groups, 0)
        }
        results[name] = { tile, work, setupMs: performance.now() - before, times: [] }
      }
      let reference
      for (const [i, order] of [variants, ...rotations].entries()) for (const name of order) {
        const result = results[name]
        const encoder = device.createCommandEncoder()
        for (const out of outputs) encoder.clearBuffer(out)
        const pass = encoder.beginComputePass({ timestampWrites: {
          querySet: queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } })
        const grids = []
        const trace = {
          setPipeline: p => pass.setPipeline(p), setBindGroup: (j, b) => pass.setBindGroup(j, b),
          dispatchWorkgroups(x, y) { grids.push([x, y]); pass.dispatchWorkgroups(x, y) },
        }
        for (let j = 0; j < repeats; j++) runs[name](j ? pass : trace, rows)
        pass.end()
        encoder.resolveQuerySet(queries, 0, 2, resolve, 0)
        gpu.copyReadback(encoder, resolve, stage)
        if (!i) outputs.forEach((out, j) => gpu.copyReadback(encoder, out, reads[j]))
        gpu.submit(encoder)
        const [a, b] = await gpu.read(stage, BigUint64Array)
        const ms = Number(b - a) / 1e6 / repeats
        if (!(ms > 0) || JSON.stringify(grids) !== JSON.stringify(result.work.groups)) throw Error('Invalid replay')
        if (i) result.times.push(ms)
        else {
          result.warmup = ms
          result.grids = grids
          const values = await Promise.all(reads.map(async (read, j) => {
            const data = await gpu.read(read, attn || pair ? Float16Array : Float32Array)
            const live = rows * (pair ? hidden : j ? kv : width)
            if (projection && name !== 'original' && data.subarray(live).some(v => v !== 0))
              throw Error('Projection wrote padding')
            return data.slice(0, live)
          }))
          reference ??= values
          let max = 0
          for (const [j, data] of values.entries()) {
            if (!data.some(v => v !== 0)) throw Error('Missing output')
            for (let k = 0; k < data.length; k++)
              max = Math.max(max, Math.abs(data[k] - reference[j][k]) / (1 + Math.abs(reference[j][k])))
          }
          result.maxScaledError = max
          if (!(max <= (attn ? 0.001 : pair ? 0 : 0.0002)))
            throw Error('Schedule changed output ' + label + ' ' + length + ' ' + name + ' ' + max)
        }
      }
      for (const result of Object.values(results)) {
        const delta = result.times.map((v, i) => v - results.original.times[i])
        Object.assign(result, stats(result.times), { delta: stats(delta), wins: delta.filter(d => d < 0).length })
      }
      samples.push({ label, length, start, rows, repeats, rotations, results })
      for (const read of reads) read.destroy()
    }
  }
  return { info, ids, batchPlan: gpu.batchPlan, timer: 'timestamp-query', samples }
}
