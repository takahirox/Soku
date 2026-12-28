import { attentionPlan, kvTiles } from '../../src/attention.js'
import { downKernel } from '../../src/down.js'
import { gateKernel } from '../../src/gate.js'
import { split } from '../../src/q4.js'
import { ffnTile, useTile } from '../../src/tiles.js'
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
  const { width, hidden, heads } = info.config
  const { gate, down, weight, step, attention } = buffers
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
  const samples = []
  // Use the unpruned graph for capture only. Last-layer Q and normalized
  // activations then contain the entire final live slab.
  for (const length of [42, 64, 96, 128, 129, 225, 256, 384, 480]) {
    const start = Math.floor((length - 1) / 128) * 128
    const rows = length - start
    await model.prefill(ids.slice(0, length))
    const plan = gpu.batchPlan
    if (plan.capacity !== 128 || plan.prune || plan.gate.tail !== 'adaptive' || !plan.gate.fma ||
        !plan.down.fma || plan.down.parts !== 8 || plan.epilogue.lanes !== 128 || !plan.epilogue.output)
      throw Error('Unexpected capture plan')
    for (const label of start ? ['attention'] : ['gate', 'down', 'attention']) {
      const attn = label === 'attention', pair = label === 'gate'
      const repeats = attn ? 64 : 8
      const output = attn ? norm : pair ? activation : residual
      const read = gpu.staging(output.size)
      const results = {}, runs = {}
      const candidates = attn ? kvTiles : pair ? gateTiles64 : downTiles
      const variants = ['original', ...Object.keys(candidates)]
      const rotations = schedule(variants, 2 * variants.length)
      for (const name of variants) {
        const before = performance.now()
        let work, tile
        if (attn) {
          const kernel = attentionPlan(name === 'original' ? 'combined' : name, info.config, device.limits, plan.epilogue)
          const run = gpu.kernel('attention', kernel.code, [...attention.slice(0, 4), output], heads)
          runs[name] = pass => run(pass, Math.ceil(rows / 4))
          work = attentionWork(name, start, rows, heads)
          tile = { ...candidates[name], bytes: kernel.bytes, lanes: kernel.lanes }
        } else {
          const n = pair ? width : hidden, m = pair ? hidden : width
          tile = ffnTile(candidates[name], pair, n, m, 128, device.limits)
          if (name !== 'original' && !tile) throw Error('Unsupported screen geometry')
          const schedule = { ...plan[label], tile }
          runs[name] = pair ?
            gateKernel(gpu, split, n, m, plan.shapes.ffn_gate, schedule, [gate[0], gate[1], output, gate[3]], null, step) :
            downKernel(gpu, split, n, m, 'add', plan.shapes.ffn_down, true, schedule,
              [down[0], down[1], output], scratch, { lanes: 128, weight, norm })
          const shape = useTile(tile, rows) ? tile : plan.shapes['ffn_' + label]
          const count = Math.ceil(rows / shape.rows)
          work = pair ? gateWork(rows, n, m, schedule) : {
            groups: [[m / shape.channels, count * 8], [1, rows]],
            logicalBytes: { weights: count * n * m / 32 * 18, inputs: count * shape.rows * n * 2 * m / shape.channels,
              partialWrite: m * 32 * count * shape.rows, partialRead: rows * m * 32 },
          }
          work.large = Boolean(useTile(tile, rows))
          work.matmulBarriers = 2 * n / shape.depth * m / shape.channels *
            (pair ? work.tiles.reduce((sum, t) => sum + t.groups, 0) : count)
        }
        results[name] = { tile, work, setupMs: performance.now() - before, times: [] }
      }
      let reference
      for (const [i, order] of [variants, ...rotations].entries()) for (const name of order) {
        const result = results[name]
        const encoder = device.createCommandEncoder()
        encoder.clearBuffer(output)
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
        if (!i) gpu.copyReadback(encoder, output, read)
        gpu.submit(encoder)
        const [a, b] = await gpu.read(stage, BigUint64Array)
        const ms = Number(b - a) / 1e6 / repeats
        if (!(ms > 0) || JSON.stringify(grids) !== JSON.stringify(result.work.groups)) throw Error('Invalid replay')
        if (i) result.times.push(ms)
        else {
          result.warmup = ms
          result.grids = grids
          const values = (await gpu.read(read, label === 'down' ? Float32Array : Float16Array)).slice(0, rows * (pair ? hidden : width))
          reference ??= values
          let max = 0
          for (let j = 0; j < values.length; j++)
            max = Math.max(max, Math.abs(values[j] - reference[j]) / (1 + Math.abs(reference[j])))
          result.maxScaledError = max
          if (!values.some(v => v !== 0) || !(max <= (attn ? 0.001 : pair ? 0 : 0.0002)))
            throw Error('Schedule changed output ' + label + ' ' + length + ' ' + name + ' ' + max)
        }
      }
      for (const result of Object.values(results)) {
        const delta = result.times.map((v, i) => v - results.original.times[i])
        Object.assign(result, stats(result.times), { delta: stats(delta), wins: delta.filter(d => d < 0).length })
      }
      samples.push({ label, length, start, rows, repeats, rotations, results })
      read.destroy()
    }
  }
  return { info, ids, batchPlan: gpu.batchPlan, timer: 'timestamp-query', samples }
}
