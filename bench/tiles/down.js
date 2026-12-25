import { downKernel, downResources } from '../../src/down.js'
import { geometry, storage } from '../../src/panels.js'
import { split } from '../../src/q4.js'
import { selectedPlan } from './precision.js'

export function downArms(size, mode) {
  const base = selectedPlan(size)
  if (mode === 'production') return { A: base, P: null }
  const arm = down => ({ ...base, shapes: { ...base.shapes, ffn_down: wide }, down })
  const parts = 8
  return { A: base, B: arm({ fma: true }), C: arm({ parts }), D: arm({ parts, fma: true }) }
}

// Eight entries per balanced rotation. Hold geometry fixed first, then
// change register reuse, K depth and lane count, then compare split counts.
const wide = geometry(16, 32, 64)
export const screens = {
  arithmetic: [{}, { fma: true }, { unroll: 2 }, { fma: true, unroll: 2 },
    { unroll: 4 }, { fma: true, unroll: 4 }, { parts: 4 }, { parts: 4, fma: true }],
  tiles: [{}, { shape: wide }, { shape: wide, fma: true }, { shape: wide, fma: true, lanes: 128 },
    { shape: geometry(32, 16, 64), fma: true }, { shape: geometry(16, 16, 128), fma: true },
    { shape: geometry(16, 16, 32), fma: true }, { shape: geometry(32, 32, 64), fma: true }],
  split: [{}, { parts: 2 }, { parts: 4 }, { parts: 8 }, { parts: 4, tree: true },
    { parts: 8, tree: true }, { parts: 4, shape: wide }, { parts: 4, shape: wide, lanes: 128 }],
  wide: [{}, { shape: wide, lanes: 128 }, { shape: wide, fma: true, lanes: 128 },
    { shape: wide, parts: 2 }, { shape: wide, parts: 8 }, { shape: wide, parts: 2, lanes: 128 },
    { shape: wide, fma: true, parts: 2, lanes: 128 }, { shape: wide, fma: true, parts: 4, lanes: 128 }],
  joint: [{}, { fma: true }, ...[2, 4, 8].flatMap(parts => [
    { parts, fma: true }, { parts, fma: true, shape: wide },
  ])],
}

function check(ok, message) {
  if (!ok) throw Error(message)
}

export async function screenDown({ model, projections, info }, ids) {
  const { gpu } = model
  const { device } = gpu
  const { hidden: n, width: m, layers } = info.config
  check(device.features.has('timestamp-query') && n === 11008 && m === 2048 && info.weightLayout === 'split',
    'Expected 3B split and timestamps')
  const querySet = device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = gpu.staging(16)
  const output = gpu.buffer('observed', 64 * m * 4, null,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
  const read = gpu.staging(output.size)
  const scratch = gpu.buffer('screen partials', 8 * output.size)
  const repeats = 16, samples = []
  for (const rows of [32, 1, 33, 63, 64]) {
    await model.prefill(ids.slice(0, rows))
    const { batchPlan } = gpu
    const [input, weight] = projections.lastDown.bindings
    check(weight.label === `blk.${layers - 1}.ffn_down.weight` && batchPlan.precision?.gate &&
      !batchPlan.precision.products && !batchPlan.down && !gpu.batchFallback, 'Wrong down graph')
    for (const [series, entries] of Object.entries(screens)) {
      if (rows === 63 && series !== 'arithmetic') continue
      const schedule = [], results = [], runs = []
      for (const { shape = batchPlan.shapes.ffn_down, ...down } of entries) {
        const plan = downResources(down, shape, n, m, 64, device.limits)
        check(plan, 'Unsupported screen geometry')
        const { parts, panels } = plan
        const x = m / shape.channels, y = Math.ceil(rows / shape.rows)
        const padded = y * shape.rows
        const bindings = [input, weight, output]
        // The first entry uses the unmodified production shader.
        if (!runs.length) {
          const run = gpu.kernel('control', split.panel(n, 'add', shape, true, true), bindings, x)
          runs.push(pass => run(pass, y))
        } else runs.push(downKernel(gpu, split, n, m, 'add', shape, true, plan, bindings, scratch))
        results.push({ shape, plan, workgroupBytes: storage(shape, true), padded,
          groups: [[x, y * parts], ...(parts > 1 ? [[Math.ceil(m / 256), rows]] : [])],
          maxBarriers: 2 * Math.ceil(panels / parts),
          logicalBytes: { weights: y * n * m / 32 * 18, inputs: x * padded * n * 2,
            partials: parts > 1 ? (padded + rows) * m * parts * 4 : 0,
            residual: (parts > 1 ? rows : padded) * m * 8 }, times: [] })
      }
      let control
      for (let round = -1; round < entries.length; round++) {
        const order = runs.map((_, i) => (i + Math.max(0, round)) % runs.length)
        if (round >= 0) schedule.push(order)
        for (const i of order) {
          const encoder = device.createCommandEncoder()
          encoder.clearBuffer(output)
          const pass = encoder.beginComputePass({
            timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
          })
          for (let j = 0; j < repeats; j++) runs[i](pass, rows)
          pass.end()
          encoder.resolveQuerySet(querySet, 0, 2, resolve, 0)
          gpu.copyReadback(encoder, resolve, stage)
          if (round < 0) gpu.copyReadback(encoder, output, read)
          gpu.submit(encoder)
          const [a, b] = await gpu.read(stage, BigUint64Array)
          const ms = Number(b - a) / 1e6 / repeats
          check(ms > 0, 'Invalid dispatch interval')
          const result = results[i]
          if (round >= 0) result.times.push(ms)
          else {
            result.warmup = ms
            const values = (await gpu.read(read)).subarray(0, rows * m)
            control ??= values
            let max = 0
            for (let k = 0; k < values.length; k++)
              max = Math.max(max, Math.abs(values[k] - control[k]) / (repeats + Math.abs(control[k])))
            check(max < 0.001 && values.some(v => v !== 0), 'Resident mismatch ' + max)
            result.maxScaledError = max
          }
        }
      }
      for (const result of results) {
        const sorted = result.times.toSorted((a, b) => a - b)
        Object.assign(result, { min: sorted[0], median: (sorted[3] + sorted[4]) / 2, max: sorted[7],
          wins: result.times.filter((v, i) => v < results[0].times[i]).length })
      }
      samples.push({ rows, series, schedule, results })
    }
  }
  return { info, batchPlan: gpu.batchPlan, n, m, ids: ids.slice(0, 64), timer: 'timestamp-query', repeats, samples }
}
