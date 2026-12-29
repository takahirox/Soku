import { ffnPrefix, useTile } from '../../src/tiles.js'
import { gateKernel, gateResources, narrowGateTiles } from '../../src/gate.js'
import { split } from '../../src/q4.js'
import { downArms } from './down.js'
import { selectedPlan } from './precision.js'

export function gateBase(size) {
  return size === '3' ? downArms(size, 'final').D : selectedPlan(size)
}

export function gateArms(size, mode) {
  const base = gateBase(size)
  if (mode === 'production' || size !== '3') return { A: base, P: null }
  const arm = gate => ({ ...base, gate })
  const B = arm({ fma: true })
  if (mode === 'split') return { A: base, B, S: arm({ parts: 2 }), F: arm({ parts: 2, fma: true }),
    Q: arm({ parts: 4 }), R: arm({ parts: 4, fma: true }) }
  const tail = 'adaptive'
  return { A: base, B, C: arm({ tail }), D: arm({ tail, fma: true }) }
}

export function gateWork(rows, n, m, plan) {
  const { tail = 'fixed', parts = 1 } = plan ?? {}
  const prefix = ffnPrefix(plan ?? {}, rows)
  const wide = useTile(plan?.full, rows) ? plan.full : plan?.tile
  const tiles = narrowGateTiles(rows, plan ?? { tail })
  if (prefix) tiles.unshift({ rows: wide.rows, groups: prefix / wide.rows, live: prefix, offset: 0, guarded: false })
  const channels = t => prefix && !t.offset ? wide.channels : 32
  const depth = t => prefix && !t.offset ? wide.depth : 32
  const dispatched = tiles.reduce((total, t) => total + t.rows * t.groups, 0)
  const computed = tail === 'fixed' || (tail === 'adaptive' && rows % 32 > 16) ? dispatched : rows
  const accessed = plan ? rows : dispatched
  const partialBytes = parts > 1 ? rows * parts * m * 8 : 0
  return {
    rows, dispatched, computed, tiles,
    groups: [...tiles.map(t => [m / channels(t), t.groups * parts]), ...(parts > 1 ? [[Math.ceil(m / 256), rows]] : [])],
    k: Array.from({ length: parts + 1 }, (_, p) => 32 * Math.floor(p * n / 32 / parts)),
    workgroupBytes: tiles.map(t => (t.rows + channels(t) * 2) * depth(t) * 2),
    logicalBytes: { weights: tiles.reduce((total, t) => total + t.groups, 0) * n * m / 32 * 36,
      inputs: tiles.reduce((sum, t) => sum + (plan ? t.live : t.rows * t.groups) * n * 2 * m / channels(t), 0), partialWrite: partialBytes, partialRead: partialBytes, output: accessed * m * 2 },
  }
}

function check(ok, message) {
  if (!ok) throw Error(message)
}

// Untimed companion pipelines count actual entries into the arithmetic
// block at one representative channel vector. Index by row and K block,
// so a missing panel cannot cancel a duplicate on a different partition.
function counted(gpu, visits) {
  return { kernel(label, code, bindings, groups) {
    if (label === 'gate.reduce') return gpu.kernel(label, code, bindings, groups)
    let matches = 0
    const instrumented = code.replace(/let v(\d+) = vec4f\(inputs/g, (expression, i) => {
      matches++
      return `if (group.x == 0u && channel == 0u && k == 0u) {
        atomicAdd(&visits[(token + lane / 8u + ${8 * i}u) * 64u + b], 1u);
      }
      ${expression}`
    })
    check([1, 2, 4].includes(matches), 'Unexpected gate arithmetic')
    return gpu.kernel('coverage', instrumented + `
@group(0) @binding(${bindings.length}) var<storage, read_write> visits: array<atomic<u32>>;`,
      [...bindings, visits], groups)
  } }
}

export async function screenGate({ model, projections, info }, ids) {
  const { gpu } = model
  const { device } = gpu
  const { width: n, hidden: m, layers } = info.config
  check(device.features.has('timestamp-query') && n === 2048 && m === 11008 && info.weightLayout === 'split',
    'Expected hardware 3B split and timestamps')
  const querySet = device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = gpu.staging(16)
  const output = gpu.buffer('observed', 64 * m * 2)
  const read = gpu.staging(output.size)
  const scratch = gpu.buffer('screen partials', 64 * 4 * m * 8)
  const step = gpu.buffer('rows', 8, null, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
  const visits = gpu.buffer('coverage', 64 * 64 * 4, null,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
  const counts = gpu.staging(visits.size)
  const probe = counted(gpu, visits)
  const repeats = 16, samples = []
  const entries = [null, { fma: true }, ...[2, 4].flatMap(parts => [{ parts }, { parts, fma: true }]),
    ...['mask', 'prefix', 'adaptive'].flatMap(tail => [{ tail }, { tail, fma: true }])]
  for (const rows of [1, 2, 4, 8, 16, 17, 31, 32, 33, 42, 63, 64]) {
    await model.prefill(ids.slice(0, rows))
    const { batchPlan } = gpu
    const [input, gate, , up] = projections.lastGate.bindings
    check(gate.label === `blk.${layers - 1}.ffn_gate.weight` && up.label === `blk.${layers - 1}.ffn_up.weight` &&
      batchPlan.precision?.gate && batchPlan.precision.norm && batchPlan.down?.parts === 8 &&
      batchPlan.down.fma && !batchPlan.gate && !gpu.batchFallback, 'Wrong gate graph')
    device.queue.writeBuffer(step, 0, new Uint32Array([rows, 0]))
    const shape = batchPlan.shapes.ffn_gate
    const bindings = [input, gate, output, up]
    const schedule = [], results = [], runs = []
    for (const entry of entries) {
      const plan = entry && gateResources(entry, shape, n, m, 64, device.limits)
      check(!entry || plan, 'Unsupported gate plan')
      function build(backend) {
        if (plan) return gateKernel(backend, split, n, m, shape, plan, bindings, scratch, step)
        const run = backend.kernel('control', split.combined(n, 'swiglu', shape, true, 0, batchPlan.precision), bindings, m / 32)
        return pass => run(pass, Math.ceil(rows / 32))
      }
      const work = gateWork(rows, n, m, plan)
      const verify = build(probe)
      const encoder = device.createCommandEncoder()
      encoder.clearBuffer(visits)
      const pass = encoder.beginComputePass()
      verify(pass, rows)
      pass.end()
      gpu.copyReadback(encoder, visits, counts)
      gpu.submit(encoder)
      const actual = await gpu.read(counts, Uint32Array)
      check(actual.every((v, i) => v === Number(i < work.computed * 64)), 'Incorrect row or K coverage')
      runs.push(build(gpu))
      results.push({ plan, ...work, observedPanelVisits: actual.reduce((a, b) => a + b), times: [] })
    }
    let control
    for (let round = -1; round < entries.length; round++) {
      const order = runs.map((_, i) => (i + Math.max(0, round)) % runs.length)
      if (round >= 0) schedule.push(order)
      for (const i of order) {
        const encoder = device.createCommandEncoder()
        const pass = encoder.beginComputePass({
          timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
        })
        const grids = []
        const trace = {
          setPipeline: p => pass.setPipeline(p), setBindGroup: (j, b) => pass.setBindGroup(j, b),
          dispatchWorkgroups(x, y) { grids.push([x, y]); pass.dispatchWorkgroups(x, y) },
        }
        for (let j = 0; j < repeats; j++) runs[i](j ? pass : trace, rows)
        pass.end()
        encoder.resolveQuerySet(querySet, 0, 2, resolve, 0)
        gpu.copyReadback(encoder, resolve, stage)
        if (round < 0) gpu.copyReadback(encoder, output, read)
        gpu.submit(encoder)
        const [a, b] = await gpu.read(stage, BigUint64Array)
        const ms = Number(b - a) / 1e6 / repeats
        const result = results[i]
        check(ms > 0 && JSON.stringify(grids) === JSON.stringify(result.groups), 'Invalid interval or grid')
        if (round >= 0) result.times.push(ms)
        else {
          result.warmup = ms
          const values = (await gpu.read(read, Float16Array)).subarray(0, rows * m)
          control ??= values
          let max = 0
          for (let j = 0; j < values.length; j++)
            max = Math.max(max, Math.abs(values[j] - control[j]) / (1 + Math.abs(control[j])))
          check(max <= 0.002 && values.some(v => v !== 0), 'Resident mismatch ' + max)
          result.maxScaledError = max
        }
      }
    }
    for (const result of results) {
      const sorted = result.times.toSorted((a, b) => a - b)
      Object.assign(result, { min: sorted[0], median: (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2, max: sorted.at(-1),
        wins: result.times.filter((v, i) => v < results[0].times[i]).length })
    }
    samples.push({ rows, schedule, results })
  }
  return { info, batchPlan: gpu.batchPlan, n, m, ids: ids.slice(0, 64), timer: 'timestamp-query', repeats, samples }
}
