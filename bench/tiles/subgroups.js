import { attentionPlan, subgroupAttention } from '../../src/attention.js'
import { rmsHalf, subgroupRmsHalf } from '../../src/kernels.js'
import { gateKernel } from '../../src/gate.js'
import { downKernel } from '../../src/down.js'
import { split } from '../../src/q4.js'
import { gateArms, gateBase } from './gate.js'

export function subgroupBase(size) {
  return size === '3' ? gateArms(size, 'final').D : gateBase(size)
}

export function subgroupArms(size, mode) {
  const base = subgroupBase(size)
  const arm = subgroups => ({ ...base, subgroups })
  const B = { rms: true, attention: true }
  const C = { gate: true, down: true, qkv: true, output: true }
  const D = arm({ ...B, ...C })
  if (size !== '3') return { A: base, P: null }
  if (mode === 'isolate') return { A: null, R: arm({ rms: true }), T: arm({ attention: true }), B: arm(B) }
  if (mode === 'production') return { A: base, P: null, F: D }
  return { A: null, B: arm(B), C: arm(C), D }
}

function check(ok, reason) {
  if (!ok) throw Error(reason)
}

// Replay complete operators on the final slab of a production prefill.
// Only the scratch and destinations are replaced. In particular the
// split-down epilogue and both adaptive gate grids are inside the timer.
export async function screenSubgroups({ model, info, projections }, ids) {
  const { gpu } = model
  const { device } = gpu
  const { width, hidden, kv, heads } = info.config
  check(device.features.has('timestamp-query') && device.features.has('subgroups') &&
    info.weightLayout === 'split' && width === 2048 && hidden === 11008, 'Expected 3B hardware with subgroups')
  const querySet = device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = gpu.staging(16)
  const scratch = gpu.buffer('partials', 8 * 64 * width * 4)
  const samples = []
  let captured
  for (const length of [225, 234, 480, 448]) {
    const rows = length % 64 || 64
    await model.prefill(ids.slice(0, length))
    // Replay kernels reuse graph labels and would overwrite the original bindings.
    captured ??= { ...projections }
    const plan = gpu.batchPlan
    check(plan.gate?.tail === 'adaptive' && plan.gate.fma && plan.down.parts === 8 && plan.down.fma &&
      plan.attention === 'combined' && !plan.epilogue && !plan.subgroups && !gpu.batchFallback, 'Wrong screen control')
    const attention = captured.attention?.bindings[4]
    check(attention?.size === width * 64 * 4 && attention === captured.attn_output?.bindings[0],
      'Expected a shared FP32 attention buffer')
    const { shapes, precision } = plan
    const [step] = captured.attention.bindings
    for (const label of ['rms', 'attention', 'lastGate', 'lastDown', 'batch.qkv', 'attn_output']) {
      const args = [...captured[label].bindings]
      const half = label === 'lastGate' || label === 'rms'
      const slots = label === 'batch.qkv' ? [2, 5, 6] : [label === 'attention' ? 4 : 2]
      const outputs = slots.map(i => {
        const channels = i >= 5 ? kv : label === 'lastGate' ? hidden : width
        return args[i] = gpu.buffer('observed', channels * 64 * (half ? 2 : 4), null,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
      })
      function build(variant) {
        const shuffle = variant !== 'A'
        if (label === 'rms') return gpu.kernel(label, shuffle ? subgroupRmsHalf : rmsHalf, args, 1)
        if (label === 'attention') {
          const kernel = shuffle ? subgroupAttention(info.config, variant === 'small' ? 16 : 32) :
            attentionPlan('combined', info.config, device.limits)
          const run = gpu.kernel(label, kernel.code, args, heads)
          return pass => run(pass, Math.ceil(rows / kernel.rows))
        }
        if (label === 'lastGate') return gateKernel(gpu, split, width, hidden, shapes.ffn_gate,
          { ...plan.gate, shuffle }, args, null, step)
        if (label === 'lastDown') {
          const shape = variant === 'wide' ? { ...shapes.ffn_down, rows: 32 } : shapes.ffn_down
          return downKernel(gpu, split, hidden, width, 'add', shape, true, { ...plan.down, shuffle }, args, scratch)
        }
        const qkv = label === 'batch.qkv'
        const shape = qkv ? shapes.attn_q : shapes.attn_output
        const code = qkv ? split.combined(width, 'qkv', shape, true, kv, precision, false, { shuffle }) :
          split.panel(width, 'add', shape, true, false, false, { shuffle })
        const run = gpu.kernel(label, code, args, (qkv ? width + 2 * kv : width) / shape.channels)
        return pass => run(pass, Math.ceil(rows / shape.rows))
      }
      const names = ['A', 'subgroup']
      if (label === 'lastDown') names.push('wide')
      if (label === 'attention') names.push('small')
      const repeats = label === 'rms' ? 512 : 16
      const runs = names.map(build)
      const results = names.map(name => ({ name, times: [] }))
      const schedule = [], reference = []
      for (let round = -1; round < 12; round++) {
        const order = names.map((_, i) => (i + Math.max(round, 0)) % names.length)
        if (Math.floor(round / names.length) % 2 === 1) order.reverse()
        if (round >= 0) schedule.push(order)
        for (const index of order) {
          const result = results[index]
          const encoder = device.createCommandEncoder()
          for (const out of outputs) encoder.clearBuffer(out)
          const pass = encoder.beginComputePass({
            timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
          })
          for (let i = 0; i < repeats; i++) runs[index](pass, rows)
          pass.end()
          encoder.resolveQuerySet(querySet, 0, 2, resolve, 0)
          gpu.copyReadback(encoder, resolve, stage)
          gpu.submit(encoder)
          const [a, b] = await gpu.read(stage, BigUint64Array)
          const ms = Number(b - a) / 1e6 / repeats
          check(ms > 0, 'Invalid timestamp')
          if (round >= 0) result.times.push(ms)
          else {
            result.warmup = ms
            result.maxScaledError = 0
            for (const [i, out] of outputs.entries()) {
              const copy = device.createCommandEncoder()
              const read = gpu.staging(out.size)
              gpu.copyReadback(copy, out, read)
              gpu.submit(copy)
              const values = (await gpu.read(read, half ? Float16Array : Float32Array)).slice(0, rows * out.size / 64 / (half ? 2 : 4))
              read.destroy()
              reference[i] ??= values
              for (let j = 0; j < values.length; j++)
                result.maxScaledError = Math.max(result.maxScaledError, Math.abs(values[j] - reference[i][j]) / (1 + Math.abs(reference[i][j])))
              check(values.some(v => v !== 0) && result.maxScaledError <= 0.002, 'Invalid ' + label + ' ' + result.maxScaledError)
            }
          }
        }
      }
      for (const result of results) {
        const sorted = result.times.toSorted((a, b) => a - b)
        Object.assign(result, { min: sorted[0], median: (sorted[5] + sorted[6]) / 2, max: sorted.at(-1),
          wins: result.times.filter((v, i) => v < results[0].times[i]).length })
      }
      samples.push({ label, length, rows, repeats, schedule, results })
      for (const out of outputs) out.destroy()
    }
  }
  return { info, batchPlan: gpu.batchPlan, ids, timer: 'timestamp-query', samples }
}
