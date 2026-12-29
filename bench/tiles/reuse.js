import { attentionPlan, headTiles } from '../../src/attention.js'
import { parseGGUF } from '../../src/gguf.js'
import { gguf, split, tiledQ4 } from '../../src/q4.js'
import { selectedPlan } from './precision.js'

export function reuseArms(size, mode) {
  const base = selectedPlan(size)
  if (mode === 'production' || size !== '3') return { A: null, P: base }
  if (mode === 'heads') return {
    A: null, H4: { ...base, attention: 'h4' }, H8: { ...base, attention: 'h8' },
  }
  const B = { ...base, packing: mode === 'alternate' ? 1 : 2 }
  const C = { ...base, attention: mode === 'alternate' ? 'h8' : 'h4' }
  return { A: null, B, C, D: { ...B, attention: C.attention } }
}

function check(ok, message) {
  if (!ok) throw Error(message)
}

// Timestamp the body of each actual prefill slab on a separate replay.
// Exclude the last-row copy, output projection, selection and readback.
export async function gpuPrefill(model, ids, chunk, execute) {
  const { gpu } = model
  const { device } = gpu
  if (!device.features.has('timestamp-query')) return
  const count = 2 * Math.ceil(ids.length / (chunk ?? gpu.batchPlan.capacity))
  const querySet = device.createQuerySet({ type: 'timestamp', count })
  const resolve = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = gpu.staging(resolve.size)
  let next = 0
  gpu.prefillPass = () => ({ timestampWrites: { querySet, beginningOfPassWriteIndex: next++, endOfPassWriteIndex: next++ } })
  try {
    if (execute) await execute()
    else await model.prefill(ids, undefined, chunk)
    check(next === count, 'Unexpected slab count')
    const encoder = device.createCommandEncoder()
    encoder.resolveQuerySet(querySet, 0, count, resolve, 0)
    gpu.copyReadback(encoder, resolve, stage)
    gpu.submit(encoder)
    const stamps = await gpu.read(stage, BigUint64Array)
    const slabs = []
    for (let i = 0; i < count; i += 2) {
      check(stamps[i + 1] > stamps[i], 'Invalid prefill timestamps')
      slabs.push(Number(stamps[i + 1] - stamps[i]) / 1e6)
    }
    return { slabs, ms: slabs.reduce((a, b) => a + b) }
  } finally {
    delete gpu.prefillPass
    querySet.destroy()
    stage.destroy()
    resolve.destroy()
  }
}

// Replay layer zero on resident activations from a real prompt. Replace
// only weight bindings and use fresh outputs to avoid corrupting inputs.
export async function screenPacking({ model: { gpu }, projections, info }, bytes, arithmetic = false) {
  const { device, batchPlan } = gpu
  const { width, hidden, kv } = info.config
  const { shapes, precision } = batchPlan
  check(device.features.has('timestamp-query') && info.weightLayout === 'split' &&
    batchPlan.half && batchPlan.qkv && batchPlan.ffn === 'swiglu' && precision.norm && precision.gate &&
    !precision.products && batchPlan.attention === 'combined' && !gpu.batchFallback, 'Expected 3B production plan')
  const tensors = arithmetic ? undefined : parseGGUF(bytes).tensors
  const querySet = device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = gpu.staging(16)
  const repeats = 16
  const samples = {}
  for (const [label, shape, channels, slots] of [
    ['batch.qkv', shapes.attn_q, width + 2 * kv, [1, 3, 4]],
    ['attn_output', shapes.attn_output, width, [1]],
    ['batch.swiglu', shapes.ffn_gate, hidden, [1, 3]],
    ['ffn_down', shapes.ffn_down, width, [1]],
    ['attention', null, width, []],
  ]) {
    if (arithmetic && ['ffn_down', 'attention'].includes(label)) continue
    const attention = label === 'attention'
    const rows = attention ? 33 : 32
    const n = label === 'ffn_down' ? hidden : width
    const x = attention ? info.config.heads : channels / shape.channels
    const y = attention ? rows : rows / shape.rows
    const layouts = arithmetic ? { dot: split, fma: split } : attention ? Object.fromEntries(['combined', ...Object.keys(headTiles)]
      .map(key => [key, attentionPlan(key, info.config, device.limits)])) :
      { split, gguf, tile32: tiledQ4(n, 1), tile64: tiledQ4(n, 2) }
    const names = Object.keys(layouts)
    const bindings = [...projections[label].bindings]
    const outputs = (label === 'batch.qkv' ? [2, 5, 6] : attention ? [4] : [2]).map(i => {
      const size = attention ? rows * width * 4 : bindings[i].size / 2
      return bindings[i] = gpu.buffer('observed', size, null,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
    })
    const runs = {}, results = {}, schedule = []
    const allocated = [...outputs]
    for (const [name, layout] of Object.entries(layouts)) {
      const args = [...bindings]
      if (!arithmetic) for (const i of slots) {
        const { data } = tensors.get(bindings[i].label)
        args[i] = gpu.buffer(name, data.length, layout.pack ? layout.pack(data) : data)
        allocated.push(args[i])
      }
      if (attention) {
        const groupsX = x / layout.span, groupsY = Math.ceil(y / layout.rows)
        runs[name] = gpu.kernel(label, layout.code, args, groupsX)
        results[name] = { times: [], groupsX, groupsY, bytes: layout.bytes, lanes: layout.lanes }
        continue
      }
      const code = slots.length === 1 ? layout.panel(n, 'add', shape, true, label === 'ffn_down', false, { fma: name === 'fma' }) :
        layout.combined(n, label.slice(6), shape, true, kv, precision, name === 'fma')
      runs[name] = gpu.kernel(label, code, args, x)
      results[name] = { times: [] }
    }
    const reference = []
    for (let round = -1; round < (arithmetic ? 8 : 2 * names.length); round++) {
      const offset = Math.max(0, round) % names.length
      const order = [...names.slice(offset), ...names.slice(0, offset)]
      if (Math.floor(round / names.length) % 2 === 1) order.reverse()
      if (round >= 0) schedule.push(order)
      for (const name of order) {
        const encoder = device.createCommandEncoder()
        for (const out of outputs) encoder.clearBuffer(out)
        const pass = encoder.beginComputePass({
          timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
        })
        for (let i = 0; i < repeats; i++) runs[name](pass, results[name].groupsY ?? y)
        pass.end()
        encoder.resolveQuerySet(querySet, 0, 2, resolve, 0)
        gpu.copyReadback(encoder, resolve, stage)
        gpu.submit(encoder)
        const [a, b] = await gpu.read(stage, BigUint64Array)
        const ms = Number(b - a) / 1e6 / repeats
        check(ms > 0, 'Invalid timestamp')
        if (round >= 0) {
          results[name].times.push(ms)
          continue
        }
        results[name].warmup = ms
        for (const [i, buffer] of outputs.entries()) {
          const copy = device.createCommandEncoder()
          const read = gpu.staging(buffer.size)
          gpu.copyReadback(copy, buffer, read)
          gpu.submit(copy)
          const values = await gpu.read(read, label === 'batch.swiglu' ? Float16Array : Float32Array)
          read.destroy()
          reference[i] ??= values
          let max = 0
          for (let j = 0; j < values.length; j++)
            max = Math.max(max, Math.abs(values[j] - reference[i][j]) / (1 + Math.abs(reference[i][j])))
          if (arithmetic) (results[name].maxScaledErrors ??= []).push(max)
          check(values.some(v => v !== 0) && (arithmetic ? max < 0.002 : max === 0),
            'Invalid or mismatched output ' + label + '/' + name)
        }
      }
    }
    for (const result of Object.values(results)) {
      const t = result.times.toSorted((a, b) => a - b)
      const mid = t.length / 2
      Object.assign(result, { min: t[0], median: (t[mid - 1] + t[mid]) / 2, max: t.at(-1),
        wins: result.times.filter((v, i) => v < results[names[0]].times[i]).length })
    }
    samples[label] = { rows, n, channels, shape, x, y, schedule, results }
    for (const buffer of allocated) buffer.destroy()
  }
  return { info, batchPlan, timer: 'timestamp-query', repeats, samples }
}
