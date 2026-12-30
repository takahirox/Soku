import { connect } from '../../src/gpu.js'
import { validate } from '../../src/gguf.js'
import { generate, sampler } from '../../src/model.js'
import { prepare } from '../../src/qwen.js'
import { readFiles } from '../../src/shards.js'
import { tokenizer } from '../../src/tokenizer.js'
import { gpuPrefill } from '../tiles/reuse.js'
import { plans, schedule } from './plans.js'
import { verify } from './workload.js'

const check = (ok, why) => { if (!ok) throw Error(why) }
const now = () => performance.now()

// Record dispatches only during prefill. Replay the complete last slab
// after restoring the step uniform. Separate passes perturb the
// timings, so report stage diagnostics independently of whole-slab times.
function profile(gpu) {
  const kernel = gpu.kernel.bind(gpu)
  let last, calls, step
  gpu.kernel = (label, code, bindings, x) => {
    const run = kernel(label, code, bindings, x)
    if (label === 'rope') step = bindings[0]
    const stage = label === 'attention' ? label :
      label.startsWith('batch.q') || label === 'batch.kv' ? 'qkv' :
      label === 'matmul.q4_0' ? (bindings[1].label.includes('attn_output') ? 'output' : 'down') :
      label.includes('swiglu') || label.startsWith('gate.') ? 'gate' :
      label.startsWith('down.') ? 'down' : 'other'
    return (pass, y) => {
      if (gpu.prefillPass && label.startsWith('gather.') && pass !== last) {
        last = pass
        calls = []
      }
      if (last === pass) calls.push({ stage, encode: p => run(p, y) })
      run(pass, y)
    }
  }
  return async length => {
    const runs = []
    const rows = (length - 1) % gpu.batchPlan.chunk + 1
    gpu.device.queue.writeBuffer(step, 0, new Uint32Array([rows, length - rows]))
    const body = calls
    for (const { stage, encode } of body) {
      if (runs.at(-1)?.stage !== stage) runs.push({ stage, list: [] })
      runs.at(-1).list.push(encode)
    }
    check(runs.some(r => r.stage === 'attention'), 'Missing attention stage')
    const count = runs.length * 2
    const { device } = gpu
    const querySet = device.createQuerySet({ type: 'timestamp', count })
    const resolve = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
    const staging = gpu.staging(resolve.size)
    try {
      const encoder = device.createCommandEncoder()
      for (const [i, { list }] of runs.entries()) {
        const pass = encoder.beginComputePass({ timestampWrites: { querySet,
          beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } })
        for (const encode of list) encode(pass)
        pass.end()
      }
      encoder.resolveQuerySet(querySet, 0, count, resolve, 0)
      gpu.copyReadback(encoder, resolve, staging)
      gpu.submit(encoder)
      const stamps = await gpu.read(staging, BigUint64Array)
      const ms = {}
      for (const [i, { stage }] of runs.entries()) {
        const elapsed = Number(stamps[i * 2 + 1] - stamps[i * 2]) / 1e6
        ms[stage] = (ms[stage] ?? 0) + elapsed
      }
      return ms
    } finally {
      staging.destroy()
      resolve.destroy()
      querySet.destroy()
    }
  }
}

async function measure(model, fixture, replay, prefillOnly) {
  const { prompt, promptIds, budget } = fixture
  const { gpu } = model
  let wall
  const timer = await gpuPrefill(model, promptIds, undefined, prefillOnly ? undefined : async () => {
    const start = now()
    const r = await generate(model, { prompt, maxNewTokens: budget }, () => {})
    const totalMs = now() - start
    check(String(r.promptIds) === String(promptIds) && r.generated === budget && r.reason === 'length' &&
      r.prefill === 'batch' && r.submissions, 'Changed input, output budget or path')
    wall = { totalMs, ttftMs: r.ttftMs, decode: r.decodeTokensPerSecond, ids: r.ids }
  })
  check(timer?.ms > 0, 'Missing GPU timer')
  const stages = await replay(promptIds.length)
  return { length: promptIds.length, ...wall, ...timer, stages }
}

async function restart(model, cases) {
  const signal = new AbortController()
  const before = now()
  const job = model.prefill(cases.at(-1).promptIds, signal.signal)
  signal.abort()
  check(await job === undefined, 'Cancellation was ignored')
  const cancel = now() - before
  const start = now()
  const id = sampler(0, 42)(await model.prefill(cases[0].promptIds))
  const restart = now() - start
  check(id === sampler(0, 42)(await model.prefill(cases[0].promptIds)), 'Restart changed winner')
  return { cancel, restart, id }
}

export async function tune({ variant, context, cases, mode, arms, steps, onlyRound }, native) {
  const files = native?.files ?? [...document.querySelector('input').files]
  const { parsed, variant: actual, sha256, verifyMs } = await readFiles(files, () => {})
  check(actual === variant, 'Wrong model')
  const config = validate(parsed, variant)
  const tokens = tokenizer(parsed.meta, context)
  const api = native?.api ?? navigator.gpu
  const candidates = plans(variant)
  const names = arms.split(',')
  const screen = mode === 'screen'
  const checking = mode === 'endurance' || mode === 'check' || mode === 'prefix'
  const sequence = checking ? [names] : schedule(names)
  const orders = onlyRound === undefined ? sequence : [sequence[onlyRound]]
  const runs = []
  const selected = cases.filter(c => screen ? c.promptIds.length === 512 :
    mode === 'controls' ? [512, 1024, 2048].includes(c.promptIds.length) : c === cases.at(-1))
  check(selected.length && names.every(n => Object.hasOwn(candidates, n)), 'Invalid arm or workload')
  const logits = checking && (native?.logits ?? new Uint8Array(await (await fetch('/logits')).arrayBuffer()))
  for (const [round, order] of orders.entries()) for (const arm of order) {
    const date = new Date().toISOString()
    const adapter = await api.requestAdapter({ powerPreference: 'high-performance' })
    const gpu = await connect({ requestAdapter: () => ({
      info: adapter.info, features: adapter.features, requestDevice: () => adapter.requestDevice({
        requiredFeatures: ['shader-f16', 'timestamp-query'],
      }),
    }) }, true)
    try {
      const prefillPlan = candidates[arm]
      const replay = profile(gpu)
      const info = { context, adapter: gpu.info, sha256, variant }
      const model = { gpu, info, tokens, ...await prepare(gpu, parsed.tensors, () => {}, { config, context, prefillPlan }) }
      check(gpu.info.fallback === false, 'Hardware required')
      const warm = selected[0].promptIds.slice(0, 256)
      await generate(model, { prompt: cases[0].prompt, maxNewTokens: 2 }, () => {})
      sampler(0, 42)(await model.prefill(warm))
      const plan = gpu.batchPlan
      check(!gpu.batchFallback && !gpu.epilogueFallback && plan.chunk === prefillPlan.capacity &&
        plan.attention === (prefillPlan.tiles?.attention ?? prefillPlan.attention) &&
        !!plan.epilogue?.cache === !!prefillPlan.epilogue?.cache &&
        !!plan.prune === !!prefillPlan.prune && !!plan.qkvTile === !!prefillPlan.tiles?.refine,
        'Fallback for ' + arm + ': ' + (gpu.batchFallback ?? gpu.epilogueFallback ?? JSON.stringify(plan)))
      const limits = {}
      for (const key of ['maxComputeWorkgroupStorageSize', 'maxComputeWorkgroupSizeX', 'maxComputeInvocationsPerWorkgroup',
        'maxComputeWorkgroupsPerDimension', 'maxBufferSize', 'maxStorageBufferBindingSize']) limits[key] = gpu.device.limits[key]
      const result = { date, round: onlyRound ?? round, arm, plan, adapter: gpu.info, limits, bytes: gpu.bytes }
      if (checking) {
        const data = new Float32Array(logits.buffer, logits.byteOffset, logits.length / 4)
        if (mode === 'prefix') {
          const fixture = cases.find(c => c.promptIds.length === steps.input)
          result.prefix = await verify(model, fixture.prompt, context, [steps.decision], data, 'oracle', steps.continuation)
          result.prefix.input = steps.input
          result.prefix.continuation = steps.continuation
        } else {
          result.short = await verify(model, cases[0].prompt, context, steps.short, data.subarray(0, steps.offset), 'verify')
          result.long = await verify(model, cases.at(-1).prompt, context, steps.long, data.subarray(steps.offset), 'oracle')
          if (mode === 'endurance') {
            const { prompt, promptIds } = cases.at(-1)
            const free = await generate(model, { prompt, maxNewTokens: steps.long.length }, () => {})
            check(String(free.promptIds) === String(promptIds) && free.ids.length === steps.long.length &&
              free.reason === 'length' && free.ids[0] === result.long.decisions[0].greedy, 'Free continuation changed')
            result.free = free.ids
          }
        }
      } else {
        result.trials = []
        for (const fixture of selected) result.trials.push(await measure(model, fixture, replay, screen))
        Object.assign(result, await restart(model, cases))
      }
      result.completedAt = new Date().toISOString()
      runs.push(result)
      console.log(result.completedAt, arm, round, result.trials?.map(t => Math.round(t.ms)).join(',') ?? 'checked')
    } finally { gpu.close() }
  }
  return { config, sha256, verifyMs, orders, runs }
}
