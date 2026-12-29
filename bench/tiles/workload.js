import { matchesRefinements } from './refine.js'
import { screenWide } from './wide-screen.js'
import { captureFFN, liveChunk, screenSlabs, traceGrids } from './slabs.js'
import { screenEpilogue } from './epilogue.js'
import { screenHead, slabPaths } from './head.js'
import { screenSubgroups } from './subgroups.js'
import { gateWork, screenGate } from './gate.js'
import { screenDown } from './down.js'
import { gpuPrefill, screenPacking } from './reuse.js'
import { screenArithmetic } from './arithmetic.js'
import { load, generate } from '../../src/model.js'
import { projections as names, pairStorage, storage } from '../../src/panels.js'
import { gguf, split } from '../../src/q4.js'
import { candidates } from '../mixed/plans.js'
import { tileStorage } from '../../src/qwen.js'

function check(ok, message) {
  if (!ok) throw Error(message)
}

// Request timestamps uniformly. Only isolated passes write them.
async function open(api, read, variant, plan, feature) {
  const adapter = await api.requestAdapter({ powerPreference: 'high-performance' })
  const requiredFeatures = adapter.features.has('timestamp-query') ? ['timestamp-query'] : []
  if (feature === 'screen' && adapter.features.has('subgroups')) requiredFeatures.push('subgroups')
  const buffers = {}
  const instrumented = { requestAdapter: () => ({
    info: adapter.info, features: feature === 'mask' ? new Set([...adapter.features].filter(f => f !== 'subgroups')) : adapter.features, async requestDevice(options) {
      const device = await adapter.requestDevice({
        ...options, requiredFeatures: [...requiredFeatures, ...(options.requiredFeatures ?? [])],
      })
      if (feature === 'refine') buffers.refine = true
      if (buffers.refine || feature === 'slabs') captureFFN(device, buffers)
      return device
    },
  }) }
  const start = performance.now()
  let setup
  const model = await load(instrumented, read, message => {
    if (message.startsWith('Compiling')) setup = performance.now()
  }, { expectedVariant: variant, prefillPlan: plan })
  const { gpu, info } = model
  await gpu.device.queue.onSubmittedWorkDone()
  check(info.adapter.fallback === false && model.prefill, 'Hardware Q4 batching required')
  const ready = performance.now()
  const projections = {}, rotations = {}
  const kernel = gpu.kernel.bind(gpu)
  gpu.kernel = (label, code, bindings, groups) => {
    const run = kernel(label, code, bindings, groups)
    if (feature === 'screen' && label === 'rms') projections.rms = { bindings }
    if (label === 'matmul.q4_0' && bindings[1].label.endsWith('.ffn_down.weight'))
      projections.lastDown = { bindings }
    if (label === 'batch.swiglu') projections.lastGate = { bindings }
    if (label === 'attention') projections.attention = { run, bindings, groups }
    if (label.startsWith('rope')) rotations[label] ??= { run, bindings }
    if (label === 'matmul.q4_0' && bindings[1].label.startsWith('blk.0.'))
      projections[bindings[1].label.split('.')[2]] = { run, bindings }
    if (label.startsWith('batch.') || label === 'swiglu' || label === 'rms')
      projections[label] ??= { run, bindings }
    return run
  }
  return { model, buffers, projections, rotations, info: { ...info,
    ...(feature && { subgroupSupport: { advertised: adapter.features.has('subgroups'),
      enabled: gpu.device.features.has('subgroups'), min: adapter.info.subgroupMinSize, max: adapter.info.subgroupMaxSize } }), upload: gpu.upload, shaderF16: gpu.device.features.has('shader-f16'), readyMs: ready - start, setupMs: ready - setup } }
}

export async function isolate({ model: { gpu, info }, projections, rotations }, screen = false, combined = false, rope = false) {
  const { device, batchPlan: { tile, shapes } } = gpu
  const timestamps = device.features.has('timestamp-query')
  const querySet = timestamps && device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = timestamps && device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = timestamps && gpu.staging(16)
  const repeats = rope ? 512 : 16
  const samples = {}
  async function measure(label, run, groups) {
    const times = []
    for (let i = 0; i < 8; i++) {
      await device.queue.onSubmittedWorkDone()
      const start = performance.now()
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass(timestamps ? {
        timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
      } : {})
      for (let j = 0; j < repeats; j++) run(pass, groups)
      pass.end()
      if (timestamps) {
        encoder.resolveQuerySet(querySet, 0, 2, resolve, 0)
        gpu.copyReadback(encoder, resolve, stage)
      }
      gpu.submit(encoder)
      let elapsed
      if (timestamps) {
        const [a, b] = await gpu.read(stage, BigUint64Array)
        elapsed = Number(b - a) / 1e6
      } else {
        await device.queue.onSubmittedWorkDone()
        elapsed = performance.now() - start
      }
      gpu.check()
      check(elapsed > 0, 'Invalid operator timing')
      times.push(elapsed / repeats)
    }
    samples[label] = { warmup: times.shift(), times, ...stats(times) }
  }
  if (rope) {
    const { run, bindings } = rotations['rope.lookup'] ?? rotations.rope
    for (const [position, rows] of [[0, 42], [192, 33], [448, 64]]) {
      device.queue.writeBuffer(bindings[0], 0, new Uint32Array([0, position]))
      await measure(position + '/' + rows, run, rows)
    }
    if (rotations['rope.init']) await measure('init', rotations['rope.init'].run, 1)
    return { timer: timestamps ? 'timestamp-query' : 'host', repeats, samples, workgroupBytes: 0 }
  }
  const rows = 32
  function measureProjection(label, run, rowsPerGroup) {
    return measure(label, run, rows / rowsPerGroup)
  }
  for (const name of names) {
    if (!projections[name] && (combined || gpu.batchPlan.qkv || gpu.batchPlan.ffn)) continue
    const { run, bindings } = projections[name]
    if (!screen) {
      await measureProjection(name, run, shapes?.[name].rows ?? tile)
      continue
    }
    const { width, hidden } = info.config
    const n = name === 'ffn_down' ? hidden : width
    const m = bindings[2].size / (4 * gpu.batchPlan.capacity)
    const mode = bindings.length === 4 ? 'bias' : name === 'attn_output' || name === 'ffn_down' ? 'add' : 'write'
    const layout = info.weightLayout === 'split' ? split : gguf
    for (const [key, shape] of Object.entries(candidates)) for (const half of [false, true]) {
      if (storage(shape, half) > device.limits.maxComputeWorkgroupStorageSize ||
          (half && !device.features.has('shader-f16'))) continue
      const code = layout.panel(n, mode, shape, half)
      const kernel = gpu.kernel('screen', code, bindings, m / shape.channels)
      await measureProjection([name, key, half ? 'half' : 'full'].join('/'), kernel, shape.rows)
    }
  }
  if (combined || gpu.batchPlan.qkv || gpu.batchPlan.ffn) {
    for (const label of ['rms', 'batch.qkv', 'batch.joint', 'batch.swiglu', 'swiglu']) {
      if (!projections[label]) continue
      const rowsPerGroup = label === 'rms' || label === 'swiglu' ? 1 :
        label === 'batch.qkv' ? shapes.attn_q.rows : shapes.ffn_gate.rows
      await measureProjection(label, projections[label].run, rowsPerGroup)
    }
  }
  return { timer: timestamps ? 'timestamp-query' : 'host', repeats, rows, samples }
}

async function stop(model, prompt, chunkSize) {
  const controller = new AbortController()
  const { gpu } = model
  const submit = gpu.submit
  let start
  gpu.submit = encoder => {
    submit.call(gpu, encoder)
    start = performance.now()
    controller.abort()
  }
  try {
    const result = await generate(model, { prompt, maxNewTokens: 17, chunkSize },
      () => { throw Error('Output after stop') }, controller.signal)
    await gpu.device.queue.onSubmittedWorkDone()
    check(result.reason === 'stopped' && result.submissions === 1 && !result.ids.length, 'Stop failed')
    return performance.now() - start
  } finally { gpu.submit = submit }
}

function stats(values) {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return { min: sorted[0], median: (sorted[mid] + sorted[sorted.length - 1 - mid]) / 2, max: sorted.at(-1) }
}

export async function run(api, read, { refine, wide, panels, slabs, epilogue, head, variant, fixtures, arms, schedule, stopSchedule, screen, mixed, combined, rope, precision, attention, expected, products, reuse, down, gate, subgroups }) {
  if (slabs && screen) {
    const current = await open(api, read, variant, arms.A, refine ? 'refine' : 'slabs')
    try {
      if (wide) return await screenWide(current, fixtures.near.promptIds)
      return await screenSlabs(current, fixtures.near.promptIds, panels)
    } finally { current.model.gpu.close() }
  }
  if (epilogue && screen) {
    const current = await open(api, read, variant, arms.A)
    try { return await screenEpilogue(current, fixtures.near.promptIds) }
    finally { current.model.gpu.close() }
  }
  if (head && screen) return screenHead(api, read, variant, fixtures.near.promptIds)
  if (subgroups && screen) {
    // The frozen control builds the batch graph after open installs the capture hook.
    const current = await open(api, read, variant, arms.A, 'screen')
    try { return await screenSubgroups(current, fixtures.near.promptIds) }
    finally { current.model.gpu.close() }
  }
  if (gate && screen) {
    const current = await open(api, read, variant, arms.A)
    try { return await screenGate(current, fixtures.long.promptIds) }
    finally { current.model.gpu.close() }
  }
  if (down && screen) {
    const current = await open(api, read, variant, expected)
    try {
      const result = await screenDown(current, fixtures.long.promptIds)
      result.other = (await screenPacking(current, undefined, true)).samples
      return result
    }
    finally { current.model.gpu.close() }
  }
  const replay = reuse || down || gate
  if (screen && (products || reuse)) {
    const bytes = await read()
    const current = await open(api, () => bytes, variant, expected)
    try {
      await current.model.prefill(fixtures.long.promptIds)
      if (reuse) return await screenPacking(current, bytes)
      return await screenArithmetic(current, bytes, expected)
    } finally { current.model.gpu.close() }
  }
  if (screen) {
    const current = await open(api, read, variant, arms.B)
    try {
      await current.model.prefill(fixtures.long.promptIds)
      check(current.model.gpu.batchPlan.half, 'Expected mixed graph for screen')
      return { info: current.info, candidates, operators: await isolate(current, true) }
    } finally { current.model.gpu.close() }
  }
  const records = [], models = {}, configs = {}, answers = {}, summary = {}
  const names = Object.keys(arms)
  async function trial(arm, workload, round, restart) {
    const { model } = models[arm]
    const { prompt, promptIds, budget } = fixtures[workload]
    if (mixed) model.gpu.trace = { copies: [], maps: [] }
    const streamed = [], idMs = [], textMs = []
    let text = '', throughFirstId, readsThroughFirstId
    if (restart) {
      // generate resets the counter. Until then only the cancelled slab should have run.
      restart.submissionsBeforeReset = model.gpu.submissions
      check(restart.submissionsBeforeReset === 1, 'Intervening GPU work before restart')
    }
    const trace = slabs && round === 'warmup' && traceGrids(model.gpu.device)
    const start = performance.now()
    const chunkSize = slabs ? liveChunk(arms[arm], promptIds.length) : undefined
    const result = await generate(model, { prompt, maxNewTokens: budget, chunkSize }, mixed ? (piece, id) => {
      if (id != null) {
        streamed.push(id)
        idMs.push(performance.now() - start)
        throughFirstId ??= model.gpu.submissions
        readsThroughFirstId ??= model.gpu.trace.maps.length
      }
      if (piece) {
        text += piece
        textMs.push(performance.now() - start)
      }
    } : () => {})
    const totalMs = performance.now() - start
    const { ids, dispatches, batchPlan, batchFallback, prefillFallback, prefillMs, ttftMs,
      prefillSubmissions, prefillDispatches, submissions, gpuBufferBytes } = result
    if (trace) {
      const grids = trace()
      const count = grids.slice(0, prefillSubmissions).flat().flatMap(pass => Object.values(pass)).reduce((a, b) => a + b)
      check(grids.length === submissions && count === prefillDispatches, 'Incomplete grid trace')
      configs[arm].grids ??= {}
      configs[arm].grids[workload] = grids
    }
    const decodeMs = budget === 1 ? 0 : (budget - 1) * 1000 / result.decodeTokensPerSecond
    check(String(result.promptIds) === String(promptIds) && ids.length === budget &&
      String(answers[workload] ??= ids) === String(ids), 'Unmatched IDs for ' + workload + ' ' + arm)
    if (head || epilogue) {
      const { gpu } = model
      check(gpu.q6Lanes === (epilogue ? expected.q6Lanes : arms[arm]?.q6Lanes || (!arms[arm] ? expected.q6Lanes : undefined)) && !gpu.q6Fallback &&
        dispatches['matvec.' + model.info.config.output] === budget * 5, 'Unexpected head')
      if (round === 'first') Object.assign(configs[arm], {
        pipelines: gpu.pipelines.size, q6Lanes: gpu.q6Lanes, limits: Object.fromEntries(
          ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize',
            'maxComputeWorkgroupSizeX', 'maxComputeInvocationsPerWorkgroup'].map(k => [k, gpu.device.limits[k]])),
      })
    }
    const masked = subgroups && arm === 'F'
    const plan = masked ? expected : arms[arm] ?? expected
    const pruned = Boolean(plan?.prune)
    const skipped = pruned ? prefillSubmissions - 1 : 0
    if (refine) check(matchesRefinements(batchPlan, plan.tiles?.refine), 'Unexpected tile refinement')
    if (wide) for (const op of ['gate', 'down']) {
      const tile = plan.tiles?.[op]
      check(Boolean(tile) === Boolean(batchPlan[op]?.tile) &&
        Object.entries(tile ?? {}).every(([k, v]) => batchPlan[op].tile[k] === v), 'Unexpected ' + op + ' tile')
    }
    if (panels) check(Boolean(batchPlan.prune) === pruned &&
      (dispatches['batch.kv'] ?? 0) === (pruned ? prefillSubmissions : 0) &&
      (dispatches['rope.kv'] ?? 0) === (pruned ? prefillSubmissions : 0) &&
      ['last.row', 'batch.q', 'rope.q'].every(k => (dispatches[k] ?? 0) === Number(pruned)), 'Unexpected pruning')
    if (subgroups) {
      check(JSON.stringify(batchPlan.subgroups) === JSON.stringify(plan.subgroups) &&
        (masked ? model.gpu.subgroupFallback === 'Unsupported subgroups' : !model.gpu.subgroupFallback),
        'Unexpected subgroup selection ' + arm + ' ' + model.gpu.subgroupFallback)
    }
    if (reuse) {
      const layout = plan.packing ? 'tile16x' + plan.packing * 32 : 'split'
      check(model.info.weightLayout === layout && model.gpu.upload.packing === plan.packing, 'Packing mismatch')
      if (variant === '3b') {
        const span = { combined: 1, h4: 4, h8: 8 }[plan.attention]
        check(models[arm].projections.attention.groups === 16 / span && batchPlan.headTile === span &&
          batchPlan.attentionRows === (span === 1 ? 4 : 2),
          'Wrong attention tile')
      }
    }
    if (rope) {
      const lookup = Boolean(plan.ropeTable)
      const layers = model.info.config.layers
      check(!model.gpu.ropeFallback && Boolean(batchPlan.ropeTable) === lookup &&
        (dispatches['rope.init'] ?? 0) === Number(lookup && round === 'first') &&
        (dispatches['rope.lookup'] ?? 0) === (lookup ? layers * prefillSubmissions : 0) &&
        dispatches.rope === layers * (budget - 1 + (lookup ? 0 : prefillSubmissions)), 'Unexpected RoPE path')
    }
    if (mixed) {
      if (precision || rope) check(JSON.stringify(batchPlan.precision) === JSON.stringify(plan.precision) &&
        !dispatches.convert && model.gpu.device.features.has('shader-f16'), 'Unexpected precision path')
      if (attention || precision || rope) check(batchPlan.attention === (plan.subgroups?.attention && !plan.subgroups.adaptive ? 'subgroup' : plan.tiles?.attention ?? plan.attention) &&
        dispatches.attention === model.info.config.layers * (prefillSubmissions + budget - 1) - skipped, 'Unexpected attention path')
      check(JSON.stringify(batchPlan.shapes) === JSON.stringify(plan?.shapes) &&
        batchPlan.half === plan?.half && batchPlan.reuse === plan?.reuse, 'Unexpected mixed path')
    }
    const blocks = prefillSubmissions * model.info.config.layers - skipped
    let gateSlabs, fullGates = blocks
    if (gate && variant === '3b') {
      const { layers, width, hidden } = model.info.config
      gateSlabs = Array.from({ length: prefillSubmissions }, (_, i) =>
        gateWork(Math.min(batchPlan.chunk, promptIds.length - i * batchPlan.chunk), width, hidden, batchPlan.gate))
      if (plan.subgroups?.gate) for (const slab of gateSlabs) slab.workgroupBytes = slab.tiles.map(() => 4096)
      const fullLayers = layers - Number(pruned)
      if (pruned) gateSlabs.push(gateWork(1, width, hidden, batchPlan.gate))
      const tiles = gateSlabs.slice(0, prefillSubmissions).flatMap(s => s.tiles)
      const guarded = plan.gate ? tiles.filter(t => t.guarded).length : 0
      if (plan.gate) fullGates = (tiles.length - guarded) * fullLayers
      check(Boolean(plan.gate) === Boolean(batchPlan.gate) &&
        Object.entries(plan.gate ?? {}).every(([k, v]) => batchPlan.gate[k] === v) &&
        (dispatches['gate.tail'] ?? 0) === guarded * fullLayers + Number(pruned) &&
        (dispatches['gate.reduce'] ?? 0) === (plan.gate?.parts > 1 ? blocks : 0), 'Wrong gate path')
    }
    const fused = plan?.epilogue?.lanes ? prefillSubmissions * (model.info.config.layers - 1) : 0
    if (epilogue) {
      check(JSON.stringify(batchPlan.epilogue) === JSON.stringify(plan.epilogue) &&
        !model.gpu.epilogueFallback && (dispatches['down.norm'] ?? 0) === fused &&
        dispatches.rms === 2 * (blocks + (budget - 1) * model.info.config.layers) + budget - fused + skipped,
        'Unexpected epilogue path')
    }
    if (down || gate) {
      check(model.info.weightLayout === 'split' && !model.gpu.upload.packing &&
        Boolean(batchPlan.down) === Boolean(plan.down) &&
        Object.entries(plan.down ?? {}).every(([key, value]) => batchPlan.down[key] === value) &&
        (dispatches['down.reduce'] ?? 0) === (plan.down?.parts > 1 ? blocks - fused : 0), 'Unexpected down path')
    }
    if (combined || attention || rope) {
      check(batchPlan.qkv === plan.qkv && batchPlan.ffn === plan.ffn &&
        (dispatches['batch.qkv'] ?? 0) === (plan.qkv ? blocks - Number(pruned) : 0) &&
        (dispatches['batch.' + plan.ffn] ?? 0) === (plan.ffn ? fullGates : 0) &&
        (dispatches.swiglu ?? 0) === (plan.ffn === 'swiglu' ? 0 : blocks) &&
        (dispatches['ffn.swiglu'] ?? 0) === (budget - 1) * model.info.config.layers, 'Unexpected fusion path')
    }
    check(!batchFallback && !prefillFallback && batchPlan &&
      (!plan || (batchPlan.tile === plan.tile && batchPlan.capacity === plan.capacity && batchPlan.chunk === (chunkSize ?? plan.capacity))) &&
      prefillSubmissions === Math.ceil(promptIds.length / batchPlan.chunk) &&
      dispatches['matmul.q4_0'] === blocks * (7 - (plan?.qkv ? 3 : 0) - (plan?.ffn ? 2 : 0)) &&
      dispatches['greedy.final'] === budget, 'Unexpected path ' + JSON.stringify(result.batchPlan))
    const events = mixed && { text, streamed, idMs, textMs, throughFirstId, readsThroughFirstId,
      promptIds: result.promptIds, reads: model.gpu.trace.maps.length, reason: result.reason,
      nativeDecode: result.decodeTokensPerSecond, greedyDispatches: dispatches['greedy.final'], prefill: result.prefill }
    records.push({ arm, ...((epilogue || head) && variant === '3b' && { slabs: slabPaths(batchPlan, promptIds.length) }), gateSlabs, workload, round, restart, ids, ...events, batchPlan, batchFallback, prefillFallback, ttftMs, prefillMs,
      decodeMs, totalMs, prefillSubmissions, prefillDispatches, submissions, dispatches: { ...dispatches }, gpuBufferBytes,
      ...(subgroups && { subgroupFallback: model.gpu.subgroupFallback }),
      workgroupBytes: batchPlan.shapes ? Object.fromEntries(Object.entries(batchPlan.shapes)
        .map(([key, shape]) => [key, plan?.subgroups?.[{
          attn_q: 'qkv', attn_k: 'qkv', attn_v: 'qkv', attn_output: 'output', ffn_gate: 'gate', ffn_up: 'gate', ffn_down: 'down',
        }[key]] ? shape.channels * shape.depth * 2 * (['ffn_gate', 'ffn_up'].includes(key) ? 2 : 1) : key === 'ffn_gate' && batchPlan.ffn ?
          pairStorage(shape, batchPlan.half) : storage(shape, batchPlan.half)])) : tileStorage(batchPlan.tile), batchSetupMs: round === 'first' ? model.gpu.batchSetupMs : 0 })
  }
  try {
    for (const arm of names) {
      const current = models[arm] = await open(api, read, variant, arms[arm], subgroups && (arm === 'F' ? 'mask' : 'observe'))
      configs[arm] = current.info
      await trial(arm, 'long', 'first')
      if (products) {
        const range = current.model.gpu.productRange
        check(range?.policy === arms[arm]?.precision?.policy, 'Missing product proof')
        configs[arm].range = range
      }
      for (const workload in fixtures) await trial(arm, workload, 'warmup')
    }
    for (const [round, order] of schedule.entries())
      for (const workload in fixtures)
        for (const arm of order) await trial(arm, workload, round)
    const stops = Object.fromEntries(names.map(arm => [arm, []]))
    if (stopSchedule) for (const [round, order] of stopSchedule.entries())
      for (const arm of order) {
        const stopMs = await stop(models[arm].model, fixtures.near.prompt, liveChunk(arms[arm], fixtures.near.promptIds.length))
        // The first request after drain must precede even the timestamp replays.
        if (replay) await trial(arm, 'short', 'reset', { round, stopMs })
        stops[arm].push(stopMs)
      }
    if (replay && (!head || schedule.length >= 8)) {
      for (const arm of names) configs[arm].gpuPrefill = { long: [], near: [] }
      for (const order of schedule) for (const key of ['long', 'near']) for (const arm of order)
        configs[arm].gpuPrefill[key].push(await gpuPrefill(models[arm].model, fixtures[key].promptIds, liveChunk(arms[arm], fixtures[key].promptIds.length)))
    }
    for (const arm of names) {
      const current = models[arm]
      const stopMs = stops[arm]
      if (!stopSchedule) for (let i = 0; i < 3; i++) stopMs.push(await stop(current.model, fixtures.near.prompt))
      if (!replay) await trial(arm, 'short', 'reset')
      configs[arm].stop = { stopMs, ...stats(stopMs) }
      if (!attention && !replay) configs[arm].operators = await isolate(current, false, combined, rope)
      if (!schedule.length) continue
      summary[arm] = {}
      for (const workload in fixtures) {
        const rows = name => records.filter(r => r.arm === name && r.workload === workload && Number.isInteger(r.round))
        const paired = rows(arm), baseline = rows('A')
        const metrics = {}
        for (const key of ['ttftMs', 'prefillMs', 'decodeMs', 'totalMs']) {
          const deltas = paired.map((r, i) => r[key] - baseline[i][key])
          metrics[key] = { ...stats(paired.map(r => r[key])), delta: stats(deltas), wins: deltas.filter(d => d < 0).length }
        }
        summary[arm][workload] = metrics
      }
    }
    return { configs, records, summary }
  } finally {
    for (const { model } of Object.values(models)) model.gpu.close()
  }
}
