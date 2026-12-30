import { ffnTile, projectionKernel, projectionTile } from './tiles.js'
import { gateKernel, gateResources } from './gate.js'
import { downKernel, downResources } from './down.js'
import { analyzeProducts } from './products.js'
import { subgroupWidth } from './subgroups.js'
import { q6Output, selectedLanes } from './q6.js'
import { groupTiles, registerTiles, kvTiles, attentionPlan, subgroupAttention, bindAttention, useSubgroup } from './attention.js'
import { models, vocabulary, context as defaultContext } from './gguf.js'
import { canCombine, convert, supported } from './panels.js'
import { gguf, selectQ4, tiledQ4, tileRows } from './q4.js'
import { outputKernels } from './q8.js'
import { supportsCompute, SetupError } from './gpu.js'
import { greedyOutput } from './greedy.js'
import * as wgsl from './kernels.js'

// Limit vocabulary shards to whole, aligned rows. This keeps each
// one-workgroup-per-row dispatch within WebGPU's 65535 group limit.
export const rowsPerShard = 32768

// The one-row graph already binds larger weights, uses five storage
// bindings and dispatches more groups. Fusion needs 4 KiB for two reductions.
export async function setupFusion(gpu, format, build) {
  const { limits } = gpu.device
  if (format !== 'q4_0' || !supportsCompute(limits) || limits.maxComputeWorkgroupStorageSize < 4096)
    return
  try {
    return await gpu.setupOptional('FFN fusion', build)
  } catch (error) {
    if (!(error instanceof SetupError)) throw error
    gpu.check()
  }
}

export function supportsRopeTable(limits, { headSize }, context = defaultContext) {
  const bytes = context * headSize * 4
  return [64, 128].includes(headSize) && supportsCompute(limits, headSize) &&
    limits.maxStorageBuffersPerShaderStage >= 6 && limits.maxBindingsPerBindGroup >= 7 &&
    limits.maxStorageBufferBindingSize >= bytes && limits.maxBufferSize >= bytes
}

export function supportsEpilogue({ lanes, output, cache }, { features, limits }) {
  return features?.has('shader-f16') && (lanes !== undefined || output === true || cache === true) &&
    [undefined, true, false].includes(output) && [undefined, true, false].includes(cache) &&
    (lanes === undefined || ([64, 128, 256].includes(lanes) && supportsCompute(limits, lanes)))
}

export async function prepare(gpu, tensors, status, options = {}) {
  const { config = models.q4_0, q4 = selectQ4(gpu.info), q8, fusion = true } = options
  const { layers, width, hidden, kv, heads, headSize } = config
  const { context = defaultContext, signal } = options
  const vocab = vocabulary(config)
  const validToken = id => Number.isInteger(id) && id >= 0 && id < vocab
  const { maxStorageBufferBindingSize, maxBufferSize } = gpu.device.limits
  const limit = Math.min(maxStorageBufferBindingSize, maxBufferSize)
  if (!Number.isInteger(context) || context < 512 || context > 8192 || kv * context * 4 > limit)
    throw Error('Context exceeds WebGPU KV buffer limit or supported range')
  if (!supportsCompute(gpu.device.limits, headSize)) throw Error('Insufficient WebGPU limits for attention')
  const { down: schedule, gate: gateSchedule, subgroups, epilogue, prune, tiles, ...base } = options.prefillPlan ?? {}
  // Build the ordinary recovery ladder at 64. The larger fused graph is
  // transactional and can retry this same graph without re-uploading weights.
  const large = epilogue && [128, 256].includes(base.capacity)
  const request = large ? { ...base, capacity: chunkRows } :
    schedule || gateSchedule || epilogue ? base : options.prefillPlan
  const format = tensors.get('token_embd.weight').format
  const normal = selectBatch(format, gpu.device.limits, config)
  const eligible = request?.shapes && normal && normal !== baseline &&
    supported(request, config, gpu.device.limits, gpu.device.features) &&
    selectBatch(format, gpu.device.limits, config, request)?.capacity === request.capacity
  const combine = eligible && canCombine(request, config, gpu.device.limits)
  // Keep the previous narrow geometry for unsupported devices and
  // transactional retry, even if a wider tile fits the workgroup.
  const downShape = schedule?.shape ?? request?.shapes?.ffn_down
  const controlDown = schedule && { ...schedule, panel: undefined }
  const controlGate = gateSchedule && { ...gateSchedule, panel: undefined }
  const downPlan = schedule && combine && request.half && !request.precision?.products &&
    downResources(controlDown, downShape, hidden, width, request.capacity, gpu.device.limits)
  const gatePlan = gateSchedule && downPlan && request.ffn === 'swiglu' &&
    request.precision?.norm && request.precision.gate &&
    gateResources(controlGate, request.shapes.ffn_gate, width, hidden, request.capacity, gpu.device.limits)
  if (combine && request.precision?.policy)
    gpu.productRange = analyzeProducts(tensors, layers, request.precision.policy)
  // Keep embedding and output untouched. Every transformer projection
  // uses the same ordering in the serial, batch and recovery graphs.
  const packing = combine && q4?.pack && [1, 2].includes(request.packing) &&
    [width, hidden].every(n => n % 64 === 0) && kv % 16 === 0 ? request.packing : undefined
  const projectionLayout = packing ? tiledQ4(width, packing) : q4
  const downLayout = packing ? tiledQ4(hidden, packing) : q4
  const { device } = gpu
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  const weights = new Map()
  let uploaded = 0, scratch, packMs = 0, uploadMs = 0
  for (const { name, shape, data, read, length, format } of tensors.values()) {
    const rows = shape[1] ?? 1, stride = (length ?? data.length) / rows
    // Only the vocabulary is row-sharded. Preserve the contiguous layer
    // matrices used by combined projections and fused decode.
    let block = rowsPerShard
    if (rows === vocab && (read || config.vocab)) {
      while (block > 64 && block * stride > limit) block /= 2
    }
    if ((read || config.vocab) && Math.min(block, rows) * stride > limit)
      throw Error('Insufficient WebGPU binding limit for ' + name)
    const layout = format === 'q4_0' ?
      (name.startsWith('blk.') ? (name.endsWith('ffn_down.weight') ? downLayout : projectionLayout) : q4) :
      format === 'q8_0' && name === 'output.weight' ? q8 : null
    const parts = []
    for (let first = 0; first < rows; first += block) {
      const count = Math.min(block, rows - first)
      signal?.throwIfAborted()
      const from = first * stride, to = (first + count) * stride
      let bytes = read ? await read(from, to) : data.subarray(from, to)
      signal?.throwIfAborted()
      if (layout?.pack) {
        // Reuse one shard across both formats. buffer() copies synchronously.
        scratch ??= new Uint8Array(rowsPerShard * width / 32 * (q8?.pack ? 34 : 18))
        const start = performance.now()
        bytes = layout.pack(bytes, scratch)
        packMs += performance.now() - start
      }
      const uniform = combine && request.qkv && name.endsWith('.bias')
      const start = performance.now()
      const buffer = gpu.buffer(name, bytes.length, bytes,
        GPUBufferUsage.STORAGE | (uniform ? GPUBufferUsage.UNIFORM : 0))
      uploadMs += performance.now() - start
      parts.push({ buffer, first, count })
    }
    weights.set(name, { parts, format, layout, n: shape[0] })
    if (++uploaded % 32 === 0) {
      status(`Uploading tensors · ${uploaded} of ${tensors.size}`)
      await new Promise(resolve => setTimeout(resolve, 0))
    }
  }
  gpu.upload = { packMs, uploadMs, scratchBytes: scratch?.length ?? 0, packing }
  scratch = null
  const weightBytes = gpu.bytes
  status('Compiling WebGPU kernels')
  const vector = (name, n) => gpu.buffer(name, n * 4)
  const step = gpu.buffer('step', 8, null, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
  const logits = vector('logits', vocab), staging = gpu.staging(logits.size)
  const single = name => weights.get(name).parts[0].buffer
  const table = weights.get('token_embd.weight')
  const embeddingRows = table.parts[0].count
  function makeCache(allocate, half) {
    const bytes = kv * context * (half ? 2 : 4)
    return Array.from({ length: layers }, (_, i) => [
      allocate('blk.' + i + '.keys', bytes), allocate('blk.' + i + '.values', bytes),
    ])
  }
  let cache
  const normalized = vector('normalized', width)
  const activated = vector('gate', hidden)
  // Prepare all layers atomically. The verified FFN matrices are single
  // shards with the same layout as the other layer projections.
  const fused = fusion && await setupFusion(gpu, table.format, () => {
    const code = (projectionLayout ?? gguf).fused(width)
    return Array.from({ length: layers }, (_, i) => gpu.kernel('ffn.swiglu', code, [
      normalized, single(`blk.${i}.ffn_gate.weight`), activated, single(`blk.${i}.ffn_up.weight`),
    ], hidden / 8))
  })

  // Bind the same layer graph to one row for decode or a reusable slab for
  // prefill. Tiled kernels round up to whole groups and mask trailing rows.
  function graph(rows, allocate = gpu.buffer.bind(gpu), { tile = tileRows, experiment, kernel, coefficients, storage } = {}) {
    const batch = rows > 1
    const { rotate: rotation, attention } = wgsl.attentionKernels({ ...config, context }, Boolean(coefficients), storage?.cache)
    const directAttention = batch && storage?.output
    const fuse = batch && storage?.lanes
    const { qkv, ffn, precision, collectives } = experiment ?? {}
    const activation = (name, n, half) => allocate(name, n * rows * (half ? 2 : 4))
    const x = allocate('residual', width * rows * 4, null,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
    const norm = batch ? activation('normalized', width, precision?.norm) : normalized
    const compact = experiment?.reuse && allocate('half norm', width * rows * 2)
    const q = activation('query', width), k = activation('key', kv), v = activation('value', kv)
    const attn = activation('attention', width, directAttention)
    const gate = batch ? activation('gate', hidden, precision?.gate) : activated
    const up = (batch ? ffn !== 'swiglu' : !fused) ? activation('up', hidden) : undefined
    const scratch = experiment?.down?.scratchBytes && allocate('down partials', experiment.down.scratchBytes)
    const partials = experiment?.gate?.scratchBytes && allocate('gate partials', experiment.gate.scratchBytes)
    const allRows = [], last = [], head = []
    let body = allRows, params = step
    const finalStep = experiment?.prune && allocate('last step', 8, null,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    function normalize(list, name) {
      const code = collectives?.rms ? wgsl.subgroupRmsHalf : precision?.norm ? wgsl.rmsHalf : wgsl.rms
      list.push(gpu.kernel('rms', code, [x, single(name + '.weight'), norm], 1))
      if (compact) list.push(gpu.kernel('convert', convert(width), [norm, compact], Math.ceil(width / 256)))
    }
    let paths
    function project(list, name, input, output, mode = 'write', override, next) {
      const { n, format, parts, layout: stored } = weights.get(name + '.weight')
      const layout = override ?? stored
      for (const { buffer, first, count } of parts) {
        const packed = Boolean(compact && input === norm)
        const bindings = [packed ? compact : input, buffer, { buffer: output, offset: first * 4, size: count * rows * 4 }]
        if (mode === 'bias') bindings.push(single(name + '.bias'))
        if (batch) {
          const shape = experiment?.shapes[name.split('.')[2]]
          const source = layout ?? gguf
          const down = input === gate
          const direct = directAttention && input === attn
          if (direct) bindings.push(params)
          const halfInput = packed || direct || (down && precision?.gate)
          if (down && experiment?.down) {
            const schedule = collectives?.down ? { ...experiment.down, shuffle: true } : experiment.down
            list.push(downKernel(gpu, source, n, count, mode, shape, halfInput, schedule, bindings, scratch, next))
            continue
          }
          const products = down && ['down', 'all'].includes(precision?.products) && (paths?.down ?? true)
          const code = shape ? source.panel(n, mode, shape, experiment.half, halfInput, products,
            direct ? { guarded: true } : collectives?.output && !down ? { shuffle: true } : undefined) :
            source.matmul(n, mode, tile)
          const run = gpu.kernel('matmul.q4_0', code, bindings, count / (shape?.channels ?? (tile === tileRows ? 8 : 32)))
          const larger = direct && experiment.outputTile
          const wide = larger && projectionKernel(gpu, source, n, 0, larger, bindings)
          list.push((pass, length) => wide && length >= 64 ? wide(pass, length) :
            run(pass, Math.ceil(length / (shape?.rows ?? tile))))
        } else {
          const code = layout ? layout.matvec(n, mode) : wgsl.matvec(format, n, mode)
          const rowsPerGroup = layout ? (layout.rows ?? 8) : 1
          list.push(gpu.kernel('matvec.' + format, code, bindings, count / rowsPerGroup))
        }
      }
    }
    function combined(mode, shape, buffers, channels, kvOnly = false) {
      if (mode === 'swiglu' && experiment.gate) {
        body.push(gateKernel(gpu, projectionLayout ?? gguf, width, channels, shape,
          collectives?.gate ? { ...experiment.gate, shuffle: true } : experiment.gate,
          [norm, ...buffers], partials, params))
        return
      }
      const policy = paths?.[mode === 'qkv' ? 'qkv' : 'ffn']
      const code = (projectionLayout ?? gguf).combined(width, mode, shape, experiment.half, kv,
        paths ? { ...precision, policy, products: policy ? 'all' : undefined } : precision,
        false, kvOnly ? { kvOnly } : collectives?.qkv && mode === 'qkv' ? { shuffle: true } : undefined)
      const run = gpu.kernel(kvOnly ? 'batch.kv' : 'batch.' + mode, code, [norm, ...buffers], channels / shape.channels)
      const larger = mode === 'qkv' && experiment.qkvTile
      const wide = larger && projectionKernel(gpu, projectionLayout ?? gguf, width, kv,
        larger, [norm, ...buffers], kvOnly, params)
      body.push((pass, length) => wide && length >= 64 ? wide(pass, length) : run(pass, Math.ceil(length / shape.rows)))
    }
    for (let i = 0; i < layers; i++) {
      if (precision?.policy) paths = gpu.productRange.paths[i]
      const prefix = 'blk.' + i + '.'
      const [keys, values] = cache[i]
      if (!fuse || i === 0) normalize(body, prefix + 'attn_norm')
      const finalLayer = finalStep && i === layers - 1
      if (qkv) {
        const projection = suffix => single(prefix + 'attn_' + suffix)
        combined('qkv', experiment.shapes.attn_q, [
          projection('q.weight'), q, projection('k.weight'), projection('v.weight'), k, v,
          projection('q.bias'), projection('k.bias'), projection('v.bias'),
        ], (finalLayer ? 0 : width) + 2 * kv, Boolean(finalLayer))
      } else {
        project(body, prefix + 'attn_q', norm, q, 'bias')
        project(body, prefix + 'attn_k', norm, k, 'bias')
        project(body, prefix + 'attn_v', norm, v, 'bias')
      }
      if (finalLayer) {
        // Skip the query channel range above, but publish every live K/V
        // at its absolute position before any query can observe the cache.
        const kvCode = wgsl.attentionKernels(config, false, storage.cache, 'kv')
        body.push(gpu.kernel('rope.kv', kvCode.rotate, [step, k, v, keys, values], config.kvHeads))
        body = last
        params = finalStep
        body.push(gpu.kernel('last.row', wgsl.lastRow, [step, x, norm], width / 256))
        const shape = { ...experiment.shapes.attn_q, rows: 1 }
        const code = (projectionLayout ?? gguf).panel(width, 'bias', shape, true, true, false,
          { lanes: shape.channels / 4 })
        body.push(gpu.kernel('batch.q', code,
          [norm, single(prefix + 'attn_q.weight'), q, single(prefix + 'attn_q.bias')], width / shape.channels))
        const qCode = wgsl.attentionKernels(config, false, false, 'q')
        body.push(gpu.kernel('rope.q', qCode.rotate, [params, q], heads))
      } else {
        const bindings = [step, q, k, v, keys, values]
        if (coefficients) bindings.push(coefficients)
        body.push(gpu.kernel(coefficients ? 'rope.lookup' : 'rope', rotation, bindings, heads))
      }
      body.push(bindAttention(gpu, [params, q, keys, values, attn], heads, kernel ?? { code: attention }, kernel?.alternate))
      project(body, prefix + 'attn_output', attn, x, 'add')
      normalize(body, prefix + 'ffn_norm')
      if (!batch && fused) body.push(fused[i])
      else {
        if (ffn) {
          combined(ffn, experiment.shapes.ffn_gate, [
            single(prefix + 'ffn_gate.weight'), gate, single(prefix + 'ffn_up.weight'), ...(up ? [up] : []),
          ], hidden)
        } else {
          project(body, prefix + 'ffn_gate', norm, gate)
          project(body, prefix + 'ffn_up', norm, up)
        }
        if (up) body.push(gpu.kernel('swiglu', wgsl.swiglu, [gate, up], hidden / 64))
      }
      const next = fuse && i + 1 < layers && {
        lanes: fuse, weight: single(`blk.${i + 1}.attn_norm.weight`), norm,
      }
      project(body, prefix + 'ffn_down', gate, x, 'add', undefined, next)
    }
    if (!batch) normalize(head, 'output_norm')
    function buildOutput(layout) {
      const runs = []
      project(runs, 'output', norm, logits, 'write', layout)
      return runs
    }
    return { x, body: allRows, last, finalStep, head, buildOutput }
  }
  // A failed precision graph first retries the original fused graph
  // (including its attention plan), then the existing fallback ladder.
  const original = request?.precision ? { ...request, precision: undefined } : request
  const separate = eligible && (request.qkv || request.ffn) ?
    { ...original, qkv: undefined, ffn: undefined } : undefined
  const experiment = combine ? request : separate
  const plan = request?.shapes ? experiment ?? normal : selectBatch(table.format, device.limits, config, request)
  let batch
  // The optional graph is all-or-nothing. Bind both consumers
  // of the same cache before forward() can submit a single token.
  let serial
  if (epilogue) {
    const halfWide = tiles && epilogue.cache
    const fallback = halfWide ? { ...epilogue, cache: false } : epilogue
    const control = gatePlan && !subgroups && !request.ropeTable &&
      request.attention === 'combined' && downPlan.parts > 1 && width % 256 === 0 &&
      (!epilogue.lanes || width % (4 * epilogue.lanes) === 0) &&
      supportsEpilogue(epilogue, device) && attentionPlan(request.attention, config, device.limits, fallback)
    if (control) {
      const start = performance.now()
      const capacities = large ? [base.capacity, plan.capacity] : [plan.capacity]
      // Keep the experiment inside the transaction. Retry the selected
      // graph at the same capacity before reducing the slab size.
      const attempts = capacities.map(capacity => ({ capacity }))
      if (prune || schedule.panel || gateSchedule.panel)
        attempts.unshift({ capacity: capacities[0], candidate: true })
      if (tiles) attempts.unshift({ capacity: capacities[0], candidate: true, wide: true })
      const refinements = tiles?.refine
      if (refinements) attempts.unshift({ capacity: capacities[0], candidate: true, wide: true, refine: refinements })
      // Only try half cache for the exact requested wide graph. Any
      // rejection retries with FP32 bindings throughout, including tails.
      if (halfWide) attempts.unshift({ ...attempts[0], halfCache: true })
      for (const { capacity, candidate, wide, refine, halfCache } of attempts) {
        const storage = halfCache ? epilogue : fallback
        const kernel = halfCache ? attentionPlan(request.attention, config, device.limits, storage) : control
        const down = downResources(candidate ? schedule : controlDown, downShape, hidden, width, capacity, device.limits)
        const gate = gateResources(candidate ? gateSchedule : controlGate, plan.shapes.ffn_gate, width, hidden, capacity, device.limits)
        if (!down || !gate || selectBatch(table.format, device.limits, config, { ...plan, capacity }).capacity !== capacity) {
          gpu.epilogueFallback = 'Insufficient slab limits'
          continue
        }
        let selected = kernel
        if (wide) {
          if (tiles.gate) gate.tile = ffnTile(tiles.gate, true, width, hidden, capacity, device.limits)
          if (tiles.down) down.tile = ffnTile(tiles.down, false, hidden, width, capacity, device.limits)
          const name = tiles.attention
          const group = Object.hasOwn(groupTiles, name) || Object.hasOwn(registerTiles, name)
          if (name) selected = (Object.hasOwn(kvTiles, name) || group) &&
            attentionPlan(name, { ...config, context }, device.limits, storage)
          if (!selected || !prune || (halfCache && !group) || !storage.output ||
              (tiles.gate && (!gate.tile || gate.parts !== 1 || !gate.fma || gate.panel || gate.order)) ||
              (tiles.down && (!down.tile || !down.fma || down.panel || down.order))) {
            gpu.epilogueFallback = 'Unsupported operator tiles'
            continue
          }
        }
        try {
          const choice = { ...plan, capacity, shapes: { ...plan.shapes, ffn_down: downShape }, down, gate, epilogue: storage }
          if (refine) {
            for (const [name, op] of [['gate', gate], ['down', down]]) {
              const pair = name === 'gate'
              if (refine[name]?.prefix) Object.assign(op, { prefix: true, capacity })
              if (refine[name]?.full) op.full = ffnTile(refine[name].full, pair,
                pair ? width : hidden, pair ? hidden : width, capacity, device.limits)
            }
            if (refine.qkv) choice.qkvTile = projectionTile(refine.qkv, width, kv, capacity, device.limits)
            if (refine.output) choice.outputTile = projectionTile(refine.output, width, 0, capacity, device.limits)
            if (!plan.qkv || !epilogue.lanes ||
                (refine.gate && (gate.tile?.rows !== 64 || (refine.gate.full && gate.full?.rows !== 128))) ||
                (refine.down && (down.tile?.rows !== 64 || (refine.down.full && down.full?.rows !== 128))) ||
                (refine.qkv && !choice.qkvTile) || (refine.output && !choice.outputTile)) {
              gpu.epilogueFallback = 'Unsupported refined tiles'
              continue
            }
          }
          if (candidate && prune && plan.qkv && epilogue.lanes) choice.prune = true
          const pair = await gpu.setupOptional('epilogue', allocate => {
            cache = makeCache(allocate, storage.cache)
            return {
              serial: graph(1, allocate, { storage }),
              batch: buildBatch(allocate, choice, selected === kernel ? kernel : { ...selected, short: kernel, minRows: 64 }),
            }
          })
          serial = pair.serial
          batch = pair.batch
          gpu.batchSetupMs = performance.now() - start
          break
        } catch (error) {
          if (!(error instanceof SetupError)) throw error
          gpu.check()
          gpu.epilogueFallback = error.message
        }
      }
    } else gpu.epilogueFallback = 'Unsupported epilogue'
  }
  if (!serial) {
    cache = makeCache(gpu.buffer.bind(gpu))
    serial = graph(1)
  }
  const { x, body, head, buildOutput } = serial
  const output = weights.get('output.weight')
  const lanes = options.prefillPlan?.q6Lanes ?? selectedLanes(gpu.info, output.n)
  head.push(...await (lanes && output.format === 'q6_k' ?
    q6Output(gpu, output, lanes, buildOutput) : outputKernels(gpu, output, buildOutput)))
  const embed = table.parts.map(({ buffer }) => gpu.kernel('embedding.' + table.format,
    table.layout ? table.layout.embedding(width) : wgsl.embedding(table.format, width),
    [step, buffer, x], width / 64))
  async function checkSetup() {
    const validation = await device.popErrorScope()
    const allocation = await device.popErrorScope()
    if (validation || allocation) throw Error('WebGPU setup failed: ' + (validation ?? allocation).message)
    gpu.check()
  }
  await checkSetup()

  const full = {
    copy: encoder => gpu.copyReadback(encoder, logits, staging),
    read: () => gpu.read(staging),
  }
  // The serial graph already requires 64 lanes, 2 KiB of workgroup
  // storage and bindings larger than any selection buffer.
  let selector
  async function greedy() {
    if (!selector) {
      try {
        selector = await gpu.setupOptional('greedy', allocate => greedyOutput(gpu, logits, allocate))
      } catch (error) {
        if (!(error instanceof SetupError)) throw error
        gpu.check()
        return undefined
      }
    }
    return selector
  }
  function predictOutput(pass, output) {
    for (const run of head) run(pass)
    output.encode?.(pass)
  }

  // Position zero starts a new sequence. Each step overwrites its cache
  // slot before attention and can only read the current sequence's prefix.
  async function forward(id, position, predict, output = full) {
    gpu.check()
    if (!Number.isInteger(position) || position < 0 || position >= context || !validToken(id))
      throw Error('Token or position out of range')
    const encoder = device.createCommandEncoder()
    device.queue.writeBuffer(step, 0, new Uint32Array([id % embeddingRows, position]))
    const pass = encoder.beginComputePass()
    embed[Math.floor(id / embeddingRows)](pass)
    for (const run of body) run(pass)
    if (predict) predictOutput(pass, output)
    pass.end()
    if (predict) output.copy(encoder)
    gpu.submit(encoder)
    if (predict) return output.read()
    if (position % 8 === 7) await device.queue.onSubmittedWorkDone()
  }

  function buildBatch(allocate, choice, kernel, lookup = false) {
    const { capacity, tile, shapes, half, reuse, qkv, ffn, precision, epilogue } = choice
    const coefficients = lookup && allocate('RoPE coefficients', context * headSize * 4)
    const initialize = lookup && gpu.kernel('rope.init', wgsl.ropeTable(config), [coefficients], context)
    const { x, body, last, finalStep } = graph(capacity, allocate, { tile, experiment: shapes && choice, kernel, coefficients, storage: epilogue })
    const ids = allocate('prompt', capacity * 4, null, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const gather = table.parts.map(({ buffer, first, count }) => gpu.kernel('gather.q4_0',
      (table.layout ?? gguf).gather(width, first, count), [ids, buffer, x], width / 64))
    return { x, body, last, finalStep, ids, gather, capacity, tile, initialize, details: {
      ...(finalStep && { prune: true }),
      ...(epilogue && { epilogue }),
      ...(choice.collectives && { subgroups: choice.collectives }),
      ...(choice.qkvTile && { qkvTile: choice.qkvTile }),
      ...(choice.outputTile && { outputTile: choice.outputTile }),
      ...(choice.gate && { gate: choice.gate }),
      ...(choice.down && { down: choice.down }),
      ...(lookup && { ropeTable: true }),
      ...(shapes && { shapes, half, reuse, ...(qkv && { qkv }), ...(ffn && { ffn }) }),
      ...(precision && { precision }),
      ...(kernel?.short && { attentionMinRows: kernel.minRows, shortAttention: kernel.short.name }),
      ...(kernel?.alternate && { subgroupLanes: kernel.alternate.lanes }),
      ...(kernel && { attention: kernel.name, attentionBytes: kernel.bytes, attentionRows: kernel.rows, headTile: kernel.span }),
    } }
  }
  async function setupBatch(choice, kernel, lookup) {
    const start = performance.now()
    const result = await gpu.setupBatch(allocate => buildBatch(allocate, choice, kernel, lookup))
    gpu.batchSetupMs = performance.now() - start
    return result
  }

  async function prefill(ids, signal, chunk = batch?.capacity ?? plan.capacity, output = full) {
    if (!Number.isInteger(chunk) || chunk < 1 || chunk > (large ? base.capacity : plan.capacity) ||
        !Number.isInteger(ids?.length) || ids.length < 1 || ids.length > context) throw Error('Invalid prefill length or chunk size')
    for (const id of ids) if (!validToken(id)) throw Error('Token out of range')
    if (signal?.aborted) return
    gpu.check()
    if (!batch) {
      gpu.batchFallback = request?.shapes && !combine ? 'Unsupported projection plan' :
        !options.prefillPlan && plan === baseline ? 'Insufficient limits or incompatible shape' : undefined
      // Keep the reference shader on projection fallback paths.
      const name = request?.shapes && !combine ? undefined : request?.attention
      const kernel = name && attentionPlan(name, { ...config, context }, device.limits)
      if (name && !kernel) gpu.batchFallback = 'Unsupported attention plan'
      // Opt-in experiment. Retry the identical projection plan with trig
      // before considering any of the existing projection fallbacks.
      if (request?.ropeTable) {
        if (!supportsRopeTable(device.limits, config, context)) gpu.ropeFallback = 'Unsupported RoPE table'
        else {
          try {
            batch = await setupBatch(plan, kernel, true)
          } catch (error) {
            if (!(error instanceof SetupError)) throw error
            gpu.check()
            gpu.ropeFallback = error.message
          }
        }
      }
      const control = plan.precision ? original : plan
      async function optional(choice) {
        try {
          return await setupBatch(choice, kernel)
        } catch (error) {
          if (!(error instanceof SetupError)) throw error
          gpu.check()
          gpu.batchFallback = error.message
        }
      }
      if (!batch && schedule) {
        if (downPlan) {
          const current = { ...plan, shapes: { ...plan.shapes, ffn_down: downShape }, down: downPlan }
          if (gatePlan) {
            const selected = { ...current, gate: gatePlan }
            // Retry the complete selected graph on a healthy setup failure.
            // No subgroup code is carried into any fallback.
            if (subgroups) {
              const lanes = subgroupWidth(gpu.info)
              if (device.features.has('subgroups') && lanes && kernel?.name === 'combined' && plan.qkv) {
                try {
                  const alternate = subgroups.attention && subgroupAttention(config, lanes)
                  const chosen = subgroups.adaptive ? { ...kernel, alternate } : alternate || kernel
                  batch = await setupBatch({ ...selected, collectives: subgroups }, chosen)
                } catch (error) {
                  if (!(error instanceof SetupError)) throw error
                  gpu.check()
                  gpu.subgroupFallback = error.message
                }
              } else gpu.subgroupFallback = 'Unsupported subgroups'
            }
            batch ??= await optional(selected)
          } else if (gateSchedule) gpu.batchFallback ??= 'Unsupported gate schedule'
          batch ??= await optional(current)
        } else gpu.batchFallback ??= 'Unsupported down schedule'
      }
      if (!batch && plan.precision) batch = await optional(plan)
      if (!batch && kernel) batch = await optional(control)
      try {
        batch ??= await setupBatch(control)
      } catch (error) {
        if (!(error instanceof SetupError) || (plan.tile === tileRows && plan.capacity === baseline.capacity)) throw error
        gpu.check()
        gpu.batchFallback = error.message
        if (separate && combine) {
          try { batch = await setupBatch(separate) }
          catch (retry) {
            if (!(retry instanceof SetupError)) throw retry
            gpu.check()
          }
        }
        batch ??= await setupBatch(experiment ? normal : baseline)
      }
    }
    chunk = Math.min(batch.capacity, chunk)
    gpu.batchPlan = { tile: batch.tile, capacity: batch.capacity, chunk, ...batch.details }
    const upload = new Uint32Array(batch.capacity)
    for (let start = 0; start < ids.length && !signal?.aborted; start += chunk) {
      const length = Math.min(chunk, ids.length - start)
      for (let i = 0; i < length; i++) upload[i] = ids[start + i]
      device.queue.writeBuffer(batch.ids, 0, upload, 0, length)
      device.queue.writeBuffer(step, 0, new Uint32Array([length, start]))
      const final = start + length === ids.length
      if (final && batch.finalStep)
        device.queue.writeBuffer(batch.finalStep, 0, new Uint32Array([1, ids.length - 1]))
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass(gpu.prefillPass?.())
      if (batch.initialize) batch.initialize(pass)
      for (const run of batch.gather) run(pass, length)
      const policy = batch.details.subgroups?.adaptive
      const enabled = policy && useSubgroup(policy, start, length)
      for (const run of batch.body) run(pass, length, enabled)
      if (final && batch.finalStep) for (const run of batch.last) run(pass, 1)
      pass.end()
      if (final) {
        encoder.copyBufferToBuffer(batch.x, batch.finalStep ? 0 : (length - 1) * x.size, x, 0, x.size)
        const predict = encoder.beginComputePass()
        predictOutput(predict, output)
        predict.end()
        output.copy(encoder)
      }
      gpu.submit(encoder)
      batch.initialize = undefined
      if (final) return output.read()
      await device.queue.onSubmittedWorkDone()
      gpu.check()
    }
  }
  return { forward, greedy, weightBytes, weightLayout: packing ? 'tile16x' + (32 * packing) : table.layout?.pack ? 'split' : 'gguf',
    prefill: plan ? prefill : undefined }
}

export const chunkRows = 64
const baseline = { tile: tileRows, capacity: 32 }
const selected = { tile: 16, capacity: chunkRows }

export function tileStorage(tile) {
  return tile === tileRows ? tile * 2048 : (32 + tile) * 32 * 4
}

export function selectBatch(format, limits, config = models.q4_0, requested) {
  const { width, kv, hidden, headSize } = config
  if (format !== 'q4_0' || !supportsCompute(limits, headSize)) return
  const { tile, capacity } = requested ?? selected
  if (![4, 8, 16, 32].includes(tile) || ![32, 64, 128, 256, 512].includes(capacity))
    throw Error('Invalid Q4 tile or capacity')
  const grid = limits.maxComputeWorkgroupsPerDimension
  const largest = Math.max(width, kv, hidden)
  const bytes = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)
  // Always retain enough headroom for the original batch graph. All
  // capacities are whole tiles, including the padded final projection.
  if (limits.maxComputeWorkgroupStorageSize < tileStorage(tileRows) ||
      largest / 8 > grid || bytes < baseline.capacity * largest * 4) return
  const blocked = [width, kv, hidden].every(n => n % 32 === 0) &&
    limits.maxComputeWorkgroupStorageSize >= tileStorage(tile)
  let rows = capacity
  while (rows > grid || rows * largest * 4 > bytes) rows /= 2
  // The tile alone regressed short prompts on the smaller models. Only
  // enable the measured combination automatically (docs/prefill.md).
  if (!requested && (!blocked || rows !== chunkRows)) return baseline
  return { tile: blocked ? tile : tileRows, capacity: rows }
}

export function supportsBatch(...args) {
  return Boolean(selectBatch(...args))
}
