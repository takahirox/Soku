import { IntegrityError, readFiles } from './shards.js'
export { IntegrityError }
import { hashes, checkpoints } from './artifacts.js'
import { context, models, parseGGUF, validate } from './gguf.js'
import { BatchSetupError, connect } from './gpu.js'
import { geometry, tuned } from './panels.js'
import { prepare } from './qwen.js'
import { tokenizer } from './tokenizer.js'

export function sampler(temperature, seed) {
  if (!Number.isFinite(temperature) || temperature < 0) throw Error('Temperature must be nonnegative')
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw Error('Expected a 32-bit unsigned seed')
  return logits => {
    let best = 0
    for (let i = 0; i < logits.length; i++) {
      if (!Number.isFinite(logits[i])) throw Error('Non-finite logit at index ' + i)
      if (logits[i] > logits[best]) best = i
    }
    if (!temperature) return best
    const max = logits[best]
    let sum = 0
    for (let i = 0; i < logits.length; i++) {
      logits[i] = Math.exp((logits[i] - max) / temperature)
      sum += logits[i]
    }
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    let target = seed / 4294967296 * sum
    for (let i = 0; i < logits.length; i++) if ((target -= logits[i]) < 0) return i
    return best
  }
}

export async function generate(model, { prompt, maxNewTokens = 64, temperature = 0, seed = 42,
                                        prefill = 'auto', chunkSize, selection = 'gpu' },
                               onToken, signal) {
  const start = performance.now()
  const { forward, tokens, gpu } = model
  if (!prompt?.trim()) throw Error('Enter a prompt')
  const context = model.info?.context ?? 512
  const promptIds = tokens.encode(prompt)
  const tokenizationMs = performance.now() - start
  if (!['auto', 'serial', 'batch'].includes(prefill)) throw Error('Invalid prefill mode')
  if (!Number.isInteger(maxNewTokens) || maxNewTokens < 1 || promptIds.length + maxNewTokens > context)
    throw Error(`Prompt uses ${promptIds.length} tokens. Request at least 1 new token and stay within ${context} total.`)
  const sample = sampler(temperature, seed)
  if (!['cpu', 'gpu'].includes(selection)) throw Error('Invalid selection mode')
  const output = !temperature && selection === 'gpu' && !signal?.aborted ? await model.greedy?.() : undefined
  const decoder = new TextDecoder()
  const ids = []
  let first, last, reason = 'length'
  // Both Q4 layouts expose prefill on capable devices. From 16 IDs
  // batching improved both first ID and total time (docs/prefill.md).
  let batch = model.prefill && (prefill === 'batch' || (prefill === 'auto' && promptIds.length >= 16))
  gpu.dispatches = {}
  gpu.submissions = 0
  const prefillStart = performance.now()
  let position = 0, prediction, prefillFallback
  if (batch) {
    try {
      prediction = await model.prefill(promptIds, signal, chunkSize, output)
      position = promptIds.length
    } catch (error) {
      if (prefill !== 'auto' || !(error instanceof BatchSetupError)) throw error
      gpu.check()
      prefillFallback = error.message
      batch = false
    }
  }
  if (!batch) {
    for (const id of promptIds) {
      if (signal?.aborted) break
      prediction = await forward(id, position, position + 1 === promptIds.length, output)
      position++
    }
  }
  const prefillMs = performance.now() - prefillStart
  const prefillSubmissions = gpu.submissions
  const prefillDispatches = Object.values(gpu.dispatches).reduce((a, b) => a + b, 0)
  let input
  while (ids.length < maxNewTokens && !signal?.aborted) {
    if (ids.length) prediction = await forward(input, position++, true, output)
    if (signal?.aborted) break
    input = output ? prediction : sample(prediction)
    if (tokens.eos.has(input)) { reason = 'eos'; break }
    ids.push(input)
    last = performance.now()
    first ??= last
    onToken(decoder.decode(tokens.decode(input), { stream: true }), input, ids.length)
  }
  const tail = decoder.decode()
  if (tail) onToken(tail, null, ids.length)
  return {
    ...model.info, promptIds, promptTokens: promptIds.length, ids, generated: ids.length,
    reason: signal?.aborted ? 'stopped' : reason, ttftMs: first == null ? null : first - start,
    decodeTokensPerSecond: last > first ? (ids.length - 1) * 1000 / (last - first) : null,
    dispatches: gpu.dispatches, submissions: gpu.submissions, gpuBufferBytes: gpu.bytes,
    prefill: batch ? 'batch' : 'serial', prefillFallback,
    batchPlan: batch ? gpu.batchPlan : undefined, batchFallback: batch ? gpu.batchFallback : undefined,
    epilogueFallback: batch ? gpu.epilogueFallback : undefined,
    tokenizationMs, prefillMs, prefillDispatches, prefillSubmissions,
  }
}

export function panelPlan({ width, kvHeads }) {
  return { ...tuned(width), qkv: true, ffn: 'swiglu', ...(kvHeads > 2 && { attention: 'combined' }) }
}

// The device and matrix checks in prepare() govern the entire optional
// graph. Keep unqualified shapes on their measured control schedule.
export function widePlan(config, attention = 'pair32') {
  return {
    ...panelPlan(config),
    capacity: 128, prune: true, attention: 'combined', precision: { norm: true, gate: true },
    tiles: {
      gate: { rows: 64, channels: 32, depth: 32, lanes: 128 },
      down: { rows: 64, channels: 32, depth: 64, lanes: 128 },
      attention,
      refine: {
        qkv: { rows: 32, channels: 32, depth: 64, lanes: 128, fma: true },
        output: { rows: 32, channels: 32, depth: 64, lanes: 128, fma: true },
      },
    },
    gate: { fma: true, tail: 'adaptive' },
    epilogue: { lanes: 128, output: true },
    down: { shape: geometry(16, 32, 64), parts: 8, fma: true },
  }
}

export function defaultPrefillPlan(variant) {
  if (variant === 'fp16') return
  const config = models[variant]
  if (config.headSize === 128) {
    const group = config.heads / config.kvHeads
    if (group === 8) return widePlan(config)
    if (group === 7) return widePlan(config, 'group16')
    if (group === 5) return widePlan(config, 'group8')
  }
  return panelPlan(config)
}

export function capacityFor(variant, requested = checkpoints[variant]?.context ?? context) {
  if (!Number.isInteger(requested) || requested < 512 || requested > 8192)
    throw Error('Context capacity must be an integer from 512 to 8192 tokens')
  return requested
}

export async function load(api, read, status = () => {}, { expectedVariant, onVerified, prefillPlan, context: requested, signal, invalid } = {}) {
  const start = performance.now()
  status('Reading checkpoint')
  if (requested !== undefined) capacityFor(expectedVariant, requested)
  const bytes = await read()
  signal?.throwIfAborted()
  let variant, sha256, parsed, verifyMs
  if (Array.isArray(bytes)) {
    ({ variant, sha256, parsed, verifyMs } = await readFiles(bytes, status, signal, invalid))
  } else {
    const verify = performance.now()
    if (bytes.length < 24 || new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true) !== 0x46554747)
      throw new IntegrityError('Expected a GGUF model file')
    status('Verifying SHA-256')
    const digest = await crypto.subtle.digest('SHA-256', bytes)
    sha256 = Array.from(new Uint8Array(digest), n => n.toString(16).padStart(2, '0')).join('')
    variant = Object.keys(hashes).find(k => hashes[k] === sha256)
    if (expectedVariant && expectedVariant !== variant)
      throw new IntegrityError(`SHA-256 mismatch for the official ${expectedVariant.toUpperCase()} model.`)
    if (!variant) throw new IntegrityError('SHA-256 mismatch. Select a supported official Qwen2.5-Instruct GGUF.')
    await onVerified?.(bytes)
    status('Reading GGUF and tokenizer')
    parsed = parseGGUF(bytes)
    verifyMs = [performance.now() - verify]
  }
  if (expectedVariant && expectedVariant !== variant) throw new IntegrityError('Wrong checkpoint')
  const context = capacityFor(variant, requested)
  const config = validate(parsed, variant)
  const tokens = tokenizer(parsed.meta, context)
  status('Initializing WebGPU')
  prefillPlan ||= defaultPrefillPlan(variant)
  const half = variant !== 'fp16' && prefillPlan?.shapes && prefillPlan.half
  signal?.throwIfAborted()
  const gpu = await connect(api, half, variant === '3b' && Boolean(prefillPlan?.subgroups))
  try {
    const setup = performance.now()
    const { forward, prefill, greedy, weightBytes, weightLayout } = await prepare(gpu, parsed.tensors, status, { config, prefillPlan, context, signal })
    signal?.throwIfAborted()
    const formats = {}
    for (const { format } of parsed.tensors.values()) formats[format] = (formats[format] ?? 0) + 1
    const info = {
      variant, sha256, config, formats, context, adapter: gpu.info, weightBytes, weightLayout,
      verifyMs, upload: gpu.upload, setupMs: performance.now() - setup,
      gpuBufferBytes: gpu.bytes, loadMs: performance.now() - start,
    }
    return { gpu, forward, prefill, greedy, tokens, info }
  } catch (error) {
    gpu.close()
    throw error
  }
}
