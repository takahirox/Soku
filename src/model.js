import { hashes } from './artifacts.js'
import { context, parseGGUF, validate } from './gguf.js'
import { connect } from './gpu.js'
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

export async function generate(model, { prompt, maxNewTokens = 64, temperature = 0, seed = 42 },
                               onToken, signal) {
  const start = performance.now()
  const { forward, tokens, gpu } = model
  if (!prompt?.trim()) throw Error('Enter a prompt')
  const promptIds = tokens.encode(prompt)
  if (!Number.isInteger(maxNewTokens) || maxNewTokens < 1 || promptIds.length + maxNewTokens > context)
    throw Error(`Prompt uses ${promptIds.length} tokens. Request at least 1 new token and stay within ${context} total.`)
  const sample = sampler(temperature, seed)
  const decoder = new TextDecoder()
  const ids = []
  let first, last, reason = 'length'
  let position = 0
  gpu.dispatches = {}
  for (const id of promptIds.slice(0, -1)) {
    if (signal?.aborted) break
    await forward(id, position++, false)
  }
  let input = promptIds.at(-1)
  while (ids.length < maxNewTokens && !signal?.aborted) {
    const logits = await forward(input, position++, true)
    if (signal?.aborted) break
    input = sample(logits)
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
    dispatches: gpu.dispatches,
  }
}

export class IntegrityError extends Error {}

export async function load(api, read, status = () => {}, { expectedVariant, onVerified } = {}) {
  const start = performance.now()
  status('Reading checkpoint')
  const bytes = await read()
  if (bytes.length < 24 || new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true) !== 0x46554747)
    throw new IntegrityError('Expected a GGUF model file')
  status('Verifying SHA-256')
  const digest = await crypto.subtle.digest('SHA-256', bytes)
  const sha256 = Array.from(new Uint8Array(digest), n => n.toString(16).padStart(2, '0')).join('')
  const variant = Object.keys(hashes).find(k => hashes[k] === sha256)
  if (expectedVariant && expectedVariant !== variant)
    throw new IntegrityError(`SHA-256 mismatch for the official ${expectedVariant.toUpperCase()} model.`)
  if (!variant) throw new IntegrityError('SHA-256 mismatch. Select the official Qwen2.5-0.5B-Instruct Q4_0 or FP16 GGUF.')
  await onVerified?.(bytes)
  status('Reading GGUF and tokenizer')
  const parsed = parseGGUF(bytes)
  validate(parsed, variant)
  const tokens = tokenizer(parsed.meta)
  status('Initializing WebGPU')
  const gpu = await connect(api)
  try {
    const { forward, weightBytes, weightLayout } = await prepare(gpu, parsed.tensors, status)
    const formats = {}
    for (const { format } of parsed.tensors.values()) formats[format] = (formats[format] ?? 0) + 1
    const info = {
      variant, sha256, formats, context, adapter: gpu.info, weightBytes, weightLayout,
      gpuBufferBytes: gpu.bytes, loadMs: performance.now() - start,
    }
    return { gpu, forward, tokens, info }
  } catch (error) {
    gpu.close()
    throw error
  }
}
