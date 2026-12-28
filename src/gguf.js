// GGUF v3, little endian. Block lengths include scales and high bits.
export const formats = {
  0: ['f32', 1, 4],
  1: ['f16', 1, 2],
  2: ['q4_0', 32, 18],
  8: ['q8_0', 32, 34],
  14: ['q6_k', 256, 210],
}

export function parseGGUF(bytes, file) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  let offset = 0
  function take(n) {
    if (!Number.isSafeInteger(n) || n < 0 || n > bytes.length - offset)
      throw Error(`Truncated GGUF or invalid length at byte ${offset}`)
    offset += n
    return offset - n
  }
  const u32 = () => view.getUint32(take(4), true)
  function u64() {
    const n = Number(view.getBigUint64(take(8), true))
    if (!Number.isSafeInteger(n)) throw Error('Oversized GGUF length or offset')
    return n
  }
  const decoder = new TextDecoder('utf-8', { fatal: true })
  function string() {
    const start = take(u64())
    return decoder.decode(bytes.subarray(start, offset))
  }
  function value(type) {
    switch (type) {
      case 0: return view.getUint8(take(1))
      case 1: return view.getInt8(take(1))
      case 2: return view.getUint16(take(2), true)
      case 3: return view.getInt16(take(2), true)
      case 4: return u32()
      case 5: return view.getInt32(take(4), true)
      case 6: return view.getFloat32(take(4), true)
      case 7: return Boolean(view.getUint8(take(1)))
      case 8: return string()
      case 9: {
        const item = u32(), count = u64()
        if (item === 9 || count > 1_000_000) throw Error('Unsupported GGUF array')
        return Array.from({ length: count }, () => value(item))
      }
      case 10: return u64()
      case 11: return Number(view.getBigInt64(take(8), true))
      case 12: return view.getFloat64(take(8), true)
      default: throw Error('Unsupported GGUF metadata type ' + type)
    }
  }
  if (u32() !== 0x46554747 || u32() !== 3) throw Error('Expected GGUF v3')
  const nt = u64(), nm = u64()
  if (!nt || nt > 4096 || nm > 4096) throw Error('Invalid GGUF directory size')
  const meta = Object.create(null)
  for (let i = 0; i < nm; i++) {
    const key = string()
    if (key in meta) throw Error('Duplicate GGUF key ' + key)
    meta[key] = value(u32())
  }
  const alignment = meta['general.alignment'] ?? 32
  if (!Number.isInteger(alignment) || alignment < 8 || alignment > 4096 || (alignment & (alignment - 1)))
    throw Error('Unsupported GGUF alignment')
  const tensors = new Map()
  for (let i = 0; i < nt; i++) {
    const name = string(), rank = u32()
    if (tensors.has(name) || rank < 1 || rank > 2) throw Error('Invalid tensor entry ' + name)
    const shape = Array.from({ length: rank }, u64)
    const type = u32(), start = u64()
    if (!formats[type]) throw Error(`Unsupported tensor type ${type} for ${name}`)
    const [format, block, size] = formats[type]
    const length = shape[0] / block * size * (shape[1] ?? 1)
    if (shape.includes(0) || shape[0] % block || start % alignment || !Number.isSafeInteger(length))
      throw Error('Invalid dimensions or alignment for ' + name)
    tensors.set(name, { name, shape, format, start, length })
  }
  const base = Math.ceil(offset / alignment) * alignment
  let end = base
  for (const tensor of [...tensors.values()].sort((a,b) => a.start - b.start)) {
    const start = base + tensor.start
    if (start < end) throw Error('Overlapping tensor ' + tensor.name)
    end = start + tensor.length
    if (!Number.isSafeInteger(end) || end > (file?.size ?? bytes.length)) throw Error('Truncated tensor ' + tensor.name)
    if (file) tensor.read = async (from, to) => {
      const data = new Uint8Array(await file.slice(start + from, start + to).arrayBuffer())
      if (data.length !== to - from) throw Error('Truncated tensor ' + tensor.name)
      return data
    }
    else tensor.data = bytes.subarray(start, end)
  }
  return { meta, tensors }
}

export const context = 512
export const vocab = 151936

function shape(layers, width, hidden, heads, output, kvHeads = 2) {
  const headSize = width / heads
  return Object.freeze({ layers, width, hidden, heads, headSize, kvHeads, kv: kvHeads * headSize, output,
    ...(kvHeads > 2 && { vocab: 152064, trainedContext: 131072 }) })
}
export const models = Object.freeze({
  '7b': shape(28, 3584, 18944, 28, 'q6_k', 4),
  '14b': shape(48, 5120, 13824, 40, 'q6_k', 8),
  q4_0: shape(24, 896, 4864, 14, 'q8_0'),
  fp16: shape(24, 896, 4864, 14, 'f16'),
  '1.5b': shape(28, 1536, 8960, 12, 'q6_k'),
  '3b': shape(36, 2048, 11008, 16, 'q6_k'),
})
// The original operator and layout benchmarks target the default model.
export const { width, hidden, kv, layers } = models.q4_0

export function vocabulary(config) {
  return config.vocab ?? vocab
}

export function validate({ meta, tensors }, variant) {
  if (!Object.hasOwn(models, variant)) throw Error('Unknown checkpoint variant')
  const config = models[variant]
  const { width, hidden, kv, layers, heads, kvHeads, output } = config
  const vocab = vocabulary(config)
  const required = {
    'general.architecture': 'qwen2',
    'qwen2.block_count': layers,
    'qwen2.embedding_length': width,
    'qwen2.feed_forward_length': hidden,
    'qwen2.attention.head_count': heads,
    'qwen2.attention.head_count_kv': kvHeads,
    'qwen2.rope.freq_base': 1000000,
    'qwen2.attention.layer_norm_rms_epsilon': Math.fround(1e-6),
    'qwen2.context_length': variant === 'fp16' ? 8192 : config.trainedContext ?? 32768,
    'general.file_type': variant === 'fp16' ? 1 : 2,
    'tokenizer.ggml.model': 'gpt2',
    'tokenizer.ggml.pre': 'qwen2',
    'tokenizer.ggml.eos_token_id': 151645,
  }
  for (const [key, expected] of Object.entries(required))
    if (meta[key] !== expected) throw Error(`Unsupported ${key}, expected ${expected}`)
  if (meta['tokenizer.ggml.tokens']?.length !== vocab || meta['tokenizer.ggml.token_type']?.length !== vocab ||
      meta['tokenizer.ggml.merges']?.length !== 151387)
    throw Error('Missing or invalid Qwen vocabulary')
  let count = 0
  function expect(name, shape, format = 'f32') {
    const tensor = tensors.get(name)
    if (tensor?.format !== format || String(tensor.shape) !== String(shape))
      throw Error(`Expected ${name} [${shape}] ${format}`)
    count++
  }
  const matrix = variant === 'fp16' ? 'f16' : 'q4_0'
  expect('token_embd.weight', [width, vocab], matrix)
  expect('output_norm.weight', [width])
  expect('output.weight', [width, vocab], output)
  for (let i = 0; i < layers; i++) {
    const prefix = 'blk.' + i + '.'
    for (const norm of ['attn_norm', 'ffn_norm']) expect(prefix + norm + '.weight', [width])
    for (const proj of ['attn_q', 'attn_k', 'attn_v', 'attn_output']) {
      const n = proj === 'attn_k' || proj === 'attn_v' ? kv : width
      expect(prefix + proj + '.weight', [width, n], matrix)
      if (proj !== 'attn_output') expect(prefix + proj + '.bias', [n])
    }
    for (const proj of ['ffn_gate', 'ffn_up']) expect(prefix + proj + '.weight', [width, hidden], matrix)
    expect(prefix + 'ffn_down.weight', [hidden, width], matrix)
  }
  if (count !== tensors.size) throw Error('Unexpected tensor in checkpoint')
  return config
}
