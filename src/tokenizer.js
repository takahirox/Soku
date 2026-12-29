// GPT-2 reversible byte alphabet and Qwen2 pre-tokenization.
const alphabet = []
let next = 256
for (let i = 0; i < 256; i++) {
  const visible = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174
  alphabet.push(String.fromCodePoint(visible ? i : next++))
}
const bytes = new Map(alphabet.map((c, i) => [c, i]))
const pieces = /'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu
const encoder = new TextEncoder()
const system = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'

export function chat(prompt) {
  return `<|im_start|>system\n${system}<|im_end|>\n<|im_start|>user\n${prompt}<|im_end|>\n<|im_start|>assistant\n`
}

// Keep the live symbols linked at their original byte positions. A merge
// changes only the two neighboring pairs, so even a single long word takes
// O(n log n) heap work instead of a full scan and splice per merge.
function merge(symbols, ranks) {
  const n = symbols.length
  const prev = new Int32Array(n)
  const next = new Int32Array(n)
  const heap = []
  function enqueue(i) {
    if (i < 0 || next[i] === n) return
    const rank = ranks.get(symbols[i] + ' ' + symbols[next[i]])
    if (rank === undefined) return
    // Rank first, then leftmost position. The maximum key for Qwen2
    // (151387 ranks and at most 1 MiB per piece) is an exact JS integer.
    const key = rank * n + i
    let child = heap.length
    while (child > 0) {
      const parent = (child - 1) >> 1
      if (heap[parent] <= key) break
      heap[child] = heap[parent]
      child = parent
    }
    heap[child] = key
  }
  function pop() {
    const key = heap[0]
    const last = heap.pop()
    if (!heap.length) return key
    let parent = 0
    while (2 * parent + 1 < heap.length) {
      let child = 2 * parent + 1
      if (child + 1 < heap.length && heap[child + 1] < heap[child]) child++
      if (last <= heap[child]) break
      heap[parent] = heap[child]
      parent = child
    }
    heap[parent] = last
    return key
  }

  for (let i = 0; i < n; i++) {
    prev[i] = i - 1
    next[i] = i + 1
    enqueue(i)
  }
  while (heap.length) {
    const key = pop()
    const i = key % n
    const j = next[i]
    // Each rank identifies one pair. Discard candidates invalidated by
    // either neighbor merging since this candidate was queued.
    if (!symbols[i] || j === n || ranks.get(symbols[i] + ' ' + symbols[j]) !== Math.floor(key / n)) continue
    symbols[i] += symbols[j]
    symbols[j] = ''
    next[i] = next[j]
    if (next[i] < n) prev[next[i]] = i
    enqueue(prev[i])
    enqueue(i)
  }
}

export function tokenizer(meta, capacity = 512) {
  if (!meta['tokenizer.chat_template']?.includes(system)) throw Error('Unsupported chat template')
  const tokens = meta['tokenizer.ggml.tokens']
  const types = meta['tokenizer.ggml.token_type']
  const index = new Map(tokens.map((token, i) => [token, i]))
  const ranks = new Map(meta['tokenizer.ggml.merges'].map((pair, i) => [pair, i]))
  // GGUF control (3) and user-defined (4) tokens match literally before BPE.
  const added = new Set(tokens.filter((_, id) => types[id] === 3 || types[id] === 4))
  const literals = [...added].map(token => token.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  const delimiters = new RegExp('(' + literals.join('|') + ')', 'u')
  function encode(prompt) {
    const ids = []
    if (encoder.encode(prompt).length > capacity * 128) throw Error(`Prompt too long for ${capacity}-token context`)
    for (const part of chat(prompt).split(delimiters)) {
      if (added.has(part)) {
        ids.push(index.get(part))
        continue
      }
      for (const [piece] of part.matchAll(pieces)) {
        const symbols = Array.from(encoder.encode(piece), byte => alphabet[byte])
        if (symbols.length > 1) merge(symbols, ranks)
        for (const symbol of symbols) {
          if (!symbol) continue
          if (!index.has(symbol)) throw Error('Unknown BPE token')
          ids.push(index.get(symbol))
        }
      }
    }
    return ids
  }
  return {
    encode,
    eos: new Set([meta['tokenizer.ggml.eos_token_id'], index.get('<|endoftext|>')]),
    decode: id => Uint8Array.from(tokens[id], c => bytes.get(c)),
  }
}
