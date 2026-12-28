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
        // Merge the lowest-ranked adjacent pair, preferring its leftmost occurrence.
        while (symbols.length > 1) {
          let best = Infinity, position = -1
          for (let i = 0; i + 1 < symbols.length; i++) {
            const rank = ranks.get(symbols[i] + ' ' + symbols[i + 1])
            if (rank < best) { best = rank; position = i }
          }
          if (position < 0) break
          symbols.splice(position, 2, symbols[position] + symbols[position + 1])
        }
        for (const symbol of symbols) {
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
