import { test } from 'node:test'
import assert from 'node:assert/strict'
import { parseGGUF, validate } from '../src/gguf.js'
import { generate, load, sampler } from '../src/model.js'
import { chat, tokenizer } from '../src/tokenizer.js'
import { connect } from '../src/gpu.js'
import oracle from './oracle.json' with { type: 'json' }

function fixture({ alignment = 64, type = 2, width = 32, start = 0, duplicate = false } = {}) {
  const file = Buffer.alloc(1024)
  let offset = 0
  const u32 = n => { offset = file.writeUInt32LE(n, offset) }
  const u64 = n => { offset = file.writeBigUInt64LE(BigInt(n), offset) }
  function string(text) { u64(text.length); offset += file.write(text, offset) }
  u32(0x46554747)
  u32(3)
  u64(duplicate ? 2 : 1)
  u64(1)
  string('general.alignment')
  u32(4)
  u32(alignment)
  for (const name of duplicate ? ['a', 'b'] : ['a']) {
    string(name)
    u32(2)
    u64(width)
    u64(2)
    u32(type)
    u64(start)
  }
  file.fill(42, Math.ceil(offset / alignment) * alignment + start)
  return file
}

test('GGUF honors alignment, relative offsets and block size', () => {
  const model = parseGGUF(fixture({ start: 64 }))
  const tensor = model.tensors.get('a')
  assert.equal(tensor.length, 36)
  assert.equal(parseGGUF(fixture({ type: 14, width: 256 })).tensors.get('a').length, 420)
  assert.throws(() => parseGGUF(fixture({ type: 14, width: 128 })), /dimensions/)
  assert.equal(tensor.data[0], 42)
  assert.throws(() => validate(model, 'q4_0'), /general.architecture/)
})
test('GGUF rejects damaged directories, shapes and payloads', () => {
  for (const n of [0, 3, 8, 42, 99, 163]) assert.throws(() => parseGGUF(fixture().subarray(0, n)), /Truncated/)
  assert.throws(() => parseGGUF(Buffer.alloc(10)), /GGUF v3/)
  assert.throws(() => parseGGUF(fixture({ alignment: 48 })), /alignment/)
  assert.throws(() => parseGGUF(fixture({ start: 4 })), /alignment/)
  assert.throws(() => parseGGUF(fixture({ width: 33 })), /dimensions/)
  assert.throws(() => parseGGUF(fixture({ type: 99 })), /type 99/)
  assert.throws(() => parseGGUF(fixture({ duplicate: true })), /Overlapping/)
  const file = fixture()
  file.writeBigUInt64LE(2n ** 60n, 8)
  assert.throws(() => parseGGUF(file), /Oversized/)
})
test('rejects unverified bytes before inference and explains missing WebGPU', async () => {
  await assert.rejects(load(null, () => fixture()), /SHA-256 mismatch/)
  await assert.rejects(connect(undefined), /No WebGPU adapter/)
})
test('single-turn template matches the independent English and Japanese fixtures', () => {
  for (const item of [oracle.q4_0, oracle.japanese]) assert.equal(chat(item.prompt), item.formatted)
})
test('tokenizer preserves adjacent control and user-defined literals but ignores unused entries', () => {
  const normal = Array.from({ length: 94 }, (_, i) => String.fromCharCode(i + 33))
  normal.push('Ġ', 'Ċ') // GPT-2 space and newline
  const tokens = [...normal, '<|box_start|>', '<tool_call>', '</tool_call>', '[PAD]']
  const types = [...normal.map(() => 1), 3, 4, 4, 5]
  const { encode } = tokenizer({
    'tokenizer.chat_template': chat(''), 'tokenizer.ggml.tokens': tokens,
    'tokenizer.ggml.token_type': types, 'tokenizer.ggml.merges': [],
  })
  const ids = encode('a<|box_start|><tool_call></tool_call>[PAD]b')
  assert.deepEqual(ids.filter(id => types[id] !== 1).map(id => tokens[id]),
    ['<|box_start|>', '<tool_call>', '</tool_call>'])
})
test('sampling is repeatable, greedy at zero and rejects non-finite logits', () => {
  const sequence = seed => {
    const sample = sampler(0.9, seed)
    return Array.from({ length: 32 }, () => sample(Float32Array.of(0, 0.1, -0.2)))
  }
  assert.deepEqual(sequence(42), sequence(42))
  assert.notDeepEqual(sequence(42), sequence(43))
  assert.equal(sampler(0, 0)([2,3,3]), 1)
  assert.throws(() => sampler(0, 0)([4,NaN]), /Non-finite/)
  assert.throws(() => sampler(-1, 0), /Temperature/)
  assert.throws(() => sampler(1, -1), /seed/)
})
test('generation rejects over-budget prompts before submitting a command', async () => {
  const model = { tokens: { encode: () => Array(497) } }
  await assert.rejects(generate(model, { prompt: 'test', maxNewTokens: 16 }), /512 total/)
})
