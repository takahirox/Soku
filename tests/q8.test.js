import test from 'node:test'
import assert from 'node:assert/strict'
import { splitQ8 } from '../bench/q8/layout.js'

test('Q8 planes preserve every half encoding and signed byte across block pairs', () => {
  const scales = new Uint8Array(65536 * 2)
  const codes = new Uint8Array(65536 * 32)
  const source = new Uint8Array(65536 * 34 + 4).subarray(2, -2)
  for (let b = 0; b < 65536; b++) {
    source[b * 34] = scales[b * 2] = b & 255
    source[b * 34 + 1] = scales[b * 2 + 1] = b >> 8
    for (let i = 0; i < 32; i++)
      source[b * 34 + 2 + i] = codes[b * 32 + i] = (b * 17 + i * 13) & 255
  }
  const copy = source.slice()
  const scratch = new Uint8Array(source.length + 68).fill(99)
  const result = splitQ8(source, scratch)
  assert.deepEqual(result.subarray(0, codes.length), codes)
  assert.deepEqual(result.subarray(codes.length), scales)
  assert.deepEqual(source, copy)
  assert.equal(scratch[source.length], 99)
  assert.throws(() => splitQ8(source.subarray(34)), /block pairs/)
  assert.throws(() => splitQ8(source, new Uint8Array(68)), /staging/)
})
