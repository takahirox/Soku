import test from 'node:test'
import assert from 'node:assert/strict'
import { splitQ4, selectQ4, split } from '../src/q4.js'

test('Q4 planes preserve independent code bytes and every half bit pattern', () => {
  const codes = new Uint8Array(65536 * 16)
  const scales = new Uint8Array(65536 * 2)
  const source = new Uint8Array(65536 * 18 + 4).subarray(2, -2)
  for (let b = 0; b < 65536; b++) {
    scales[b * 2] = b & 255
    scales[b * 2 + 1] = b >> 8
    source.set(scales.subarray(b * 2, b * 2 + 2), b * 18)
    for (let j = 0; j < 16; j++)
      source[b * 18 + 2 + j] = codes[b * 16 + j] = (j * 17 + b * 11) & 255
  }
  const copy = source.slice()
  const scratch = new Uint8Array(source.length + 36).fill(99)
  const result = splitQ4(source, scratch)
  assert.deepEqual(result.subarray(0, codes.length), codes)
  assert.deepEqual(result.subarray(codes.length), scales)
  assert.equal(scratch[source.length], 99)
  assert.deepEqual(source, copy)
  assert.throws(() => splitQ4(source.subarray(18)), /block pairs/)
  assert.throws(() => splitQ4(source, new Uint8Array(36)), /staging/)
})

test('only measured hardware signatures use split Q4', () => {
  const apple = { vendor: 'apple', architecture: 'metal-3', fallback: false, device: '' }
  assert.equal(selectQ4(apple), split)
  assert.equal(selectQ4({ ...apple, device: 'apple-m4-max' }), split)
  for (const other of [{ vendor: 'other' }, { architecture: '' }, { fallback: true },
    { device: 'apple-m2' }, { device: undefined }, { fallback: undefined }])
    assert.equal(selectQ4({ ...apple, ...other }), null)
})
