// A multi-suite run can reuse the exact FP32 vectors from its first
// 3B expansion. The caller pins all seven files together. Still verify
// the GGUF, run direct llama.cpp and check prefixes in every suite.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'

const names = ['expanded', 'kv', ...Array.from({ length: 5 }, (_, i) => 'extra-' + i)]

export async function expandedFixture(expected) {
  const hash = createHash('sha256')
  const vectors = new Map()
  for (const name of names) {
    const bytes = await readFile('artifacts/3b-' + name + '.f32')
    assert.ok(bytes.length && bytes.length % 4 === 0)
    hash.update(name).update(String(bytes.length)).update(bytes)
    vectors.set('/' + name, new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4))
  }
  const digest = hash.digest('hex')
  if (import.meta.main) return console.log(digest)
  assert.equal(digest, expected, 'Changed FP32 reference')
  return route => {
    const values = vectors.get(route)
    const vocab = 151936
    assert.equal(values.length % vocab, 0)
    return Array.from({ length: values.length / vocab }, (_, step) => {
      const row = values.subarray(step * vocab, (step + 1) * vocab)
      let winner = 0
      for (let i = 1; i < vocab; i++) if (row[i] > row[winner]) winner = i
      return [winner]
    })
  }
}

if (import.meta.main) await expandedFixture()
