import test from 'node:test'
import assert from 'node:assert/strict'
import { fixture } from './q6.js'
import { q6Layout, q6Output, selectedLanes } from '../src/q6.js'
import { SetupError } from '../src/gpu.js'
import { bindAttention, useSubgroup } from '../src/attention.js'
import { thresholds, headArms } from '../bench/tiles/head.js'

test('Q6_K word access, signed scales and exact column coverage across both block alignments', () => {
  for (const n of [1536, 2048]) {
    const { bytes, input, weights, dots } = fixture(n, 16)
    const words = new Uint32Array(bytes.buffer)
    const scales = new Float16Array(bytes.buffer)
    for (const lanes of [8, 16, 32]) {
      assert.equal(q6Layout(lanes).rows * lanes, 64)
      const visited = new Uint8Array(weights.length)
      for (let row = 0; row < dots.length; row++) {
        let sum = 0
        for (let lane = 0; lane < lanes; lane++) for (let i = lane; i < n / 16; i += lanes) {
          const b = row * n / 256 + (i >> 4), base = b * 105
          const h = (i >> 3) % 2, j = i % 8
          function word(offset) {
            const k = (base >> 1) + offset
            assert.ok(k + b % 2 < words.length)
            return b % 2 ? (words[k] >>> 16) | (words[k + 1] << 16) : words[k]
          }
          const hi = word(32 + i % 16)
          for (let p = 0; p < 4; p++) {
            const lo = word(h * 16 + j + p % 2 * 8)
            const scale = (word(48 + h * 2 + (p >> 1)) << (24 - p % 2 * 16 - (j >> 2) * 8)) >> 24
            for (let c = 0; c < 4; c++) {
              const k = (i >> 3) * 128 + j * 4 + p * 32 + c
              const q = (lo >>> (8 * c + (p >> 1) * 4) & 15) | ((hi >>> (8 * c + p * 2) & 3) << 4)
              const value = scales[base + 104] * scale * (q - 32)
              assert.ok(value === weights[row * n + k])
              visited[row * n + k]++
              sum += value * input[k]
            }
          }
        }
        assert.equal(sum, dots[row])
      }
      assert.ok(visited.every(x => x === 1))
    }
  }
})

test('all Q6_K shards roll back on failure and a lost device propagates', async () => {
  const tensor = { n: 2048, parts: [{ count: 32768 }, { count: 20864 }] }
  const gpu = { setupOptional: async () => { throw new SetupError('injected') }, check() {} }
  assert.equal(await q6Output(gpu, tensor, 16, x => x), null)
  assert.equal(gpu.q6Fallback, 'injected')
  await assert.rejects(q6Output({ pipelines: new Map(), setupOptional: async (_, build) => build() },
    tensor, 16, () => []), /Missing Q6_K pipeline/)
  gpu.check = () => { throw Error('lost') }
  await assert.rejects(q6Output(gpu, tensor, 16, x => x), /lost/)
  assert.throws(() => q6Layout(4))
  assert.throws(() => q6Layout(16).matvec(896))
})

test('each slab selects one attention grid including both sides of every crossover', () => {
  const gpu = { kernel: (label, code, args, x) => (_, y) => [code, x, y] }
  const run = bindAttention(gpu, [], 16, { code: 'A', rows: 4 }, { code: 'S', rows: 1 })
  for (const t of thresholds) for (const min of [1, 16, 32]) {
    const { A, B, C, D, P } = headArms('3', 'final', 16, t, min)
    assert.equal(A.q6Lanes, 0)
    assert.deepEqual(P, A)
    assert.deepEqual(D, { ...C, ...B })
    for (let start = 0; start < 512; start += 64) for (let rows = 1; rows <= 64; rows++) {
      const enabled = useSubgroup(C.subgroups.adaptive, start, rows)
      assert.deepEqual(run(null, rows, enabled), rows >= min && start >= t - rows ?
        ['S', 16, rows] : ['A', 16, Math.ceil(rows / 4)])
    }
  }
})

test('only measured hardware head widths use packed words by default', () => {
  for (const fallback of [true, false, undefined]) {
    assert.equal(selectedLanes({ fallback }, 896), 0)
    assert.equal(selectedLanes({ fallback }, 1536), fallback === false ? 8 : 0)
    assert.equal(selectedLanes({ fallback }, 2048), fallback === false ? 16 : 0)
  }
  assert.equal(headArms('3', 'production').P, null)
})
