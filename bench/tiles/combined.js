import { models } from '../../src/gguf.js'
import { tuned } from '../../src/panels.js'

export function combinations(variant, half = true) {
  const A = tuned(models[variant].width, half)
  const B = { ...A, qkv: true }
  const C = { ...A, ffn: 'swiglu' }
  const J = { ...A, ffn: 'joint' }
  return { A, B, C, D: { ...C, qkv: true }, J }
}
