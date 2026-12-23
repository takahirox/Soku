import { attentionArms } from '../attention/plans.js'

// Freeze the pre-#42 plan, including #41, for the unforced P comparison.
export function precisionArms(size, mode = 'final') {
  const prior = attentionArms(size)
  const A = size === '3' ? prior.C : prior.A
  const arm = precision => ({ ...A, precision })
  const direct = { norm: true, gate: true }
  if (mode === 'production') return { A, P: null }
  if (mode === 'screen') return {
    A, N: arm({ norm: true }), G: arm({ gate: true }),
    Q: arm({ products: 'qkv' }), F: arm({ products: 'ffn' }), L: arm({ products: 'down' }),
  }
  return { A, B: arm(direct), C: arm({ products: 'all' }), D: arm({ ...direct, products: 'all' }) }
}
