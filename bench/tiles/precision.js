import { attentionArms } from '../attention/plans.js'

// Freeze the pre-#42 plan, including #41, for the unforced P comparison.
export function precisionArms(size, mode = 'final') {
  const prior = attentionArms(size)
  const A = size === '3' ? prior.C : prior.A
  const arm = precision => ({ ...A, precision })
  const direct = { norm: true, gate: true }
  if (mode === 'production') return { A, P: null }
  const stores = { A, N: arm({ norm: true }), G: arm({ gate: true }) }
  if (mode === 'stores') return { ...stores, B: arm(direct) }
  if (mode === 'screen') return {
    ...stores,
    Q: arm({ products: 'qkv' }), F: arm({ products: 'ffn' }), L: arm({ products: 'down' }),
  }
  return { A, B: arm(direct), C: arm({ products: 'all' }), D: arm({ ...direct, products: 'all' }) }
}

// Match the production graph selected by #40, #41 and #44.
export function selectedPlan(size) {
  const { A, B } = precisionArms(size)
  return size === '3' ? B : A
}
