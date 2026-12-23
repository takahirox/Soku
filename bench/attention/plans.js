import { variantFor } from '../../src/artifacts.js'
import { combinations } from '../tiles/combined.js'

// Hold #40's fused projection plan fixed while varying attention.
export function attentionArms(size, production = false) {
  const { D: A } = combinations(variantFor(size))
  return production ? { A, P: null } : {
    A, S: { ...A, attention: 'shared' }, B: { ...A, attention: 'blocked' },
    C: { ...A, attention: 'combined' },
  }
}
