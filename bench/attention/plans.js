import { models } from '../../src/gguf.js'
import { variantFor } from '../../src/artifacts.js'
import { tuned } from '../../src/panels.js'

// Freeze #35's production projections, varying only attention.
export function attentionArms(size, production = false) {
  const A = tuned(models[variantFor(size)].width)
  return production ? { A, P: null } : {
    A, S: { ...A, attention: 'shared' }, B: { ...A, attention: 'blocked' },
    C: { ...A, attention: 'combined' },
  }
}
