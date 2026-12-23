import { geometry, projections, tuned } from '../../src/panels.js'
import { models } from '../../src/gguf.js'
import { variantFor } from '../../src/artifacts.js'

export const candidates = {
  base: geometry(), pair: geometry(16, 32, 64), narrow: geometry(16, 16, 64),
  deep: geometry(16, 16, 128), wide: geometry(16, 64, 32),
  square: geometry(32, 32, 32), large: geometry(32, 32, 64),
  across: geometry(16, 32, 64, true),
}

export const A = { tile: 16, capacity: 64 }
export function plan(half, choices = {}, reuse = false) {
  const shapes = Object.fromEntries(projections.map(name => [name, candidates[choices[name] ?? 'base']]))
  return { ...A, shapes, half, reuse }
}

// Hold geometry fixed across C and D to isolate the effect of precision.
export function finalists(size) {
  const { width } = models[variantFor(size)]
  return { A, B: plan(true), C: tuned(width, false), D: tuned(width), R: plan(true, {}, true) }
}
