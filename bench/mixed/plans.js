import { geometry, projections } from '../../src/panels.js'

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
  const choices = { attn_q: 'narrow', attn_k: 'narrow', attn_v: 'narrow', ffn_down: 'narrow' }
  if (size !== '0.5') Object.assign(choices, {
    attn_output: 'narrow', ffn_gate: 'square', ffn_up: 'square', ffn_down: size === '1.5' ? 'deep' : 'narrow',
  })
  return { A, B: plan(true), C: plan(false, choices), D: plan(true, choices), R: plan(true, {}, true) }
}
