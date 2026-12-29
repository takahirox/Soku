import { refineArms } from './refine.js'
import { slabPlan } from './slabs.js'
import { subgroupBase } from './subgroups.js'

function tile(rows, channels, depth, lanes) {
  return { rows, channels, depth, lanes }
}

export const gateTiles64 = {
  narrow: tile(64, 16, 32, 64),
  deep: tile(64, 32, 64, 128),
  compact: tile(64, 32, 32, 64),
  balanced: tile(64, 32, 32, 128),
  wide: tile(64, 64, 32, 256),
}

export const downTiles = {
  narrow: tile(32, 16, 64, 64),
  compact: tile(32, 32, 64, 64),
  balanced: tile(32, 32, 64, 128),
  tall: tile(64, 32, 64, 128),
  shallow: tile(64, 32, 32, 128),
  wide: tile(64, 64, 64, 256),
  parallel: tile(64, 32, 64, 256),
}

// Freeze the two pre-adoption controls. Production verifies the actual
// unforced D against these independent loads.
export function wideArms(size, mode) {
  if (size !== '3') return { A: null, P: null }
  const arm = tiles => ({ ...slabPlan(128), prune: true, tiles })
  const ffn = { gate: gateTiles64.balanced, down: downTiles.tall }
  const attention = 'pair32'
  const base = { ...slabPlan(128), prune: true }
  if (mode === 'production') return { A: base, P: base, D: null }
  return { A: base, P: base, B: arm(ffn), C: arm({ attention }), D: arm({ ...ffn, attention }) }
}

// Slab, panel and epilogue studies also load production via a null arm.
// Explicit arms carry their own historical plans.
export function expectedSlabPlan(size, arms) {
  return size === '3' && Object.values(arms).includes(null) ?
    refineArms(size, wideArms(size).D).C : subgroupBase(size)
}
