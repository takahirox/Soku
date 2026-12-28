import { slabPlan } from './slabs.js'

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

// Control and repeat are independently loaded production graphs.
export function wideArms(size) {
  if (size !== '3') return { A: null, P: null }
  const arm = tiles => ({ ...slabPlan(128), prune: true, tiles })
  const ffn = { gate: gateTiles64.balanced, down: downTiles.tall }
  const attention = 'pair32'
  return { A: null, P: null, B: arm(ffn), C: arm({ attention }), D: arm({ ...ffn, attention }) }
}
