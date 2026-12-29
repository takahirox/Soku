import { ffnPrefix, useTile } from '../../src/tiles.js'

function shape(rows, channels, depth, lanes) {
  return { rows, channels, depth, lanes }
}

export const fullTiles = {
  narrow: shape(128, 16, 32, 128),
  balanced: shape(128, 32, 32, 128),
  parallel: shape(128, 32, 32, 256),
  wide: shape(128, 64, 32, 256),
}

const projections = {
  base: shape(16, 16, 64, 64),
  narrow: shape(32, 16, 64, 64),
  square: shape(32, 32, 64, 128),
  shallow: shape(64, 32, 32, 128),
  tall: shape(64, 32, 64, 128),
  wide: shape(64, 64, 64, 256),
}
export const projectionTiles = Object.fromEntries(Object.entries(projections).flatMap(([name, tile]) =>
  [false, true].map(fma => [name + (fma ? 'Fma' : ''), { ...tile, fma }])))

export function downWork(rows, n, m, plan, shape) {
  const prefix = ffnPrefix(plan, rows)
  const tile = useTile(plan.full, rows) ? plan.full : plan.tile
  const tiles = []
  if (prefix) tiles.push({ ...tile, offset: 0, groups: prefix / tile.rows })
  if (prefix < rows) tiles.push({ ...shape, offset: prefix, groups: Math.ceil((rows - prefix) / shape.rows) })
  const sum = fn => tiles.reduce((total, t) => total + fn(t), 0)
  return { tiles, groups: [...tiles.map(t => [m / t.channels, t.groups * 8]), [1, rows]],
    logicalBytes: { weights: sum(t => t.groups) * n * m / 32 * 18,
      inputs: sum(t => t.groups * t.rows * n * 2 * m / t.channels),
      partialWrite: sum(t => t.groups * t.rows) * m * 32, partialRead: rows * m * 32 } }
}

// Separate the full-slab down candidate from projection arithmetic.
// Freeze A and P on the pre-#69 graph. Production compares a fresh
// unforced C with two independent loads of that graph.
export function refineArms(size, base, mode) {
  if (size !== '3') return { A: null, P: null }
  const controls = { A: base, P: base }
  if (mode === 'production') return { ...controls, C: null }
  const arm = refine => ({ ...base, tiles: { ...base.tiles, refine } })
  const ffn = { down: { full: fullTiles.balanced } }
  const projections = { qkv: projectionTiles.squareFma, output: projectionTiles.squareFma }
  const arms = { ...controls, B: arm(ffn), C: arm(projections), D: arm({ ...ffn, ...projections }) }
  if (mode === 'verify') {
    arms.prefix = arm({ gate: { prefix: true }, down: { prefix: true } })
    arms.all = arm({ gate: { prefix: true, full: fullTiles.parallel },
      down: { prefix: true, ...ffn.down }, ...projections })
  }
  return arms
}

export function matchesRefinements(plan, expected = {}) {
  function matches(tile, actual) {
    return Boolean(tile) === Boolean(actual) && Object.entries(tile ?? {}).every(([k, v]) => actual[k] === v)
  }
  return ['gate', 'down'].every(op => Boolean(plan[op]?.prefix) === Boolean(expected[op]?.prefix) &&
    matches(expected[op]?.full, plan[op]?.full)) &&
    matches(expected.qkv, plan.qkvTile) && matches(expected.output, plan.outputTile)
}
