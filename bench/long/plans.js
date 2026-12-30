import { panelPlan, widePlan, defaultPrefillPlan } from '../../src/model.js'
import { registerTiles } from '../../src/attention.js'
import { models } from '../../src/gguf.js'
import { projectionTiles } from '../tiles/refine.js'

// Freeze the main controls independently of any later adoption.
export function plans(variant) {
  const config = models[variant]
  if (variant === '3b') return { main: widePlan(config), current: defaultPrefillPlan(variant) }
  if (!['7b', '14b'].includes(variant)) throw Error('Expected a long-context checkpoint')
  const main = panelPlan(config)
  const { prune, tiles, gate, down, epilogue, precision } = widePlan(config)
  const half = { ...main, precision }
  const split = { ...half, down: { ...down, fma: false } }
  const fma = { ...half, down, gate }
  const fused = { ...fma, epilogue }
  const last = { ...fused, prune }
  const ffn = { ...last, tiles: { gate: tiles.gate, down: tiles.down } }
  const wide = { ...ffn, tiles: { ...ffn.tiles, refine: tiles.refine } }
  const tuned = { ...wide, capacity: 128 }
  const withAttention = attention => ({ ...tuned, tiles: { ...tuned.tiles, attention } })
  const control = withAttention(variant === '7b' ? 'group16' : 'group8')
  const cache = plan => ({ ...plan, epilogue: { ...plan.epilogue, cache: true } })
  const experiments = { control, cache: cache(control) }
  for (const name of Object.keys(registerTiles)) {
    if (name !== 'reg32') experiments[name] = withAttention(name)
    experiments[name + 'half'] = cache(withAttention(name))
  }
  const projection = tile => ({ ...ffn, tiles: { ...ffn.tiles, refine: { qkv: tile, output: tile } } })
  return {
    ...experiments, main, chunk128: { ...main, capacity: 128 }, chunk256: { ...main, capacity: 256 },
    half, unsplit: { ...split, down: { ...split.down, parts: 1 } }, split,
    dot: { ...split, gate: { ...gate, fma: false } }, fma, fused, last, ffn,
    square: projection(projectionTiles.square), tall: projection(projectionTiles.tallFma),
    wide, tuned, tuned256: { ...wide, capacity: 256 },
    split4: { ...tuned, down: { ...down, parts: 4 } },
    pair: { ...main, attention: 'pair32' }, group8: { ...main, attention: 'group8' },
    group16: { ...main, attention: 'group16' }, paired: withAttention('pair32'),
    shared8: withAttention('group8'), shared16: withAttention('group16'),
  }
}

export function schedule(names) {
  if (!names.length || new Set(names).size !== names.length) throw Error('Expected distinct arms')
  return [names, [...names].reverse(), [...names.slice(1), names[0]]]
}
