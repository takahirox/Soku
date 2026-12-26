// Keep the physical dispatch and groups.x (the output stride) unchanged.
// Linearize x first. Each K partition contains complete bands of token
// tiles, with a possibly shorter final band. Within a band vary tokens
// before channels. Nothing depends on which workgroup runs first.
export const orders = ['original', 'transpose', 'group2', 'group4']

export function remap(order, parts) {
  if (order === 'original') return 'let group = physical;'
  if (!orders.includes(order)) throw Error('Invalid tile ordering')
  const band = order === 'transpose' ? 'tiles' : order === 'group2' ? '2u' : '4u'
  return `
  let tiles = groups.y / ${parts}u;
  let sliceIndex = physical.y / tiles;
  let first = (physical.y % tiles) / ${band} * ${band};
  let height = min(${band}, tiles - first);
  let linear = (physical.y % tiles - first) * groups.x + physical.x;
  let group = vec3u(linear / height, (first + linear % height) * ${parts}u + sliceIndex, 0u);`
}
