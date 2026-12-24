// A Q4_0 code is in [-8, 7]. Scaling a finite binary16 by eight is
// exact (including subnormals) up to overflow. No rounding of a smaller
// code magnitude can exceed this representable upper bound.
export function weightBound(bytes) {
  if (!bytes.length || bytes.length % 18) throw Error('Incomplete Q4 blocks')
  const words = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2)
  let peak = 0
  for (let i = 0; i < words.length; i += 9) peak = Math.max(peak, words[i] & 0x7fff)
  const bound = 8 * new DataView(Uint16Array.of(peak).buffer).getFloat16(0, true)
  if (!(bound <= 65504)) throw Error('Unbounded half weight expansion')
  return bound
}

export const policies = ['guarded', 'packed', 'guarded-direct', 'direct', 'short', 'reduce']

// Half inputs are clamped by the producer or panel load. For short
// dots, reserve more than four successive roundings (even at 1 ulp).
export function chooseProduct(policy, weight) {
  if (policy === 'short') return weight <= 0.24 ? policy : weight <= 15 ? 'checked-short' : false
  if (policy === 'direct' || policy === 'packed') return weight <= 1 ? policy : false
  return policy
}

export function analyzeProducts(tensors, layers, policy) {
  const start = performance.now()
  const bounds = [], paths = []
  for (let i = 0; i < layers; i++) {
    const bound = name => weightBound(tensors.get('blk.' + i + '.' + name + '.weight').data)
    const layer = {
      qkv: Math.max(bound('attn_q'), bound('attn_k'), bound('attn_v')),
      ffn: Math.max(bound('ffn_gate'), bound('ffn_up')),
      down: bound('ffn_down'),
    }
    bounds.push(layer)
    paths.push(Object.fromEntries(Object.entries(layer).map(([key, value]) => [key, chooseProduct(policy, value)])))
  }
  return { policy, bounds, paths, ms: performance.now() - start }
}

// Keep the original guarded expression available to #42 callers.
export function halfDot(policy) {
  if (policy === true) policy = 'guarded'
  if (policy !== 'checked-short' && !policies.includes(policy)) throw Error('Unknown arithmetic policy')
  const guard = policy === 'checked-short' ? `
  if (any(abs(a) > vec4h(1024))) {
    return dot(vec4f(a), vec4f(w));
  }` : policy.startsWith('guarded') ? `
  if (any((abs(a) > vec4h(1)) & (abs(w) > vec4h(1)))) {
    return dot(vec4f(a), vec4f(w));
  }` : ''
  const product = policy === 'reduce' ? 'let p = vec4f(a) * vec4f(w);' :
    policy.endsWith('direct') ? 'let p = vec4f(a * w);' : `let bits = bitcast<vec2u>(a * w);
  let p = vec4f(unpack2x16float(bits.x), unpack2x16float(bits.y));`
  return `
fn halfDot(a: vec4h, w: vec4h) -> f32 {${guard}
  ${policy.endsWith('short') ? 'return f32(dot(a, w));' : `${product}
  return (p.x + p.y) + (p.z + p.w);`}
}`
}
