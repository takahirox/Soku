import { halfDot, policies } from '../src/products.js'
import { dot4 } from './products.js'

// Read operands from storage so even single-dot probes are runtime operations.
export async function probe(gpu) {
  const cases = [
    [[65504, 1, 1, 1], [0.75, 0.75, 0.75, 0.75]],
    [[1 + 2 ** -10, 0, 0, 0], [0.75, 0, 0, 0]],
    [[2 ** -14, 0, 0, 0], [2 ** -11, 0, 0, 0]],
    [[8, 2 ** -9, 2 ** -9, 2 ** -9], [1, 1, 1, 1]],
    [[65504, -65504, 65504, -65504], [0.21875, -0.21875, 0.21875, -0.21875]],
  ]
  const results = cases.map(([a, w]) => {
    const h = Math.f16round
    const p = a.map((x, i) => h(x * w[i]))
    if (a.reduce((sum, x, i) => sum + Math.abs(x * w[i]), 0) > 61440) throw Error('Unsafe short probe')
    // A fused multiply-add can bypass product rounding on individual
    // lanes. Enumerate those outcomes without assuming a compiler strategy.
    const mixed = new Set()
    for (let mask = 0; mask < 16; mask++) {
      const terms = p.map((v, i) => mask & (1 << i) ? v : a[i] * w[i])
      mixed.add(dot4(terms, [1, 1, 1, 1], false))
    }
    return { a, w, possibleDirect: [...mixed], full: dot4(a, w, false), packed: dot4(a, w, true),
      halfTree: h(h(p[0] + p[1]) + h(p[2] + p[3])), observed: {} }
  })
  const data = new Float16Array(cases.flat(2))
  const inputs = gpu.buffer('probe', data.byteLength, new Uint8Array(data.buffer))
  const out = gpu.buffer('result', cases.length * 4)
  const stage = gpu.staging(out.size)
  for (const policy of [...policies, 'checked-short']) {
    const code = `enable f16;
${halfDot(policy)}
@group(0) @binding(0) var<storage, read> x: array<vec4h>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
  y[id.x] = halfDot(x[2u * id.x], x[2u * id.x + 1u]);
}`
    const run = gpu.kernel('dot', code, [inputs, out], cases.length)
    const encoder = gpu.device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    run(pass)
    pass.end()
    gpu.copyReadback(encoder, out, stage)
    gpu.submit(encoder)
    const values = await gpu.read(stage)
    for (const [i, value] of values.entries()) {
      const { full, packed, observed } = results[i]
      observed[policy] = value
      const ok = policy.endsWith('short') ? Math.abs(value - full) <= 0.004 * Math.abs(full) + 2 ** -23 :
        policy.endsWith('direct') ? results[i].possibleDirect.includes(value) : value === (policy === 'reduce' ? full : packed)
      if (!ok) throw Error([policy, i, value, full, packed].join(' '))
    }
  }
  return results
}
