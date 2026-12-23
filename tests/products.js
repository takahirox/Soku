// Independent simulation of four consecutive GGUF lanes. All arguments
// are already rounded to binary16. Accumulation never narrows.
export const narrow = x => Math.f16round(Math.min(65504, Math.max(-65504, x)))
const f = Math.fround
export function dot4(a, w, products) {
  const recover = products && a.some((v, i) => Math.abs(v) > 1 && Math.abs(w[i]) > 1)
  const p = a.map((v, i) => products && !recover ? Math.f16round(v * w[i]) : f(v * w[i]))
  return f(f(p[0] + p[1]) + f(p[2] + p[3]))
}

export function normalized(x, weights) {
  const partial = new Float32Array(64)
  for (let i = 0; i < x.length; i++) partial[i % 64] += f(x[i] * x[i])
  for (let stride = 32; stride; stride >>= 1)
    for (let i = 0; i < stride; i++) partial[i] += partial[i + stride]
  const factor = f(1 / Math.sqrt(f(f(partial[0] / x.length) + f(1e-6))))
  return x.map((v, i) => narrow(f(f(v * factor) * weights[i])))
}
