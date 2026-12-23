import { models, parseGGUF } from '../src/gguf.js'

// Sample the first output channel directly from each original GGUF matrix.
export function weights(bytes, variant) {
  const { tensors } = parseGGUF(bytes)
  const result = {}
  for (const name of ['ffn_gate', 'ffn_up', 'ffn_down']) {
    const { data, shape } = tensors.get('blk.' + (models[variant].layers - 1) + '.' + name + '.weight')
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength)
    result[name] = Array.from({ length: shape[0] }, (_, i) => {
      const offset = Math.floor(i / 32) * 18
      const byte = view.getUint8(offset + 2 + i % 16)
      return Math.f16round(((i % 32 < 16 ? byte & 15 : byte >> 4) - 8) * view.getFloat16(offset, true))
    })
  }
  return result
}

// After the last chunk, the shared slabs still hold the final FFN inputs.
export function capture(gpu, weights) {
  const kernel = gpu.kernel.bind(gpu)
  const inputs = {}
  gpu.kernel = (label, code, bindings, groups) => {
    if (label === 'batch.swiglu') {
      inputs.ffn_gate = inputs.ffn_up = bindings[0]
      inputs.ffn_down = bindings[2]
    }
    return kernel(label, code, bindings, groups)
  }
  return async rows => {
    const result = {}
    for (const [name, buffer] of Object.entries(inputs)) {
      const stage = gpu.staging(buffer.size)
      const encoder = gpu.device.createCommandEncoder()
      gpu.copyReadback(encoder, buffer, stage)
      gpu.submit(encoder)
      const values = await gpu.read(stage)
      stage.destroy()
      const w = weights[name], count = w.length * rows
      let peak = 0, maxError = 0, rounded = 0, underflow = 0, overflow = 0, recovered = 0
      for (let i = 0; i < count; i += 4) {
        const a = values.slice(i, i + 4).map(v => Math.f16round(Math.min(65504, Math.max(-65504, v))))
        const recover = a.some((v, j) => Math.abs(v) > 1 && Math.abs(w[(i + j) % w.length]) > 1)
        if (recover) recovered += 4
        for (const [j, v] of a.entries()) {
          const full = v * w[(i + j) % w.length]
          const half = Math.f16round(full)
          if (!Number.isFinite(full)) throw Error('Invalid product sample')
          if (!Number.isFinite(half)) overflow++
          if (half === 0 && full !== 0) underflow++
          if (half !== full) rounded++
          peak = Math.max(peak, Math.abs(full))
          if (!recover) maxError = Math.max(maxError, Math.abs(full - half))
        }
      }
      result[name] = { count, peak, rounded, underflow, overflow, recovered, maxError }
    }
    if (Object.keys(result).length !== 3) throw Error('Missing products')
    return result
  }
}
