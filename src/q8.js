import { SetupError } from './gpu.js'

// Original 34-byte blocks. Even blocks straddle words, odd codes are aligned.
const gguf = `
  let base = b * 17u / 2u;
  let scales = w[base];
  let i = base + word;
  var codes = w[i + 1u];
  if (b % 2u == 0u) { codes = (w[i] >> 16u) | (codes << 16u); }`

export function wordLayout(read = gguf, lanes = 8) {
  if (lanes !== 8 && lanes !== 16) throw Error('Expected 8 or 16 lanes per row')
  const unpack = `
@group(0) @binding(1) var<storage, read> w: array<u32>;
fn terms(b: u32, word: u32) -> vec4f {
  ${read}
  let values = bitcast<vec4i>(vec4u(codes) << vec4u(24, 16, 8, 0)) >> vec4u(24);
  return vec4f(values) * unpack2x16float(scales)[b % 2u];
}`
  return {
    rows: 64 / lanes, unpack,
    matvec: n => projection(n, unpack, lanes),
  }
}

// Accumulate columns 64 apart and combine offsets 32,16,8,4,2,1 as in
// sum64. Eight lanes add the two blocks locally, sixteen share the work.
function projection(n, unpack, lanes) {
  if (n % 64) throw Error('Expected pairs of Q8 blocks per row')
  return `
${unpack}
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> part: array<vec4f, 64>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u,
                                     @builtin(local_invocation_index) lane: u32) {
  let row = group.x * ${64 / lanes}u + lane / ${lanes}u;
  let word = lane % 8u;
  let block = lane % ${lanes}u / 8u;
  var lo = vec4f(0);
  ${lanes === 8 ? 'var hi = vec4f(0);' : ''}
  for (var b = block; b < ${n / 32}u; b += 2u) {
    let index = row * ${n / 32}u + b;
    lo += x[b * 8u + word] * terms(index, word);
    ${lanes === 8 ? 'hi += x[b * 8u + word + 8u] * terms(index + 1u, word);' : ''}
  }
  ${lanes === 8 ? 'part[lane] = lo + hi;' : `
  part[lane] = lo;
  workgroupBarrier();
  if (block == 0u) { part[lane] = lo + part[lane + 8u]; }`}
  workgroupBarrier();
  if (lane % ${lanes}u == 0u) {
    let a = part[lane] + part[lane + 4u];
    let b = part[lane + 1u] + part[lane + 5u];
    let c = part[lane + 2u] + part[lane + 6u];
    let d = part[lane + 3u] + part[lane + 7u];
    let v = (a + c) + (b + d);
    let pair = v.xy + v.zw;
    y[row] = pair.x + pair.y;
  }
}`
}

const word = wordLayout()

// Build all five bindings as a unit before submitting any work. Both
// kernels consume the same bytes, so fallback needs no second upload.
export async function outputKernels(gpu, tensor, build) {
  const { format, n, parts, layout } = tensor
  if (format !== 'q8_0' || layout !== undefined) return build(layout)
  if (gpu.info.fallback === false && n === 896 && parts.every(p => p.count % word.rows === 0)) {
    try {
      return await gpu.setupOptional('Q8 projection', () => build(word))
    } catch (error) {
      if (!(error instanceof SetupError)) throw error
      gpu.check()
    }
  }
  return build(null)
}
