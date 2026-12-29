import { remap } from './ordering.js'
import { halfDot } from './products.js'

// A shard contains whole pairs of 32-weight blocks. Keep the codes first
// and copy the scale bits verbatim, including signed zero and NaN payloads.
export function splitQ4(bytes, destination = new Uint8Array(bytes.length)) {
  if (!bytes.length || bytes.length % 36 || destination.length < bytes.length)
    throw Error('Expected Q4 block pairs and sufficient staging space')
  const src = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2)
  const dst = new Uint16Array(destination.buffer, destination.byteOffset, src.length)
  const blocks = src.length / 9
  for (let b = 0; b < blocks; b++) {
    dst[blocks * 8 + b] = src[b * 9]
    for (let j = 0; j < 8; j++) dst[b * 8 + j] = src[b * 9 + 1 + j]
  }
  return destination.subarray(0, bytes.length)
}

// Each lane expands one aligned word (four columns and their +16 partners).
export const tileRows = 4

export function wordLayout(read, pack, scaleIndex = 'b') {
  const weights = (name, binding, fn, half = false) => `
@group(0) @binding(${binding}) var<storage, read> ${name}: array<u32>;
fn ${fn}(b: u32, word: u32) -> Terms {
  ${read(name)}
  let scale = unpack2x16float(scales)[${scaleIndex} % 2u];
  let bytes = vec4u(codes) >> vec4u(0, 8, 16, 24);
  ${half ? `let s = f16(scale);
  return Terms(vec4h(vec4i(bytes & vec4u(15)) - 8) * s,
               vec4h(vec4i((bytes >> vec4u(4)) & vec4u(15)) - 8) * s);` :
  `return Terms((vec4f(bytes & vec4u(15)) - 8.0) * scale,
               (vec4f((bytes >> vec4u(4)) & vec4u(15)) - 8.0) * scale);`}
}`
  const unpack = `struct Terms { lo: vec4f, hi: vec4f }${weights('w', 1, 'terms')}`
  return {
    pack,
    fused: n => projection(n, 'swiglu', unpack + weights('up', 3, 'upTerms'), 1),
    embedding: n => embedding(n, unpack),
    matvec: (n, mode) => projection(n, mode, unpack, 1),
    matmul: (n, mode, rows = tileRows) => rows === tileRows ?
      projection(n, mode, unpack, rows) : blocked(n, mode, unpack, rows),
    panel: (n, mode, shape, half, packedInput, products, schedule) => blocked(n, mode, half ?
      `enable f16;\nstruct Terms { lo: vec4h, hi: vec4h }${weights('w', 1, 'terms', true)}` : unpack,
      shape.rows, shape.channels, shape.depth, shape.interleave, half, packedInput, { products, schedule }),
    // Keep each original shard bound so decode and prefill use the same bytes.
    combined(n, mode, shape, half, kv, precision = {}, fma = false, schedule) {
      const type = half ? 'vec4h' : 'vec4f'
      const header = (half ? 'enable f16;\n' : '') + `struct Terms { lo: ${type}, hi: ${type} }`
      const read = mode === 'qkv' ?
        weights('qw', 1, 'query', half) + weights('kw', 3, 'key', half) + weights('vw', 4, 'value', half) + `
fn terms(b: u32, word: u32) -> Terms {
  if (b < ${n * n / 32}u) { return query(b, word); }
  if (b < ${(n + kv) * n / 32}u) { return key(b - ${n * n / 32}u, word); }
  return value(b - ${(n + kv) * n / 32}u, word);
}` : weights('w', 1, 'terms', half) + weights('up', 3, 'upTerms', half)
      return blocked(n, mode, header + read, shape.rows, shape.channels, shape.depth,
        shape.interleave, half, precision.norm, {
          schedule: schedule ?? (fma ? { fma } : undefined), kv, narrow: mode === 'swiglu' && precision.gate,
          products: precision.products === 'all' || precision.products === (mode === 'qkv' ? 'qkv' : 'ffn') ?
            precision.policy ?? true : false,
        })
    },
    gather: (n, first, count) => gather(n, first, count, unpack),
  }
}

export const split = wordLayout(w => `
  let codes = ${w}[b * 4u + word];
  let scales = ${w}[arrayLength(&${w}) / 9u * 8u + b / 2u];`, splitQ4)

// Same lanes and arithmetic as split, reconstructing words from GGUF.
export const gguf = wordLayout(w => `
  let base = b * 9u / 2u;
  let scales = ${w}[base];
  let i = base + word;
  var codes = ${w}[i + 1u];
  if (b % 2u == 0u) { codes = (${w}[i] >> 16u) | (codes << 16u); }`)

// Chrome reports an empty device string. Dawn identifies the chip. Keep
// unknown architectures, fallback adapters and other named GPUs on GGUF.
export function selectQ4({ vendor, architecture, fallback, device }) {
  return vendor === 'apple' && architecture === 'metal-3' && fallback === false &&
    (device === '' || device === 'apple-m4-max') ? split : null
}

function embedding(n, unpack) {
  return `
${unpack}
@group(0) @binding(0) var<uniform> step: vec2u;
@group(0) @binding(2) var<storage, read_write> x: array<vec4f>;
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let b = id.x / 4u;
  let word = id.x % 4u;
  let t = terms(step.x * ${n / 32}u + b, word);
  x[b * 8u + word] = t.lo;
  x[b * 8u + word + 4u] = t.hi;
}`
}

// Each shard writes only the positions whose IDs it owns.
function gather(n, first, count, unpack) {
  return `
${unpack}
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> x: array<vec4f>;
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = ids[id.y] - ${first}u;
  if (row >= ${count}u) { return; }
  let b = id.x / 4u;
  let word = id.x % 4u;
  let t = terms(row * ${n / 32}u + b, word);
  let dst = id.y * ${n / 4}u + b * 8u + word;
  x[dst] = t.lo;
  x[dst + 4u] = t.hi;
}`
}

// Eight lanes per row, eight rows per workgroup. Each component still sums
// columns 64 apart. Reduce offsets 32, 16, 8, 4, 2, 1 as in sum64.
// Unroll the token tile to keep independent accumulators in registers.
// A single terms() fetch and unpack feeds every token in this tile.
function projection(n, mode, unpack, rows) {
  // For SwiGLU the two slots correspond to weights, not token rows.
  // Share the input loads and both barriers, with the same reduction tree.
  const fused = mode === 'swiglu'
  const slots = fused ? 2 : rows
  const each = fn => Array.from({ length: slots }, (_, i) => fn(i)).join('\n')
  return `
${unpack}
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
${mode === 'bias' ? '@group(0) @binding(3) var<storage, read> bias: array<f32>;' : ''}
var<workgroup> low: array<vec4f, ${64 * slots}>;
var<workgroup> high: array<vec4f, ${64 * slots}>;
@compute @workgroup_size(64) fn main(@builtin(num_workgroups) groups: vec3u,
                                      @builtin(workgroup_id) group: vec3u,
                                      @builtin(local_invocation_index) lane: u32) {
  let row = group.x * 8u + lane / 8u;
  let block = lane % 8u / 4u;
  let word = lane % 4u;
  let token = group.y * ${rows}u;
  ${each(i => `
  var lo${i} = vec4f(0);
  var hi${i} = vec4f(0);`)}
  for (var b = block; b < ${n / 32}u; b += 2u) {
    let t = terms(row * ${n / 32}u + b, word);
    ${fused ? `
    let u = upTerms(row * ${n / 32}u + b, word);
    let src = b * 8u + word;
    let a = x[src];
    let c = x[src + 4u];
    lo0 += a * t.lo;
    hi0 += c * t.hi;
    lo1 += a * u.lo;
    hi1 += c * u.hi;` : each(i => `
    let src${i} = (token + ${i}u) * ${n / 4}u + b * 8u + word;
    lo${i} += x[src${i}] * t.lo;
    hi${i} += x[src${i} + 4u] * t.hi;`)}
  }
  ${each(i => `
  let offset${i} = lane + ${64 * i}u;
  low[offset${i}] = lo${i};
  high[offset${i}] = hi${i};`)}
  workgroupBarrier();
  if (block == 0u) {
    ${each(i => `
    low[offset${i}] = (lo${i} + low[offset${i} + 4u]) + (hi${i} + high[offset${i} + 4u]);`)}
  }
  workgroupBarrier();
  if (lane % 8u == 0u) {
    ${fused ? 'var dots: vec2f;' : ''}
    ${each(i => `{
      let j = offset${i};
      let v = (low[j] + low[j + 2u]) + (low[j + 1u] + low[j + 3u]);
      let pair = v.xy + v.zw;
      let dot = pair.x + pair.y;
      ${fused ? `dots[${i}] = dot;` : `let dst = (token + ${i}u) * (groups.x * 8u) + row;
      y[dst] ${mode === 'add' ? '+=' : '='} dot ${mode === 'bias' ? '+ bias[row]' : ''};`}
    }`)}
    ${fused ? 'y[row] = dots.x / (1.0 + exp(-dots.x)) * dots.y;' : ''}
  }
}`
}

// Advance by complete Q4 blocks. Consecutive lanes either read consecutive
// packed words across a panel or the same word from consecutive channels.
// Preserve the K reduction order even when staging several blocks together.
function blocked(n, mode, unpack, rows, channels = 32, depth = 32, interleave = false, half = false, packed = false,
    { kv, narrow, products, schedule } = {}) {
  if (!half && (packed || products || narrow)) throw Error('Mixed panels require shader-f16')
  const ordered = schedule?.order && schedule.order !== 'original'
  const { parts = 1, lanes = 64, fma, unroll = 1, panels, guarded, mask, offset } = schedule ?? {}
  const kvOnly = schedule?.kvOnly
  const shuffle = schedule?.shuffle
  const pair = mode === 'joint' || mode === 'swiglu'
  const grouped = mode === 'qkv'
  const inputs = ['a', 'c', 'd', 'e']
  const product = products ? 'halfDot' : 'dot'
  const dot = (i, prefix) => `vec4f(${inputs.map(v => `${product}(v${i}, ${prefix}${v})`).join(', ')})`
  function store(i) {
    if (grouped) return `
    if (col < ${n / 4}u) {
      y[row${i} * ${n / 4}u + col] = sum${i} + qb[col];
    } else if (col < ${(n + kv) / 4}u) {
      let c = col - ${n / 4}u;
      keys[row${i} * ${kv / 4}u + c] = sum${i} + kb[c];
    } else {
      let c = col - ${(n + kv) / 4}u;
      values[row${i} * ${kv / 4}u + c] = sum${i} + vb[c];
    }`
    if (pair && parts > 1) return `y[(row${i} * ${parts}u + part) * (groups.x * ${cols}u) + col] = Pair(sum${i}, other${i});`
    if (parts > 1) return `y[(row${i} * ${parts}u + part) * (groups.x * ${cols}u) + col] = sum${i};`
    const dst = `let dst${i} = row${i} * (groups.x * ${cols}u) + col;`
    if (mode === 'swiglu') {
      const value = `sum${i} / (1.0 + exp(-sum${i})) * other${i}`
      return `${dst}
    y[dst${i}] = ${narrow ? `vec4h(clamp(${value}, vec4f(-65504), vec4f(65504)))` : value};`
    }
    return `${dst}
    y[dst${i}] ${mode === 'add' ? '+=' : '='} sum${i}${mode === 'bias' ? ' + bias[col]' : ''};
    ${pair ? `second[dst${i}] = other${i};` : ''}`
  }
  const cols = channels / 4, stride = lanes / cols, vectors = depth / 4, words = depth / 8
  const each = fn => Array.from({ length: rows / stride }, (_, i) => fn(i)).join('\n')
  const type = half ? 'vec4h' : 'vec4f'
  const src = `x[(token + j / ${vectors}u) * ${n / 4}u + b * 8u + j % ${vectors}u]`
  const widen = v => half && !products ? `vec4f(${v})` : v
  // Transpose four widened channels in registers once per K step.
  const swizzles = [...'xyzw']
  const transpose = prefix => swizzles.map(c =>
    `let ${prefix}w${c} = vec4f(${inputs.map(v => prefix + v + '.' + c).join(', ')});`).join('\n      ')
  const accumulate = (i, prefix, sum) => fma ? swizzles.map(c =>
    `${sum}${i} = fma(vec4f(v${i}.${c}), ${prefix}w${c}, ${sum}${i});`).join('\n      ') :
    `${sum}${i} += ${dot(i, prefix)};`
  const guard = (condition, body) => condition ? `if (${condition}) { ${body} }` : body
  // One stripe per token within each subgroup. Its channels load
  // consecutive activation vectors, then exchange them in K order.
  // If stripes cannot be formed, retain local indexing and load directly.
  if (shuffle && (!half || products || vectors % cols || unroll !== 1))
    throw Error('Unsupported shuffle panel')
  const stripe = i => `lane / ${cols}u + ${i * stride}u`
  const load = index => half && !packed ? `vec4h(clamp(${index}, vec4f(-65504), vec4f(65504)))` : index
  function activation(i) {
    const row = stripe(i)
    const live = guarded && `token + ${row} < step.x`
    const math = `${accumulate(i, '', 'sum')}
      ${pair ? accumulate(i, 'u', 'other') : ''}`
    if (!shuffle) return guard(mask && live, `
      let v${i} = ${widen(`inputs[(${row}) * ${vectors}u + k]`)};
      ${math}`)
    // Never predicate the shuffle on a live row, including masked tails.
    return `
      if (k % ${cols}u == 0u || !full) {
        let index = (token + ${row}) * ${n / 4}u + b * 8u + k + select(0u, channel, full);
        ${guard(live, `owned${i} = ${load('x[index]')};`)}
      }
      var v${i} = vec4f(owned${i});
      if (full) { v${i} = vec4f(subgroupShuffle(owned${i}, sub - channel + k % ${cols}u)); }
      ${guard(mask && live, math)}`
  }
  // One loader owns the same packed word in four adjacent channels.
  // Transpose both nibbles before publishing whole vectors. No two lanes
  // write components of the same workgroup vector.
  const panel = schedule?.panel
  const pitch = cols + Number(panel === 'padded')
  const weightVectors = panel ? pitch * depth : channels * vectors
  function publish(name, fn) {
    const fetch = inputs.map((v, i) =>
      `let ${v} = ${fn}(index + ${i * n / 32}u, word % 4u);`).join('\n        ')
    const stores = ['lo', 'hi'].flatMap((side, h) => swizzles.map((c, i) =>
      `${name}[dst + ${(16 * h + i) * pitch}u] = vec4h(${inputs.map(v => v + '.' + side + '.' + c).join(', ')});`))
    return `{
        ${fetch}
        ${stores.join('\n        ')}
      }`
  }
  const stage = panel ? `
    for (var j = lane; j < ${cols * words}u; j += ${lanes}u) {
      let row = j % ${cols}u;
      let word = j / ${cols}u;
      let index = (group.x * ${channels}u + row * 4u) * ${n / 32}u + b + word / 4u;
      let dst = (word / 4u * 32u + word % 4u * 4u) * ${pitch}u + row;
      ${publish('weights', 'terms')}
      ${pair ? publish('upWeights', 'upTerms') : ''}
    }` : `for (var j = lane; j < ${channels * words}u; j += ${lanes}u) {
      let row = j ${interleave ? '%' : '/'} ${interleave ? channels : words}u;
      let word = j ${interleave ? '/' : '%'} ${interleave ? channels : words}u;
      let index = (group.x * ${channels}u + row) * ${n / 32}u + b + word / 4u;
      let t = terms(index, word % 4u);
      let dst = row * ${vectors}u + word / 4u * 8u + word % 4u;
      weights[dst] = t.lo;
      weights[dst + 4u] = t.hi;
      ${pair ? `let u = upTerms(index, word % 4u);
      upWeights[dst] = u.lo;
      upWeights[dst + 4u] = u.hi;` : ''}
    }`
  const direct = (name, prefix) => swizzles.map((c, i) =>
    `let ${prefix}w${c} = vec4f(${name}[base + ${i * pitch}u]);`).join('\n      ')
  const step = panel ? `
      let base = k * ${4 * pitch}u + channel;
      ${direct('weights', '')}
      ${pair ? direct('upWeights', 'u') : ''}
      ${each(activation)}` : `
      let base = channel * ${4 * vectors}u + k;
      ${inputs.map((v, i) => `let ${v} = ${widen(`weights[base + ${i * vectors}u]`)};`).join('\n      ')}
      ${pair ? inputs.map((v, i) => `let u${v} = ${widen(`upWeights[base + ${i * vectors}u]`)};`).join('\n      ') : ''}
      ${fma ? transpose('') : ''}
      ${pair && fma ? transpose('u') : ''}
      ${each(activation)}`
  const steps = unroll === 1 ? step.trimStart() : Array.from({ length: unroll }, (_, j) =>
    `{ let k = startK + ${j}u; ${step} }`).join('\n')
  const range = parts === 1 ? `var b = 0u; b < ${n / 32}u` :
    `var b = (part * ${panels}u / ${parts}u) * ${depth / 32}u; b < ((part + 1u) * ${panels}u / ${parts}u) * ${depth / 32}u`
  return `
${shuffle ? 'enable subgroups;\n' : ''}${unpack}
@group(0) @binding(0) var<storage, read> x: array<${packed ? 'vec4h' : 'vec4f'}>;
${guarded ? `@group(0) @binding(${grouped ? 10 : pair ? 4 : 3}) var<uniform> step: vec2u;` : ''}
${pair && parts > 1 ? 'struct Pair { gate: vec4f, up: vec4f }' : ''}
@group(0) @binding(2) var<storage, read_write> y: array<${pair && parts > 1 ? 'Pair' : narrow ? 'vec4h' : 'vec4f'}>;
${mode === 'bias' ? '@group(0) @binding(3) var<storage, read> bias: array<vec4f>;' : ''}
${grouped ? `
@group(0) @binding(5) var<storage, read_write> keys: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> values: array<vec4f>;
@group(0) @binding(7) var<uniform> qb: array<vec4f, ${n / 4}>;
@group(0) @binding(8) var<uniform> kb: array<vec4f, ${kv / 4}>;
@group(0) @binding(9) var<uniform> vb: array<vec4f, ${kv / 4}>;` : ''}
${mode === 'joint' ? '@group(0) @binding(4) var<storage, read_write> second: array<vec4f>;' : ''}
${pair ? `var<workgroup> upWeights: array<${type}, ${weightVectors}>;` : ''}
${products ? halfDot(products) : ''}
${shuffle ? '' : `var<workgroup> inputs: array<${type}, ${rows * vectors}>;`}
var<workgroup> weights: array<${type}, ${weightVectors}>;
@compute @workgroup_size(${lanes}) fn main(@builtin(num_workgroups) groups: vec3u,
                                      @builtin(workgroup_id) ${ordered || kvOnly ? 'physical' : 'group'}: vec3u,
                                      ${shuffle ? `@builtin(local_invocation_index) local: u32,
                                      @builtin(subgroup_invocation_id) sub: u32,
                                      @builtin(subgroup_size) size: u32,
                                      @builtin(subgroup_id) id: u32,
                                      @builtin(num_subgroups) count: u32) {
  let full = size >= ${cols}u && size * count == ${lanes}u;
  let lane = select(local, id * size + sub, full);` : '@builtin(local_invocation_index) lane: u32) {'}${ordered ? remap(schedule.order, parts) : ''}
  ${kvOnly ? `let group = physical + vec3u(${n / channels}u, 0u, 0u);` : ''}
  ${parts > 1 ? `let part = group.y % ${parts}u;` : ''}
  let token = ${offset ? offset + 'u + ' : ''}group.y ${parts > 1 ? `/ ${parts}u ` : ''}* ${rows}u;
  let channel = lane % ${cols}u;
  ${each(i => `var sum${i} = vec4f(0);`)}
  ${pair ? each(i => `var other${i} = vec4f(0);`) : ''}
  for (${range}; b += ${depth / 32}u) {
    ${shuffle ? each(i => `var owned${i} = vec4h(0);`) : `for (var j = lane; j < ${rows * vectors}u; j += ${lanes}u) {
      ${guard(guarded && `token + j / ${vectors}u < step.x`, `inputs[j] = ${load(src)};`)}
    }`}
    ${stage}
    workgroupBarrier();
    for (${unroll === 1 ? `var k = 0u; k < ${vectors}u; k++` : `var startK = 0u; startK < ${vectors}u; startK += ${unroll}u`}) {
      ${steps}
    }
    workgroupBarrier();
  }
  let col = group.x * ${cols}u + channel;
  ${each(i => `
  let row${i} = token + lane / ${cols}u + ${i * stride}u;
  ${guard(guarded && `row${i} < step.x`, store(i))}`)}
}`
}

// Experimental shard-local order: 16 channels, K panel, local channel,
// block within panel. Each block begins with four aligned u32 code words
// in the code plane. The scale plane follows in exactly the same order.
export function tiledQ4(n, blocks) {
  if (![1, 2].includes(blocks) || !Number.isSafeInteger(n) || n < 64 || n % 64)
    throw Error('Invalid Q4 panel geometry')
  const stride = n / 32
  function pack(bytes, destination = new Uint8Array(bytes.length)) {
    if (!bytes.length || bytes.length % (16 * stride * 18) || destination.length < bytes.length)
      throw Error('Expected complete channel tiles and sufficient staging space')
    const src = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2)
    const dst = new Uint16Array(destination.buffer, destination.byteOffset, src.length)
    const count = src.length / 9
    let index = 0
    for (let tile = 0; tile < count; tile += 16 * stride) {
      for (let k = 0; k < stride; k += blocks) {
        for (let row = 0; row < 16; row++) {
          let base = (tile + row * stride + k) * 9
          for (let i = 0; i < blocks; i++) {
            dst[count * 8 + index] = src[base++]
            for (let j = 0; j < 8; j++) dst[index * 8 + j] = src[base++]
            index++
          }
        }
      }
    }
    return destination.subarray(0, bytes.length)
  }
  // Each group of four adjacent lanes loads a full 16-byte block.
  // With K=64 the two scales for a channel share a single u32.
  return wordLayout(w => `
  let k = b % ${stride}u;
  let p = b / ${16 * stride}u * ${16 * stride}u +
    k / ${blocks}u * ${16 * blocks}u + b / ${stride}u % 16u * ${blocks}u + k % ${blocks}u;
  let codes = ${w}[p * 4u + word];
  let scales = ${w}[arrayLength(&${w}) / 9u * 8u + p / 2u];`, pack, 'p')
}
