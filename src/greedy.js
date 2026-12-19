// Both stages reduce (ordered FP32 key, vocabulary ID). Read the raw bits
// as integers so subnormals and non-finite values survive shader fast math.
// Zero is the identity key. A non-finite value outranks every finite one,
// so the result also identifies the first invalid logit.
const tile = 1024
function reduction(final) {
  return `
@group(0) @binding(0) var<storage, read> input: array<${final ? 'vec2u' : 'u32'}>;
@group(0) @binding(1) var<storage, read_write> output: array<vec2u>;
var<workgroup> scratch: array<vec2u, 64>;

fn rank(bits: u32, id: u32) -> vec2u {
  let magnitude = bits & 0x7fffffffu;
  if (magnitude >= 0x7f800000u) { return vec2u(0xffffffffu, id); }
  // Canonicalize both zeros, reverse negative values, flip positive sign bits.
  let key = select(magnitude | 0x80000000u, ~bits, bits > 0x80000000u);
  return vec2u(key, id);
}

fn best(a: vec2u, b: vec2u) -> vec2u {
  return select(a, b, b.x > a.x || (b.x == a.x && b.y < a.y));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let start = group.x * ${tile}u;
  let end = min(start + ${tile}u, arrayLength(&input));
  var winner = vec2u(0u);
  for (var i = start + lane; i < end; i += 64u) {
    winner = best(winner, ${final ? 'input[i]' : 'rank(input[i], i)'});
  }
  scratch[lane] = winner;
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    workgroupBarrier();
    if (lane < stride) {
      scratch[lane] = best(scratch[lane], scratch[lane + stride]);
    }
  }
  if (lane == 0u) { output[group.x] = scratch[0]; }
}`
}

export function greedyOutput(gpu, logits, allocate) {
  const groups = Math.ceil(logits.size / 4 / tile)
  if (groups > tile) throw Error('Vocabulary too large for two-stage reduction')
  const partial = allocate('greedy partials', groups * 8)
  const result = allocate('greedy result', 8)
  const staging = allocate('greedy readback', 8, null, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
  const first = gpu.kernel('greedy.tiles', reduction(false), [logits, partial], groups)
  const last = gpu.kernel('greedy.final', reduction(true), [partial, result], 1)
  return {
    encode(pass) {
      first(pass)
      last(pass)
    },
    copy: encoder => gpu.copyReadback(encoder, result, staging),
    async read() {
      const [key, id] = await gpu.read(staging, Uint32Array)
      if (key === 0xffffffff) throw Error('Non-finite logit at index ' + id)
      if (!key || id >= logits.size / 4) throw Error('Invalid greedy result')
      return id
    },
  }
}
