import { greedyOutput } from '../../src/greedy.js'
import { sampler } from '../../src/model.js'
import { vocab } from '../../src/gguf.js'

export function check(condition, message) {
  if (!condition) throw Error(message)
}

const cpu = sampler(0, 42)

// Run only the prediction tail against resident FP32 words. One submission
// including readback, just like a real prediction, without the transformer.
export async function selection(gpu, verify) {
  const { device } = gpu
  const values = new Float32Array(vocab)
  const input = gpu.buffer('synthetic', values.byteLength, null,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
  const staging = gpu.staging(input.size)
  const candidate = await gpu.setupOptional('greedy', allocate => greedyOutput(gpu, input, allocate))
  async function predict(useGPU) {
    const encoder = device.createCommandEncoder()
    if (useGPU) {
      const pass = encoder.beginComputePass()
      candidate.encode(pass)
      pass.end()
      candidate.copy(encoder)
    } else gpu.copyReadback(encoder, input, staging)
    gpu.submit(encoder)
    return useGPU ? candidate.read() : cpu(await gpu.read(staging))
  }
  if (!verify) {
    values[vocab - 1] = 1
    device.queue.writeBuffer(input, 0, values)
    const runs = []
    for (let i = 0; i <= 7; i++) {
      const record = {}
      for (const mode of i % 2 ? ['cpu', 'gpu'] : ['gpu', 'cpu']) {
        const start = performance.now()
        for (let j = 0; j < 32; j++) check(await predict(mode === 'gpu') === vocab - 1, 'Tail mismatch')
        record[mode] = (performance.now() - start) / 32
      }
      runs.push(record)
    }
    return { warmup: runs.shift(), pairs: runs }
  }
  const results = []
  async function outcome(fn) {
    try { return await fn() } catch (e) {
      if (!e.message.startsWith('Non-finite logit at index ')) throw e
      return e.message
    }
  }
  async function compare(name) {
    device.queue.writeBuffer(input, 0, values)
    const expected = await outcome(() => cpu(values))
    const trace = gpu.trace = { copies: [], maps: [] }
    const before = gpu.submissions
    for (const useGPU of [false, true, true])
      check(await outcome(() => predict(useGPU)) === expected, 'Selection mismatch ' + name)
    check(gpu.submissions - before === 3 && String(trace.copies) === input.size + ',8,8' &&
      String(trace.maps) === String(trace.copies), 'Unexpected readback ' + name)
    results.push([name, expected])
  }
  const boundaries = [0, 1, 63, 64, 1023, 1024, 65535, 65536, 98303, 98304, 131071, 131072,
    32767, 32768, 151643, 151645, 148 * 1024 - 1, 148 * 1024, vocab - 1]
  const max = 3.4028234663852886e38
  values.fill(-max)
  await compare('all -max')
  for (const id of boundaries) {
    values[id] = -1
    await compare('negative ' + id)
    values[id] = -max
  }
  for (const id of [vocab - 1, 131072, 32768, 32767, 1024, 1023, 64, 63]) {
    values[id] = max
    await compare('tied max ' + id)
  }
  values.fill(-1)
  values[0] = -0
  values[65536] = 0
  await compare('signed zeros')
  values[vocab - 1] = 2 ** -149
  await compare('positive subnormal')
  values.fill(-(2 ** -148))
  values[32768] = -(2 ** -149)
  await compare('negative subnormal')
  values.fill(max)
  for (const id of boundaries) {
    for (const bad of [NaN, Infinity, -Infinity]) {
      values[id] = bad
      await compare(bad + ' at ' + id)
    }
    values[id] = max
  }
  values[63] = NaN
  values[131072] = Infinity
  await compare('first invalid')
  return { results, copies: gpu.trace.copies, maps: gpu.trace.maps, submissions: gpu.submissions }
}
