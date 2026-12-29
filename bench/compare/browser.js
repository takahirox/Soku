import { chat } from '../../src/tokenizer.js'

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b)
const now = () => performance.now()

// Observe the device the engine actually obtains, including inside wllama's
// module worker. A shared counter avoids sending messages on the timed path.
function monitor(report) {
  if (!self.GPUAdapter) return
  const reads = new Int32Array(new SharedArrayBuffer(4))
  const map = GPUBuffer.prototype.mapAsync
  GPUBuffer.prototype.mapAsync = function (mode, ...args) {
    if (mode & GPUMapMode.READ) Atomics.add(reads, 0, 1)
    return map.call(this, mode, ...args)
  }
  const request = GPUAdapter.prototype.requestDevice
  GPUAdapter.prototype.requestDevice = async function (...args) {
    const { vendor, architecture, device, description, isFallbackAdapter } = this.info
    const gpu = await request.apply(this, args)
    const submissions = new Int32Array(new SharedArrayBuffer(4))
    const requested = new BigUint64Array(new SharedArrayBuffer(8))
    const createBuffer = gpu.createBuffer.bind(gpu)
    gpu.createBuffer = descriptor => {
      const buffer = createBuffer(descriptor)
      Atomics.add(requested, 0, BigInt(descriptor.size))
      return buffer
    }
    const submit = gpu.queue.submit.bind(gpu.queue)
    gpu.queue.submit = (...args) => {
      Atomics.add(submissions, 0, 1)
      return submit(...args)
    }
    report({ vendor, architecture, device, description, isFallbackAdapter, submissions, reads, requested })
    return gpu
  }
}

const devices = []
monitor(info => devices.push(info))
const count = () => ({
  submissions: devices.reduce((n, d) => n + Atomics.load(d.submissions, 0), 0),
  reads: devices[0] ? Atomics.load(devices[0].reads, 0) : 0,
})
export function backend() {
  return devices.map(({ submissions, reads, requested, ...info }) => ({
    ...info, submissions: Atomics.load(submissions, 0), requestedBytes: Number(Atomics.load(requested, 0)),
  }))
}

let libraryMs
async function importLocal(path) {
  const start = now()
  const library = await import(path)
  libraryMs = now() - start
  return library
}
const gguf = () => document.querySelector('input').files[0]
async function soku(config) {
  const { generate, load } = await importLocal(config.previous ? '/previous.js' : '/soku.js')
  const model = await load(navigator.gpu, async () => new Uint8Array(await gguf().arrayBuffer()),
    undefined, config)
  return {
    info: model.info,
    async run(prompt, budget, emit, visible) {
      const result = await generate(model, { prompt, maxNewTokens: budget }, (piece, id) => {
        if (id != null) emit(id)
        visible(piece)
      })
      const { ids, promptIds, reason, prefillMs, prefill, prefillFallback, gpuBufferBytes, dispatches } = result
      return { ids, promptIds, reason, prefillMs, prefill, prefillFallback, gpuBufferBytes,
        nativeDecode: result.decodeTokensPerSecond, greedyDispatches: dispatches['greedy.final'] }
    },
  }
}

async function wllama(config) {
  window.Worker = class extends Worker {
    constructor(...args) {
      super(...args)
      this.addEventListener('message', event => {
        if (!event.data?.benchmarkDevice) return
        event.stopImmediatePropagation()
        devices.push(event.data.benchmarkDevice)
      })
    }
  }
  const prelude = '(' + monitor.toString() + ')(benchmarkDevice => postMessage({benchmarkDevice}));\n'
  const create = URL.createObjectURL
  URL.createObjectURL = blob => create.call(URL, blob.type === 'text/javascript'
    ? new Blob([prelude, blob], { type: blob.type }) : blob)
  const { Wllama } = await importLocal('/wllama.js')
  const logs = []
  const log = (...args) => {
    const line = args.join(' ').trim()
    if (/offload|webgpu|flash|cpu/i.test(line) && logs.length < 50) logs.push(line.slice(0, 220))
  }
  const engine = new Wllama({ default: '/wllama.wasm' },
    { logger: { debug: log, log, warn: log, error: log } })
  const settings = { n_ctx: 512, n_batch: 512, n_parallel: 1, n_gpu_layers: 99, warmup: false,
    log_level: 2, cache_type_k: 'f16', cache_type_v: 'f16', ...config }
  await engine.loadModel([...document.querySelector('input').files], settings)
  const { n_ctx, n_layer, n_batch } = engine.getLoadedContextInfo()
  const complete = (prompt, budget, extra) => engine.createCompletion({
    prompt: chat(prompt), max_tokens: budget, temperature: 0, repeat_penalty: 1, cache_prompt: false,
    stream: true, stream_options: { include_usage: true }, ...extra,
  })
  const verified = new Map()
  return {
    info: { settings, n_ctx, n_layer, n_batch, threads: engine.getNumThreads(), logs },
    async run(prompt, budget, emit, visible) {
      let reason, timings, usage
      for await (const chunk of await complete(prompt, budget)) {
        const choice = chunk.choices[0]
        visible(choice?.text)
        reason = choice?.finish_reason ?? reason
        timings = chunk.timings ?? timings
        usage = chunk.usage ?? usage
      }
      return { reason, timings, usage }
    },
    async verify(result, prompt, budget) {
      result.promptIds = await engine.tokenize(chat(prompt))
      // Normal OpenAI chunks expose text only. Verify each distinct answer
      // against a deterministic ID-bearing replay outside the timed path.
      const key = JSON.stringify([prompt, budget, result.text])
      if (!verified.has(key)) {
        const ids = []
        let text = '', reason
        for await (const chunk of await complete(prompt, budget, { logprobs: 1 })) {
          const choice = chunk.choices[0]
          text += choice?.text ?? ''
          reason = choice?.finish_reason ?? reason
          for (const token of choice?.logprobs?.content ?? []) ids.push(token.id)
        }
        verified.set(key, { ids, text, reason })
      }
      result.replay = verified.get(key)
      result.ids = await engine.tokenize(result.text, { parseSpecial: false })
    },
  }
}

async function webllm({ model_id, context = 512, cacheBackend }) {
  const { CreateMLCEngine } = await importLocal('/webllm.js')
  const options = { context_window_size: context, temperature: 0, top_p: 0.00001, repetition_penalty: 1 }
  const engine = await CreateMLCEngine(model_id, { appConfig: { ...(cacheBackend && { cacheBackend }), model_list: [{
    model_id, model: location.origin + '/mlc/resolve/local/', model_lib: location.origin + '/webllm.wasm',
  }] } }, options)
  // Read the pinned pipeline's committed IDs at public stream yields.
  // Never infer an ID from a delta or install a CPU logits processor.
  const pipeline = engine.loadedModelIdToPipeline.get(model_id)
  return {
    info: { ...options, ...(cacheBackend && { cacheBackend }) },
    reset: () => engine.resetChat(),
    async run(prompt, budget, emit, visible) {
      const stream = await engine.completions.create({ prompt: chat(prompt), max_tokens: budget,
        temperature: 0, top_p: options.top_p, repetition_penalty: 1, seed: 42,
        stream: true, stream_options: { include_usage: true } })
      let reason, usage, seen = 0
      for await (const chunk of stream) {
        const ids = pipeline.outputIds
        if (ids.length === seen + 1) emit(ids[seen])
        seen = ids.length
        const choice = chunk.choices[0]
        visible(choice?.text)
        reason = choice?.finish_reason ?? reason
        usage = chunk.usage ?? usage
      }
      return { reason, usage, ids: [...pipeline.outputIds] }
    },
    async verify(result, prompt) {
      result.promptIds = Array.from(await engine.tokenize(chat(prompt)))
      if (await engine.decodeTokens(Int32Array.from(result.ids)) !== result.text) throw Error('MLC text mismatch')
    },
  }
}

async function transformers({ dtype, streamWeights }) {
  const { env, TextStreamer, AutoTokenizer, AutoModelForCausalLM } = await importLocal('/transformers.js')
  env.allowLocalModels = true
  env.allowRemoteModels = false
  env.localModelPath = '/'
  env.useBrowserCache = false
  env.useWasmCache = false
  const ort = env.backends.onnx
  ort.wasm.wasmPaths = location.origin + '/'
  ort.wasm.numThreads = 1
  const tokenizer = await AutoTokenizer.from_pretrained('onnx')
  // Request the library's streaming reader for the >2 GiB external file.
  const model = await AutoModelForCausalLM.from_pretrained('onnx', {
    dtype, device: 'webgpu', progress_callback: streamWeights ? () => {} : undefined,
  })
  return {
    info: { transformers: env.version, ort: ort.versions.web, provider: 'webgpu', dtype },
    async run(prompt, budget, emit, visible) {
      const inputs = tokenizer(chat(prompt), { add_special_tokens: false })
      const promptIds = Array.from(inputs.input_ids.data, Number)
      const streamer = new TextStreamer(tokenizer, {
        skip_prompt: true, callback_function: visible,
        token_callback_function(tokens) {
          if (tokens.length !== 1) throw Error('Expected one sampled token')
          emit(Number(tokens[0]))
        },
      })
      const result = await model.generate({ ...inputs, max_new_tokens: budget, do_sample: false,
        repetition_penalty: 1, num_beams: 1, streamer })
      const sequence = Array.from(result.data, Number)
      if (!same(sequence.slice(0, promptIds.length), promptIds)) throw Error('Prompt mismatch')
      const ids = sequence.slice(promptIds.length)
      return { promptIds, ids, reason: [151645, 151643].includes(ids.at(-1)) ? 'eos' : 'length' }
    },
    verify({ ids, text, reason }) {
      if (reason === 'length' && tokenizer.decode(ids) !== text) throw Error('Streamer text mismatch')
    },
  }
}

let adapter
export async function init(name, config) {
  const start = now()
  adapter = await ({ soku, wllama, webllm, transformers })[name](config)
  const readyMs = now() - start
  const startupBufferBytes = backend().reduce((sum, device) => sum + device.requestedBytes, 0)
  return { startupBufferBytes, readyMs, libraryMs, loadMs: readyMs - libraryMs, info: adapter.info }
}

export async function trial({ prompt, budget }) {
  await adapter.reset?.()
  const before = count()
  const idMs = [], textMs = [], streamed = []
  let text = '', first
  const emit = id => {
    idMs.push(now() - start)
    first ??= count()
    streamed.push(id)
  }
  const visible = piece => {
    if (!piece) return
    textMs.push(now() - start)
    text += piece
  }
  const start = now()
  const result = await adapter.run(prompt, budget, emit, visible)
  const totalMs = now() - start
  const after = count()
  result.text = text
  await adapter.verify?.(result, prompt, budget)
  const split = key => first ? first[key] - before[key] : null
  return { ...result, idMs, streamed, textMs, totalMs,
    submissions: after.submissions - before.submissions, throughFirstId: split('submissions'),
    reads: after.reads - before.reads, readsThroughFirstId: split('reads') }
}
