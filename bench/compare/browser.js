import { chat } from '../../src/tokenizer.js'

const budget = 17
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b)
const now = () => performance.now()

// Observe the device the engine actually obtains, including inside wllama's
// module worker. A shared counter avoids sending messages on the timed path.
function monitor(report) {
  if (!self.GPUAdapter) return
  const request = GPUAdapter.prototype.requestDevice
  GPUAdapter.prototype.requestDevice = async function (...args) {
    const { vendor, architecture, device, description, isFallbackAdapter } = this.info
    const gpu = await request.apply(this, args)
    const submissions = new Int32Array(new SharedArrayBuffer(4))
    const submit = gpu.queue.submit.bind(gpu.queue)
    gpu.queue.submit = (...args) => {
      Atomics.add(submissions, 0, 1)
      return submit(...args)
    }
    report({ vendor, architecture, device, description, isFallbackAdapter, submissions })
    return gpu
  }
}

const devices = []
monitor(info => devices.push(info))
const count = () => devices.reduce((n, d) => n + Atomics.load(d.submissions, 0), 0)
export function backend() {
  return devices.map(({ submissions, ...info }) => ({ ...info, submissions: Atomics.load(submissions, 0) }))
}

let libraryMs
async function importLocal(path) {
  const start = now()
  const library = await import(path)
  libraryMs = now() - start
  return library
}
const gguf = () => fetch('/model.gguf')
async function soku() {
  const { generate, load } = await importLocal('/soku.js')
  const model = await load(navigator.gpu, async () => new Uint8Array(await (await gguf()).arrayBuffer()),
    undefined, { expectedVariant: 'q4_0' })
  return {
    info: model.info,
    async run(prompt, emit) {
      let text = ''
      const result = await generate(model, { prompt, maxNewTokens: budget }, (piece, id) => {
        if (id != null) emit()
        text += piece
      })
      const { ids, promptIds, reason, prefillMs, prefill, prefillFallback, gpuBufferBytes, dispatches } = result
      return { ids, promptIds, reason, text, prefillMs, prefill, prefillFallback, gpuBufferBytes,
        greedyDispatches: dispatches['greedy.final'] }
    },
  }
}

async function wllama() {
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
    if (/offload|webgpu/i.test(line) && logs.length < 30) logs.push(line.slice(0, 220))
  }
  const engine = new Wllama({ default: '/wllama.wasm' },
    { logger: { debug: log, log, warn: log, error: log } })
  await engine.loadModel([await (await gguf()).blob()], {
    n_ctx: 512, n_batch: 512, n_parallel: 1, n_threads: 1, n_gpu_layers: 99, warmup: false, flash_attn: false, log_level: 2,
  })
  const { n_ctx, n_layer, n_batch } = engine.getLoadedContextInfo()
  return {
    info: { n_ctx, n_layer, n_batch, logs },
    async run(prompt, emit) {
      const raw = chat(prompt)
      const stream = await engine.createCompletion({
        prompt: raw, max_tokens: budget, temperature: 0, repeat_penalty: 1, cache_prompt: false,
        return_tokens: true, stream: true, stream_options: { include_usage: true },
      })
      let text = '', reason, timings, usage
      for await (const chunk of stream) {
        const choice = chunk.choices[0]
        if (choice?.text) {
          emit()
          text += choice.text
        }
        reason = choice?.finish_reason ?? reason
        timings = chunk.timings ?? timings
        usage = chunk.usage ?? usage
      }
      return { reason, text, timings, usage, generated: timings?.predicted_n ?? usage?.completion_tokens }
    },
    async verify(result, prompt) {
      result.promptIds = await engine.tokenize(chat(prompt))
      result.ids = await engine.tokenize(result.text, { parseSpecial: false })
    },
  }
}

async function webllm() {
  const { CreateMLCEngine } = await importLocal('/webllm.js')
  const model_id = 'Qwen2.5-0.5B-Instruct-q4f16_1-MLC'
  const options = { context_window_size: 512, temperature: 0, top_p: 0.00001, repetition_penalty: 1 }
  const engine = await CreateMLCEngine(model_id, { appConfig: { model_list: [{
    model_id, model: location.origin + '/mlc/resolve/local/', model_lib: location.origin + '/webllm.wasm',
  }] } }, options)
  return {
    info: options,
    reset: () => engine.resetChat(),
    async run(prompt, emit) {
      const promptIds = Array.from(await engine.tokenize(chat(prompt)))
      const ids = []
      let reason = 'length', prefillMs
      const start = now()
      while (ids.length < budget) {
        const id = await engine.forwardTokensAndSample(ids.length ? [ids.at(-1)] : promptIds, !ids.length)
        if (!ids.length) prefillMs = now() - start
        if ([151645, 151643].includes(id)) { reason = 'eos'; break }
        emit()
        ids.push(id)
      }
      return { promptIds, ids, reason, prefillMs, text: await engine.decodeTokens(Int32Array.from(ids)) }
    },
  }
}

async function transformers() {
  const { env, AutoTokenizer, AutoModelForCausalLM } = await importLocal('/transformers.js')
  env.allowLocalModels = true
  env.allowRemoteModels = false
  env.localModelPath = '/'
  env.useBrowserCache = false
  env.useWasmCache = false
  const ort = env.backends.onnx
  ort.wasm.wasmPaths = location.origin + '/'
  ort.wasm.numThreads = 1
  const tokenizer = await AutoTokenizer.from_pretrained('onnx')
  const model = await AutoModelForCausalLM.from_pretrained('onnx', { dtype: 'q4', device: 'webgpu' })
  return {
    info: { transformers: env.version, ort: ort.versions.web, provider: 'webgpu', dtype: 'q4' },
    async run(prompt, emit) {
      const inputs = tokenizer(chat(prompt), { add_special_tokens: false })
      const ids = []
      let promptIds
      const streamer = {
        put([tokens]) {
          if (!promptIds) promptIds = Array.from(tokens, Number)
          else {
            if (tokens.length !== 1) throw Error('Expected one sampled token')
            emit()
            ids.push(Number(tokens[0]))
          }
        },
        end() {},
      }
      const result = await model.generate({ ...inputs, max_new_tokens: budget, do_sample: false,
        repetition_penalty: 1, num_beams: 1, streamer })
      if (!same(Array.from(result.data, Number), [...promptIds, ...ids])) throw Error('Streamer mismatch')
      return { promptIds, ids, reason: [151645, 151643].includes(ids.at(-1)) ? 'eos' : 'length', text: tokenizer.decode(ids) }
    },
  }
}

let adapter
export async function init(name) {
  const start = now()
  adapter = await ({ soku, wllama, webllm, transformers })[name]()
  const readyMs = now() - start
  return { readyMs, libraryMs, loadMs: readyMs - libraryMs, info: adapter.info }
}

export async function trial(prompt) {
  await adapter.reset?.()
  const before = count()
  const arrivalsMs = []
  const start = now()
  const result = await adapter.run(prompt, () => arrivalsMs.push(now() - start))
  const totalMs = now() - start
  const submissions = count() - before
  await adapter.verify?.(result, prompt)
  return { ...result, arrivalsMs, totalMs, submissions }
}
