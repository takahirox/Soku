import { load, generate } from '../src/model.js'
import { checkpoints } from '../src/artifacts.js'
import { clearCache, loadQ4 } from './checkpoint.js'

const $ = id => document.getElementById(id)
let model, controller, currentNotice
let supported = false, busy = false, explicitContext = false

const capacity = $('context')
const selector = $('model')
for (const { size, variant, bytes } of Object.values(checkpoints)) {
  const amount = bytes < 1e9 ? Math.round(bytes / 1e6) + ' MB' : (bytes / 1e9).toFixed(2) + ' GB'
  selector.add(new Option(`Qwen2.5-${size}B · ${amount}`, variant, variant === '3b', variant === '3b'))
}

function selection() {
  return checkpoints[selector.value]
}

function showSelection() {
  const { size, url, context } = selection()
  capacity.value = model?.info.context ?? context
  $('max').max = Number(capacity.value) - 1
  $('clear').textContent = `Clear cached ${size}B model`
  $('source').href = url.replace('/resolve/', '/blob/')
}

function loadedSize() {
  return model.info.variant === 'fp16' ? 'q4_0' : model.info.variant
}

function canGenerate() {
  return model && loadedSize() === selector.value
}

function setBusy(value) {
  busy = value
  $('load').disabled = $('file').disabled = busy || !supported
  capacity.disabled = selector.disabled = $('clear').disabled = busy
  $('run').disabled = busy || !canGenerate()
}

function notice(message) {
  $('notice').textContent = message
}

let lastUpdate
function progress({ size, bytes: modelSize }, received, shard = '') {
  if (received === 0 || received === null) {
    $('load').hidden = received === 0
    $('cancel').hidden = $('progress').hidden = received === null
    if (received === null) return
    $('progress').max = modelSize
  }
  // Avoid updating the live region for every network chunk.
  const now = performance.now()
  if (received && received < modelSize && now - lastUpdate < 150) return
  lastUpdate = now
  $('progress').value = received
  status(`Downloading ${size}B${shard} · ${received.toLocaleString()} bytes (${Math.floor(100 * received / modelSize)}%)`)
}

function status(message, error = false) {
  $('status').textContent = message
  $('status').classList.toggle('error', error)
}

// Pages cannot set frame-ancestors via a meta policy. Only expose controls at the top level.
if (window === window.top) {
  showSelection()
  document.querySelector('main').hidden = false
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null)
  supported = !!adapter
  setBusy(false)
  if (supported) {
    status('Load a model to begin.')
  } else {
    status('WebGPU unavailable. Try an up-to-date Chrome with graphics acceleration enabled on HTTPS or localhost.', true)
  }
}

function reset() {
  $('count').textContent = '0'
  $('output').textContent = ''
  $('first').textContent = $('rate').textContent = '—'
}

function unload() {
  currentNotice = null
  notice('')
  model?.gpu.close()
  model = null
  reset()
  $('loaded').textContent = ''
  $('memory').textContent = '—'
}

selector.onchange = () => {
  explicitContext = false
  unload()
  showSelection()
  if (supported) status('Load a model to begin.')
  setBusy(false)
}

capacity.onchange = () => {
  explicitContext = true
  unload()
  $('max').max = Number(capacity.value) - 1
  if (supported) status('Load a model to use the new capacity.')
  setBusy(false)
}

$('clear').onclick = async () => {
  if (busy) return
  setBusy(true)
  currentNotice = null
  try {
    notice(await clearCache(selection()) ? 'Cached model cleared.' : 'No cached model found.')
  } catch {
    notice('Cannot access the model cache. Check browser storage settings.')
  } finally {
    setBusy(false)
  }
}

$('load').onclick = () => initialize()
$('file').onchange = () => {
  const file = [...$('file').files]
  $('file').value = ''
  if (file.length) initialize(file)
}
$('cancel').onclick = () => controller?.abort()

async function initialize(file) {
  if (busy || !supported) return
  setBusy(true)
  controller = new AbortController()
  unload()
  const checkpoint = selection()
  // A previous load may still be saving when a new file is selected.
  const update = currentNotice = text => {
    if (update === currentNotice) notice(text)
  }
  try {
    const context = file && !explicitContext
      ? undefined : Number(capacity.value)
    const signal = controller.signal
    const split = file?.length > 1 || !file && checkpoint.files.length > 1
    if (split) $('cancel').hidden = false
    model = file
      ? await load(navigator.gpu, () => file, status, { signal, context })
      : await loadQ4(navigator.gpu, checkpoint, {
        signal, context, status, notice: update,
        progress: (received, pin, i) => {
          progress(pin ? { ...pin, size: checkpoint.size } : checkpoint, received,
            pin ? ` · shard ${i + 1}/${checkpoint.files.length}` : '')
          if (split) $('cancel').hidden = false
        },
      })
    selector.value = loadedSize()
    showSelection()
    const format = model.info.variant === 'fp16' ? 'FP16' : 'Q4_0'
    const label = `Qwen2.5-${selection().size}B · ${format}`
    $('loaded').textContent = `Loaded · ${label}${file ? ' · local file' : ''}`
    $('memory').textContent = model.info.gpuBufferBytes.toLocaleString()
    status(`Ready · ${label} · loaded in ${Math.round(model.info.loadMs)} ms`)
  } catch (error) {
    if (controller.signal.aborted) status('Download cancelled. Click Load model to retry.')
    else {
      const prefix = file ? '' : `Qwen2.5-${checkpoint.size}B · `
      status(prefix + explain(error) + (file ? '' : ' Retry with Load model or choose a local GGUF.'), true)
    }
  } finally {
    $('cancel').hidden = true
    controller = null
    setBusy(false)
  }
}

function explain(error) {
  if (error instanceof RangeError || /memory|allocat|limit|device lost|buffer size|requestDevice/i.test(error.message))
    return error.message + ' Free memory or select a smaller model and click Load model.'
  return error.message
}

$('stop').onclick = () => controller?.abort()
document.querySelector('form').onsubmit = async event => {
  event.preventDefault()
  if (busy || !canGenerate()) return
  setBusy(true)
  reset()
  controller = new AbortController()
  $('run').hidden = true
  $('stop').hidden = false
  status('Reading prompt…')
  try {
    const result = await generate(model, {
      prompt: $('prompt').value, maxNewTokens: $('max').valueAsNumber,
      temperature: $('temp').valueAsNumber, seed: $('seed').valueAsNumber,
    }, (text, id, count) => {
      status('Generating…')
      $('output').append(text)
      $('count').textContent = count
    }, controller.signal)
    $('memory').textContent = result.gpuBufferBytes.toLocaleString()
    $('first').textContent = result.ttftMs == null ? '—' : Math.round(result.ttftMs) + ' ms'
    $('rate').textContent = result.decodeTokensPerSecond?.toFixed(1) ?? '—'
    status(`${result.reason === 'stopped' ? 'Stopped' : 'Done'} · ${result.promptTokens} prompt tokens`)
    // Local diagnostic event for the browser integration test.
    document.dispatchEvent(new CustomEvent('soku-result', { detail: result }))
  } catch (error) {
    status(explain(error), true)
  } finally {
    controller = null
    $('stop').hidden = true
    $('run').hidden = false
    setBusy(false)
  }
}
