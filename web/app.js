import { load, generate } from '../src/model.js'
import { clearCache, loadQ4, modelSize } from './checkpoint.js'

const $ = id => document.getElementById(id)
let model, controller, currentNotice
let supported = false, busy = false

function setBusy(value) {
  busy = value
  $('load').disabled = $('file').disabled = busy || !supported
  $('clear').disabled = busy
  $('run').disabled = busy || !model
}

function notice(message) {
  $('notice').textContent = message
}

let lastUpdate
function progress(received) {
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
  status(`Downloading · ${received.toLocaleString()} bytes (${Math.floor(100 * received / modelSize)}%)`)
}

function status(message, error = false) {
  $('status').textContent = message
  $('status').classList.toggle('error', error)
}

// Pages cannot set frame-ancestors via a meta policy. Only expose controls at the top level.
if (window === window.top) {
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

$('clear').onclick = async () => {
  if (busy) return
  setBusy(true)
  try {
    notice(await clearCache() ? 'Cached model cleared.' : 'No cached model found.')
  } catch {
    notice('Cannot access the model cache. Check browser storage settings.')
  } finally {
    setBusy(false)
  }
}

$('load').onclick = () => initialize()
$('file').onchange = () => {
  const file = $('file').files[0]
  $('file').value = ''
  if (file) initialize(file)
}
$('cancel').onclick = () => controller?.abort()

async function initialize(file) {
  if (busy || !supported) return
  setBusy(true)
  controller = new AbortController()
  model?.gpu.close()
  model = null
  reset()
  // A previous load may still be saving when a new file is selected.
  const update = currentNotice = text => {
    if (update === currentNotice) notice(text)
  }
  notice('')
  $('memory').textContent = '—'
  try {
    model = file
      ? await load(navigator.gpu, async () => new Uint8Array(await file.arrayBuffer()), status)
      : await loadQ4(navigator.gpu, { signal: controller.signal, progress, status, notice: update })
    $('memory').textContent = model.info.gpuBufferBytes.toLocaleString()
    status(`Ready · ${model.info.variant.toUpperCase()} · loaded in ${Math.round(model.info.loadMs)} ms`)
  } catch (error) {
    if (controller.signal.aborted) status('Download cancelled. Click Load model to retry.')
    else status(error.message + (file ? '' : ' Retry with Load model or choose a local GGUF.'), true)
  } finally {
    controller = null
    setBusy(false)
  }
}

$('stop').onclick = () => controller?.abort()
document.querySelector('form').onsubmit = async event => {
  event.preventDefault()
  if (!model || busy) return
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
    status(error.message, true)
  } finally {
    controller = null
    $('stop').hidden = true
    $('run').hidden = false
    setBusy(false)
  }
}
