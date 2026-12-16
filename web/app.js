import { load, generate } from '../src/model.js'

const $ = id => document.getElementById(id)
let model, controller

function status(message, error = false) {
  $('status').textContent = message
  $('status').classList.toggle('error', error)
}

// Pages cannot set frame-ancestors via a meta policy. Only expose controls at the top level.
if (window === window.top) {
  document.querySelector('main').hidden = false
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null)
  if (adapter) {
    $('file').disabled = false
    status('Your file and prompts stay on this device.')
  } else {
    status('WebGPU unavailable. Try an up-to-date Chrome with graphics acceleration enabled on HTTPS or localhost.', true)
  }
}

function reset() {
  $('count').textContent = '0'
  $('output').textContent = ''
  $('first').textContent = $('rate').textContent = '—'
}
$('file').onchange = async () => {
  const file = $('file').files[0]
  if (!file) return
  $('file').disabled = $('run').disabled = true
  model?.gpu.close()
  model = null
  reset()
  $('memory').textContent = '—'
  try {
    model = await load(navigator.gpu, async () => new Uint8Array(await file.arrayBuffer()), status)
    $('memory').textContent = model.info.gpuBufferBytes.toLocaleString()
    status(`Ready · ${model.info.variant.toUpperCase()} · loaded in ${Math.round(model.info.loadMs)} ms`)
    $('run').disabled = false
  } catch (error) {
    status(error.message, true)
  } finally {
    $('file').value = ''
    $('file').disabled = false
  }
}
$('stop').onclick = () => controller?.abort()
document.querySelector('form').onsubmit = async event => {
  event.preventDefault()
  if (!model || controller) return
  reset()
  controller = new AbortController()
  $('file').disabled = $('run').hidden = true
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
    $('file').disabled = $('run').hidden = false
  }
}
