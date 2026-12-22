import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFile, writeFile, mkdtemp, unlink, rmdir } from 'node:fs/promises'
import { filename, sizes, variantFor } from '../src/artifacts.js'
import { api } from '../src/native.js'
import * as runtime from '../src/model.js'
import { withChrome } from '../bench/compare/session.js'
import { scalingProtocol } from '../bench/compare/protocol.js'

// Playwright serializes this function. Run the same checks with the bundled
// browser module and the native module, returning only bounded diagnostics.
async function exercise({ variant, fixture, steps }, native) {
  const { load, generate, sampler } = native?.runtime ?? await import('/soku.js')
  const read = native?.read ?? (async path => new Uint8Array(await (await fetch(path)).arrayBuffer()))
  const model = await load(native?.api ?? navigator.gpu, () => read('/model.gguf'), undefined, { expectedVariant: variant })
  function check(ok, message) { if (!ok) throw Error(message) }
  try {
    const { info, gpu, forward, prefill } = model
    check(info.adapter.fallback === false && info.weightLayout === 'split' && prefill, 'Expected hardware and batching')
    const { prompt, promptIds } = fixture
    check(String(model.tokens.encode(prompt)) === String(promptIds), 'Unexpected input IDs')
    const reference = await read('/logits')
    const logits = new Float32Array(reference.buffer, reference.byteOffset, reference.length / 4)
    const expanded = await read('/expanded')
    const fp32 = new Float32Array(expanded.buffer, expanded.byteOffset, expanded.length / 4)
    check(fp32.length === logits.length, 'Incomplete FP32 reference')
    const sample = sampler(0, 42)
    const serial = []
    let prediction
    for (const [i, id] of promptIds.entries()) prediction = await forward(id, i, i === promptIds.length - 1)
    for (const [i, [id]] of steps.entries()) {
      serial.push(prediction)
      if (i + 1 < steps.length) prediction = await forward(id, promptIds.length + i, true)
    }
    prediction = await prefill(promptIds)
    const decisions = []
    for (const [i, [id, margin]] of steps.entries()) {
      const n = prediction.length
      check(n === 151936 && logits.length === n * steps.length, 'Incomplete logits')
      let max = 0, squares = 0, batchDelta = 0, fp32Max = 0, oracleDelta = 0
      for (let j = 0; j < n; j++) {
        const d = Math.abs(prediction[j] - logits[i * n + j])
        const control = fp32[i * n + j]
        oracleDelta = Math.max(oracleDelta, Math.abs(logits[i * n + j] - control))
        fp32Max = Math.max(fp32Max, Math.abs(prediction[j] - control), Math.abs(serial[i][j] - control))
        max = Math.max(max, d)
        squares += d * d
        batchDelta = Math.max(batchDelta, Math.abs(serial[i][j] - prediction[j]))
      }
      const rms = Math.sqrt(squares / n)
      const greedy = sample(prediction)
      const result = { id, margin, greedy, rms, max, batchDelta, oracleDelta, fp32Max,
        directWithinBounds: max <= 2 && rms <= 0.5 }
      check(Number.isFinite(rms) && max <= oracleDelta + 0.001 && fp32Max <= 0.001 && batchDelta <= 0.001 &&
        (result.directWithinBounds || (variant === '3b' && [3, 6].includes(i))) &&
        (margin <= 1 || (id === greedy && id === sample(serial[i]))), JSON.stringify(result))
      decisions.push(result)
      if (i + 1 < steps.length) prediction = await forward(id, promptIds.length + i, true)
    }
    async function stream(stop) {
      const controller = new AbortController()
      const pieces = []
      const summary = await generate(model, { prompt, maxNewTokens: 16 }, (text, id) => {
        pieces.push(text)
        if (stop && pieces.length === 3) controller.abort()
      }, controller.signal)
      const count = stop ? 3 : 16
      const { dispatches, prefillSubmissions } = summary
      check(summary.reason === (stop ? 'stopped' : 'length') && pieces.length === count &&
        summary.generated === count && summary.prefill === 'batch' && !summary.prefillFallback &&
        dispatches.attention === (prefillSubmissions + count - 1) * info.config.layers &&
        dispatches['ffn.swiglu'] === (count - 1) * info.config.layers &&
        dispatches['matvec.' + info.config.output] === count * 5 &&
        dispatches['greedy.final'] === count, 'Incomplete graph or stream')
      return { text: pieces.join(''), ids: summary.ids, dispatches }
    }
    const first = await stream(false)
    const stopped = await stream(true)
    const reset = await stream(false)
    check(first.text === '1, 2, 3, 4, 5, 6' && stopped.text === '1, ' &&
      JSON.stringify(first) === JSON.stringify(reset), 'Stream or reset mismatch')
    return { info, decisions, first, stopped, reset: true }
  } finally { model.gpu.close() }
}

const selected = process.argv.length > 2 ? process.argv.slice(2) : sizes
for (const size of selected) {
  const variant = variantFor(size)
  const fixture = scalingProtocol(size).fixtures.short
  const files = new Map([['/model.gguf', 'models/' + filename(variant)], ['/logits', 'artifacts/' + variant + '.f32']])
  function reference(path, flag, route) {
    const output = execFileSync('artifacts/reference', [path, fixture.prompt, flag, files.get(route)],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })
    const [prompt, ...rows] = output.split('IDS ')[1].trim().split('\n')
    const numbers = line => line.split(' ').map(Number)
    assert.deepEqual(numbers(prompt), fixture.promptIds)
    return rows.map(numbers)
  }
  const path = files.get('/model.gguf')
  execFileSync(process.execPath, ['scripts/models.js', variant], { stdio: 'inherit' })
  const steps = reference(path, '--logits', '/logits')
  // The direct GGUF CPU path may quantize activations. Independently
  // expand the same file with llama.cpp for a precision-matched control.
  files.set('/expanded', 'artifacts/' + variant + '-expanded.f32')
  const directory = await mkdtemp('artifacts/oracle-')
  const full = directory + '/model.gguf'
  try {
    execFileSync('llama-quantize', ['--allow-requantize', '--pure', path, full, 'F32'])
    const control = reference(full, '--fp32-logits', '/expanded')
    assert.deepEqual(control.map(s => s[0]), steps.map(s => s[0]), 'Different oracle prefixes')
  } finally {
    await unlink(full).catch(error => { if (error.code !== 'ENOENT') throw error })
    await rmdir(directory)
  }
  assert.equal(steps.length, 16)
  assert.ok(steps.filter(([, margin]) => margin > 1).length >= 3)
  const input = { variant, fixture, steps }
  const dawn = await exercise(input, { api, runtime, read: path => readFile(files.get(path)) })
  await withChrome(files, async (browser, origin) => {
    const page = await browser.newPage()
    await page.goto(origin)
    const chrome = await page.evaluate(exercise, input)
    assert.deepEqual(chrome.first, dawn.first)
    const record = { revision: execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
      browser: browser.version(), oracle: 'llama.cpp bb4caa754', fixture, dawn, chrome }
    await writeFile('artifacts/scaling-' + size + '.json', JSON.stringify(record, null, 2) + '\n')
    for (const [name, result] of Object.entries({ chrome, dawn }))
      console.log(size, name, result.first.text, 'maximum direct and FP32 errors',
        ...['max', 'fp32Max'].map(key => Math.max(...result.decisions.map(s => s[key]))))
  })
}
