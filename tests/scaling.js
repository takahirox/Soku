import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFile, writeFile, mkdtemp, unlink, rmdir } from 'node:fs/promises'
import { filename, sizes, variantFor } from '../src/artifacts.js'
import { api } from '../src/native.js'
import * as runtime from '../src/model.js'
import { withChrome } from '../bench/compare/session.js'
import { finalists } from '../bench/mixed/plans.js'
import { scalingProtocol } from '../bench/compare/protocol.js'

// Playwright serializes this function. Run the same checks with the bundled
// browser module and the native module, returning only bounded diagnostics.
async function exercise({ variant, fixture, steps, plans, longIds, extras, rope }, native) {
  const { load, generate, sampler } = native?.runtime ?? await import('/soku.js')
  const read = native?.read ?? (async path => new Uint8Array(await (await fetch(path)).arrayBuffer()))
  const api = native?.api ?? navigator.gpu
  const open = (prefillPlan, source = api) => load(source, () => read('/model.gguf'), undefined,
    { expectedVariant: variant, prefillPlan })
  const model = await open(plans && !extras ? { tile: 4, capacity: 32 } : { tile: 16, capacity: 64 })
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
    function verifyStep(prediction, i) {
      const [id, margin] = steps[i]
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
      let best = -Infinity, second = -Infinity, winner = -1
      for (let j = 0; j < n; j++) {
        const value = fp32[i * n + j]
        if (value > best) {
          second = best
          best = value
          winner = j
        } else second = Math.max(second, value)
      }
      check(best - second <= 1 || greedy === winner, 'FP32 high-margin mismatch')
      return { ...result, fp32Greedy: winner, fp32Margin: best - second }
    }
    const decisions = [], batchLogits = []
    for (const [i, [id]] of steps.entries()) {
      batchLogits.push(prediction)
      decisions.push(verifyStep(prediction, i))
      if (i + 1 < steps.length) prediction = await forward(id, promptIds.length + i, true)
    }
    check(decisions.filter(r => r.fp32Margin > 1).length >= 3, 'Too few FP32 decisions')
    function measure(actual, expected, half) {
      check(actual.length === 151936 && expected.length === actual.length, 'Incomplete comparison')
      let max = 0, squares = 0, second = -Infinity
      const greedy = sample(actual), winner = sample(expected)
      for (let j = 0; j < actual.length; j++) {
        const error = Math.abs(actual[j] - expected[j])
        max = Math.max(max, error)
        squares += error * error
        if (j !== winner) second = Math.max(second, expected[j])
      }
      const margin = expected[winner] - second
      const rms = Math.sqrt(squares / actual.length)
      const pass = (half ? rms <= 0.1 && max <= 0.5 : max <= 0.001) &&
        (margin <= 1 || greedy === winner)
      return { max, rms, greedy, winner, margin, pass }
    }
    // Match complete vectors on identical prefixes, independently of
    // the mixed-vs-oracle tolerance. D is the unforced production path.
    const baseline = new Map()
    function match(arm, key, vector) {
      if (!rope || arm === 'F') return
      if (arm === 'D') {
        baseline.set(key, vector)
        return
      }
      const control = baseline.get(key)
      check(control?.length === 151936 && vector.length === control.length, 'Missing baseline ' + key)
      for (let j = 0; j < vector.length; j++)
        if (!Number.isFinite(vector[j]) || vector[j] !== control[j]) throw Error('RoPE changed ' + key + ' logit ' + j)
      return 0
    }
    async function quality(candidate, half, arm) {
      const results = []
      for (const { prompt, ids, route, continuation } of extras) {
        check(String(candidate.tokens.encode(prompt)) === String(ids), 'Oracle prompt mismatch')
        const bytes = await read(route)
        const values = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4)
        check(values.length === continuation.length * 151936, 'Incomplete additional logits')
        let prediction = await candidate.prefill(ids)
        const comparisons = []
        for (const [i, id] of continuation.entries()) {
          const comparison = measure(prediction, values.subarray(i * 151936, (i + 1) * 151936), half)
          check(id === comparison.winner, 'Oracle ID mismatch')
          if (rope) comparison.productionDelta = match(arm, route + '/' + i, prediction)
          comparisons.push(comparison)
          if (i + 1 < continuation.length) prediction = await candidate.forward(id, ids.length + i, true)
        }
        let text = ''
        const result = await generate(candidate, { prompt, maxNewTokens: 24 }, piece => { text += piece })
        if (arm === 'B' && rope) {
          const prior = trials.find(t => t.arm === 'D').quality.find(q => q.route === route)
          check(String(prior.ids) === String(result.ids) && prior.text === text, 'Changed generation')
        }
        results.push({ route, comparisons, ids: result.ids, text })
      }
      return results
    }
    const trials = [], recoveries = []
    if (plans) {
      function compare(a, b) {
        check(a.length === 151936 && a.length === b.length, 'Incomplete comparison')
        let max = 0
        for (let j = 0; j < a.length; j++) max = Math.max(max, Math.abs(a[j] - b[j]))
        check(max <= 0.001, 'Logit error ' + max)
        return max
      }
      const edge = [...longIds, ...longIds, ...longIds.slice(0, 61)]
      const capacity = plans.at(-1).capacity
      const lengths = new Set([33, capacity - 1, capacity, capacity + 1, 225, 480, 511])
      const cases = [...lengths].filter(n => n <= 511).map(n => edge.slice(0, n))
      const references = []
      for (const ids of cases) {
        const initial = await prefill(ids)
        const next = await forward(steps[0][0], ids.length, true)
        references.push({ initial, next })
      }
      for (const prefillPlan of plans) {
        const production = prefillPlan.arm === 'D'
        const candidate = await open(production ? undefined : prefillPlan)
        try {
          const { gpu, prefill, forward } = candidate
          let prediction = await prefill(promptIds)
          const fresh = prediction
          const effective = gpu.batchPlan
          check(effective.tile === prefillPlan.tile && effective.capacity === prefillPlan.capacity &&
            !gpu.batchFallback, 'Unexpected fallback')
          const { arm, ropeTable } = prefillPlan
          if (rope) check(Boolean(ropeTable) === Boolean(effective.ropeTable) && !gpu.ropeFallback &&
            (gpu.dispatches['rope.init'] ?? 0) === Number(Boolean(ropeTable)), 'Wrong RoPE path')
          const half = Boolean(prefillPlan.half)
          if (extras) check(JSON.stringify(effective.shapes) === JSON.stringify(prefillPlan.shapes) &&
            effective.half === prefillPlan.half && effective.reuse === prefillPlan.reuse, 'Wrong geometry')
          const errors = []
          for (const [i, [id]] of steps.entries()) {
            const productionDelta = match(arm, 'count/' + i, prediction)
            if (half) errors.push(measure(prediction, fp32.subarray(i * 151936, (i + 1) * 151936), true))
            else {
              const baselineDelta = compare(prediction, batchLogits[i])
              errors.push({ ...verifyStep(prediction, i), baselineDelta })
            }
            if (rope) errors.at(-1).productionDelta = productionDelta
            if (i + 1 < steps.length) prediction = await forward(id, promptIds.length + i, true)
          }
          const boundaries = []
          for (const [index, ids] of cases.entries()) {
            const initial = await prefill(ids)
            const next = await forward(steps[0][0], ids.length, true)
            const ref = references[index]
            const productionDelta = rope && {
              prefill: match(arm, 'prefill/' + ids.length, initial),
              decode: match(arm, 'decode/' + ids.length, next),
            }
            const delta = half ? (a, b) => measure(a, b, true) : compare
            boundaries.push({ productionDelta, length: ids.length, prefill: delta(initial, ref.initial), decode: delta(next, ref.next) })
          }
          // Re-evaluate row 32 after changing only later rows of a slab.
          const prefix = await forward(edge[32], 32, true)
          await prefill(edge.map((id, i) => i > 32 ? 17 : id))
          check(compare(prefix, await forward(edge[32], 32, true)) === 0, 'Future-token leak')
          if (extras) {
            const controller = new AbortController()
            const submit = gpu.submit.bind(gpu)
            gpu.submit = encoder => { submit(encoder); controller.abort() }
            check(await prefill(edge, controller.signal) === undefined, 'Expected cancellation')
            gpu.submit = submit
            check(compare(await prefill(promptIds), fresh) === 0, 'Reset mismatch')
          }
          if (rope) check((gpu.dispatches['rope.init'] ?? 0) === Number(Boolean(ropeTable)), 'Rebuilt table')
          trials.push({ arm, effective, production, errors, boundaries, quality: extras && await quality(candidate, half, arm) })
        } finally { candidate.gpu.close() }
      }
      async function verifyRecovery(candidate, reason) {
        let prediction = await candidate.prefill(promptIds)
        const { batchPlan, batchFallback } = candidate.gpu
        check(batchFallback?.includes(reason) && batchPlan.tile === (extras ? 16 : 4) &&
          batchPlan.capacity === (extras ? 64 : 32) && !batchPlan.shapes, 'Expected baseline recovery')
        const errors = []
        for (const [i, [id]] of steps.entries()) {
          errors.push({ ...verifyStep(prediction, i), baselineDelta: compare(prediction, batchLogits[i]) })
          if (i + 1 < steps.length) prediction = await candidate.forward(id, promptIds.length + i, true)
        }
        recoveries.push({ batchPlan, batchFallback, errors })
      }
      if (extras) {
        const masked = await open(undefined, {
          async requestAdapter(options) {
            const adapter = await api.requestAdapter(options)
            return { info: adapter.info, features: new Set(), requestDevice(descriptor) {
              check(!descriptor.requiredFeatures, 'Requested unavailable feature')
              return adapter.requestDevice(descriptor)
            } }
          },
        })
        try { await verifyRecovery(masked, 'Unsupported') }
        finally { masked.gpu.close() }
      }
      if (rope) {
        const retry = await open(plans.at(-1))
        try {
          const { gpu } = retry
          const original = gpu.kernel.bind(gpu)
          gpu.kernel = (...args) => {
            if (args[0] === 'rope.lookup') throw Error('Injected lookup failure')
            return original(...args)
          }
          const fresh = await retry.prefill(promptIds)
          check(gpu.ropeFallback?.includes('Injected') && !gpu.batchFallback && !gpu.batchPlan.ropeTable &&
            gpu.batchPlan.half && !gpu.dispatches['rope.init'], 'Failed to recover trig graph')
          const productionDelta = match('B', 'count/0', fresh)
          recoveries.push({ productionDelta, batchPlan: gpu.batchPlan, ropeFallback: gpu.ropeFallback })
        } finally { retry.gpu.close() }
      }
      const retry = await open(extras ? undefined : plans.at(-1))
      try {
        const original = retry.gpu.kernel.bind(retry.gpu)
        let inject = true
        retry.gpu.kernel = (...args) => {
          if (inject && args[0] === 'gather.q4_0') {
            inject = false
            throw Error('Injected candidate failure')
          }
          return original(...args)
        }
        await verifyRecovery(retry, 'Injected')
      } finally { retry.gpu.close() }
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
    return { info, decisions, trials, recoveries, first, stopped, reset: true }
  } finally { model.gpu.close() }
}

const args = process.argv.slice(2)
let plans
const rope = args[0] === '--rope'
const mixed = rope || args[0] === '--mixed'
if (mixed) {
  args.shift()
}
if (args[0] === '--tiles') {
  args.shift()
  const [tile, capacity] = args.splice(0, 2).map(Number)
  assert.ok([8, 16, 32].includes(tile) && [64, 128, 256, 512].includes(capacity))
  plans = [{ tile, capacity: 32 }, { tile: 4, capacity }, { tile, capacity }]
}
const selected = args.length ? args : sizes
for (const size of selected) {
  if (rope) {
    const { A, D } = finalists(size)
    plans = [{ arm: 'F', ...A, ropeTable: true }, { arm: 'D', ...D }, { arm: 'B', ...D, ropeTable: true }]
  } else if (mixed) plans = Object.entries(finalists(size)).map(([arm, plan]) => ({ arm, ...plan }))
  const variant = variantFor(size)
  const fixture = scalingProtocol(size).fixtures.short
  const files = new Map([['/model.gguf', 'models/' + filename(variant)], ['/logits', 'artifacts/' + variant + '.f32']])
  const extras = mixed ? [] : undefined
  function reference(path, flag, route, promptText = fixture.prompt, count) {
    const output = execFileSync('artifacts/reference', [path, promptText, flag, files.get(route), ...count ? [String(count)] : []],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })
    const [prompt, ...rows] = output.split('IDS ')[1].trim().split('\n')
    const numbers = line => line.split(' ').map(Number)
    if (count) extras.push({ prompt: promptText, ids: numbers(prompt), route,
      continuation: rows.map(row => numbers(row)[0]) })
    else assert.deepEqual(numbers(prompt), fixture.promptIds)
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
    if (mixed) {
      const prompts = [
        '日本の首都はどこですか？',
        'What is 17 plus 26? Answer with a number.',
        'Explain why ice floats in one sentence.',
        'Read the list and name the final color. ' + 'red blue green '.repeat(80) + 'purple',
        scalingProtocol(size).fixtures.long.prompt,
      ]
      for (const [i, prompt] of prompts.entries()) {
        const route = '/extra-' + i
        files.set(route, 'artifacts/' + variant + '-extra-' + i + '.f32')
        reference(full, '--fp32-logits', route, prompt, 4)
      }
    }
    assert.deepEqual(control.map(s => s[0]), steps.map(s => s[0]), 'Different oracle prefixes')
  } finally {
    await unlink(full).catch(error => { if (error.code !== 'ENOENT') throw error })
    await rmdir(directory)
  }
  assert.equal(steps.length, 16)
  assert.ok(steps.filter(([, margin]) => margin > 1).length >= 3)
  const input = { variant, fixture, steps, plans, extras, rope, longIds: scalingProtocol(size).fixtures.long.promptIds }
  const dawn = await exercise(input, { api, runtime, read: path => readFile(files.get(path)) })
  await withChrome(files, async (browser, origin) => {
    const page = await browser.newPage()
    await page.goto(origin)
    const chrome = await page.evaluate(exercise, input)
    assert.deepEqual(chrome.first, dawn.first)
    const record = { revision: execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
      browser: browser.version(), oracle: 'llama.cpp bb4caa754', fixture, extras, dawn, chrome }
    await writeFile((rope ? 'artifacts/rope-scaling-' : mixed ? 'artifacts/mixed-scaling-' : plans ? 'artifacts/tiles-scaling-' : 'artifacts/scaling-') + size + '.json', JSON.stringify(record, null, 2) + '\n')
    if (mixed) for (const backend of [chrome, dawn]) for (const trial of backend.trials) {
      const results = [...trial.errors, ...trial.quality.flatMap(q => q.comparisons),
        ...trial.boundaries.flatMap(b => [b.prefill, b.decode])]
      const failed = results.filter(r => r.pass === false)
      if (failed.length) {
        console.error('Rejected', size, trial.effective, failed.length, failed[0])
        process.exitCode = 1
      }
    }
    for (const [name, result] of Object.entries({ chrome, dawn }))
      console.log(size, name, result.first.text, 'maximum direct and FP32 errors',
        ...['max', 'fp32Max'].map(key => Math.max(...result.decisions.map(s => s[key]))))
  })
}
