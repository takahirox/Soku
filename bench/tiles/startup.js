// Alternate fresh devices to check load-order effects separately from warm TTFT.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFile, writeFile } from 'node:fs/promises'
import { filename } from '../../src/artifacts.js'
import { api } from '../../src/native.js'
import * as runtime from '../../src/model.js'
import { withChrome } from '../compare/session.js'
import { scalingProtocol } from '../compare/protocol.js'
import { precisionArms } from './precision.js'

async function measure({ A, B, fixture }, native) {
  const { load, generate } = native?.runtime ?? await import('/soku.js')
  const read = native?.read ?? (async () => new Uint8Array(await document.querySelector('input').files[0].arrayBuffer()))
  const trials = []
  for (let round = 0; round < 8; round++) for (const arm of round % 2 ? ['P', 'A'] : ['A', 'P']) {
    const start = performance.now()
    let setup, readMs
    const model = await load(native?.api ?? navigator.gpu, async () => {
      const bytes = await read()
      readMs = performance.now() - start
      return bytes
    }, message => {
      if (message.startsWith('Compiling')) setup = performance.now()
    }, { expectedVariant: '3b', prefillPlan: arm === 'A' ? A : undefined })
    try {
      await model.gpu.device.queue.onSubmittedWorkDone()
      const ready = performance.now()
      const result = await generate(model, { prompt: fixture.prompt, maxNewTokens: fixture.budget }, () => {})
      const { batchPlan, ids, ttftMs, promptIds } = result
      const plan = arm === 'A' ? A : B
      if (model.info.adapter.fallback !== false || !batchPlan.half || !batchPlan.qkv ||
          batchPlan.ffn !== plan.ffn || batchPlan.attention !== plan.attention ||
          JSON.stringify(batchPlan.precision) !== JSON.stringify(plan.precision) ||
          result.batchFallback || result.prefillFallback || String(promptIds) !== String(fixture.promptIds) ||
          ids.length !== fixture.budget || String(ids) !== String(trials[0]?.ids ?? ids))
        throw Error('Unexpected startup path or continuation')
      trials.push({ round, arm, readMs, readyMs: ready - start, setupMs: ready - setup,
        batchSetupMs: model.gpu.batchSetupMs, ttftMs, ids, batchPlan, info: model.info })
    } finally { model.gpu.close() }
  }
  return trials
}

const git = (...args) => execFileSync('git', args, { encoding: 'utf8' }).trim()
assert.equal(git('status', '--porcelain', '--', 'src', 'bench', 'package*.json'), '')
const file = 'models/' + filename('3b')
const { A, B } = precisionArms('3')
const input = { A, B, fixture: scalingProtocol('3').fixtures.long }
const data = { revision: git('rev-parse', 'HEAD'), sourceTree: git('rev-parse', 'HEAD:src'), input }
await withChrome(new Map(), async (browser, origin) => {
  data.browser = browser.version()
  const page = await browser.newPage()
  await page.goto(origin)
  await page.evaluate(() => { document.body.innerHTML = '<input type=file>' })
  await page.setInputFiles('input', file)
  data.chrome = await page.evaluate(measure, input)
})
data.dawn = await measure(input, { api, runtime, read: () => readFile(file) })
assert.deepEqual(data.dawn.map(r => r.ids), data.chrome.map(r => r.ids))
for (const backend of ['chrome', 'dawn']) for (const arm of ['A', 'P']) {
  const rows = data[backend].filter(r => r.arm === arm)
  for (const key of ['readMs', 'readyMs', 'setupMs', 'batchSetupMs', 'ttftMs']) {
    const times = rows.map(r => r[key]).sort((a, b) => a - b)
    assert.ok(times.every(x => x > 0 && Number.isFinite(x)))
    console.log(backend, arm, key, (times[3] + times[4]) / 2, times[0], times.at(-1))
  }
}
await writeFile('artifacts/precision-startup.json', JSON.stringify(data, null, 2) + '\n')
