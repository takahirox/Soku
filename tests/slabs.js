// Exercise the built entry points without passing a plan or live chunk override.
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { writeFileSync } from 'node:fs'
import { scalingProtocol } from '../bench/compare/protocol.js'
import { filename } from '../src/artifacts.js'
import { openDemo, withDemo } from './smoke.js'

const path = 'models/' + filename('3b')
const { long, short } = scalingProtocol('3').fixtures
const cli = spawnSync('dist/soku', ['--model', path, '--prompt', long.prompt, '--max-new-tokens', '17'],
  { encoding: 'utf8' })
assert.equal(cli.status, 0, cli.stderr)
const native = JSON.parse(cli.stderr.trim().split('\n').at(-1))

function check(result, length, budget) {
  assert.equal(result.adapter.fallback, false)
  assert.equal(result.variant, '3b')
  assert.equal(result.promptTokens, length)
  assert.equal(result.generated, budget)
  assert.equal(result.reason, 'length')
  assert.equal(result.batchPlan.prune, true)
  assert.equal(result.batchPlan.gate.tile.rows, 64)
  assert.equal(result.batchPlan.down.tile.rows, 64)
  for (const key of ['qkvTile', 'outputTile'])
    assert.deepEqual(result.batchPlan[key], { rows: 32, channels: 32, depth: 64, lanes: 128, fma: true, bytes: 8192 })
  assert.equal(result.batchPlan.attention, 'pair32')
  assert.equal(result.batchPlan.attentionMinRows, 64)
  assert.equal(result.batchPlan.shortAttention, 'combined')
  assert.equal(result.dispatches['batch.kv'], result.prefillSubmissions)
  assert.equal(result.dispatches['batch.q'], 1)
  assert.equal(result.batchPlan.capacity, 128)
  assert.equal(result.batchPlan.chunk, 128)
  assert.equal(result.epilogueFallback, undefined)
  assert.equal(result.prefillSubmissions, Math.ceil(length / 128))
  assert.equal(result.submissions, result.prefillSubmissions + budget - 1)
}
check(native, 225, 17)

await withDemo('/Soku/', async (browser, url) => {
  const { page, faults } = await openDemo(browser, url)
  assert.equal(await page.inputValue('#model'), '3b')
  await page.setInputFiles('#file', path)
  await page.waitForSelector('#load:enabled')
  assert.match(await page.textContent('#status'), /Ready .*3B/)
  await page.evaluate(() => {
    window.results = []
    document.addEventListener('soku-result', e => window.results.push(e.detail))
  })
  const results = []
  for (const length of [42, 64, 65, 127, 128, 129, 225, 480, 511]) {
    const budget = length === 511 ? 1 : 17
    const prompt = length === 42 ? short.prompt : long.prompt.replace(' apple'.repeat(178), ' apple'.repeat(length - 47))
    await page.fill('#prompt', prompt)
    await page.fill('#max', String(budget))
    await page.click('#run')
    await page.waitForFunction(i => window.results.length > i || document.querySelector('#status.error'), results.length)
    const result = await page.evaluate(() => window.results.at(-1))
    check(result, length, budget)
    if (length === 225) assert.deepEqual(result.ids, native.ids)
    results.push(result)
  }
  assert.deepEqual(faults, [])
  const revision = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
  writeFileSync('artifacts/slabs-entry.json', JSON.stringify({ revision, chrome: browser.version(), native, results }) + '\n')
})
