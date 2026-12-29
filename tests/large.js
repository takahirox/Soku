// Smoke the actual bundled UI and CLI, including split file selection,
// one-click caching, reload and cancellation. Run after npm run build.
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { writeFileSync } from 'node:fs'
import { checkpoints } from '../src/artifacts.js'
import { withDemo, openDemo } from './smoke.js'
import oracle from './oracle.json' with { type: 'json' }

const direct = process.argv.includes('--download')
const requested = process.argv.find(arg => arg.startsWith('--context='))?.slice('--context='.length)
const revision = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
const { prompt, promptIds } = oracle.q4_0
const selection = process.argv.filter(v => Object.hasOwn(checkpoints, v))
for (const variant of selection.length ? selection : ['3b', '7b', '14b']) {
  const { files, context: defaultContext } = checkpoints[variant]
  const context = requested ? Number(requested) : defaultContext
  const paths = files.map(f => 'models/' + f.name)
  const report = { revision, variant, context }
  function check(result) {
    assert.equal(result.variant, variant)
    assert.equal(result.context, context)
    assert.deepEqual(result.promptIds, promptIds)
    assert.equal(result.adapter.fallback, false)
    assert.equal(result.generated, 16)
    if (variant === '14b') assert.deepEqual(result.ids.slice(0, 8), [8420, 374, 279, 1760, 504, 220, 16, 311])
    if (variant === '7b') assert.deepEqual(result.ids.slice(0, 8), [16, 11, 220, 17, 11, 220, 18, 11])
    if (report.native) assert.deepEqual(result.ids, report.native.ids)
    if (report.browser) assert.deepEqual(result.ids, report.browser.result.ids)
    if (files.length > 1) assert.deepEqual(result.sha256, files.map(f => f.sha256))
  }
  if (!direct) {
    const result = spawnSync('dist/soku', ['--model', paths[0], '--prompt', prompt,
      '--max-new-tokens', '16', ...(requested ? ['--context', requested] : [])], { encoding: 'utf8' })
    assert.equal(result.status, 0, result.stderr.slice(-300))
    report.native = JSON.parse(result.stderr.trim().split('\n').at(-1))
    check(report.native)
    report.text = result.stdout.trim()
    assert.match(report.text, /1, 2|from 1 to 20/)
  }
  await withDemo('/Soku/', async (browser, url) => {
    const { page, requests, faults } = await openDemo(browser, url)
    report.chrome = direct ? browser.browser().version() : browser.version()
    report.profile = direct ? 'temporary disk' : 'private'
    page.setDefaultTimeout(1200000)
    for (const cached of direct ? [false, true] : [false]) {
      if (cached) await page.reload()
      if (variant !== '3b') await page.selectOption('#model', variant)
      if (requested) await page.selectOption('#context', requested)
      assert.equal(await page.inputValue('#context'), String(context))
      const before = requests.length
      const start = performance.now()
      if (direct) await page.click('#load')
      else await page.setInputFiles('#file', paths.toReversed())
      await page.waitForSelector('#load:enabled')
      const status = await page.textContent('#status')
      assert.match(status, /Ready/)
      const readyMs = performance.now() - start
      if (!direct || cached) assert.equal(requests.length, before)
      else for (const pin of files) assert.ok(requests.includes(pin.url))
      await page.evaluate(() => {
        window.results = []
        document.addEventListener('soku-result', e => results.push(e.detail))
      })
      await page.fill('#prompt', prompt)
      await page.fill('#max', '128')
      await page.click('#run')
      await page.waitForFunction(() => Number(document.querySelector('#count').textContent) >= 2)
      await page.click('#stop')
      await page.waitForFunction(() => results.length === 1)
      assert.equal(await page.evaluate(() => results[0].reason), 'stopped')
      await page.fill('#max', '16')
      await page.click('#run')
      await page.waitForFunction(() => results.length === 2)
      const result = await page.evaluate(() => results[1])
      check(result)
      const text = (await page.textContent('#output')).trim()
      assert.match(text, /1, 2|from 1 to 20/)
      if (report.text) assert.equal(text, report.text)
      report[cached ? 'cached' : 'browser'] = { readyMs, result }
    }
    assert.deepEqual(faults, [])
  }, direct)
  const suffix = requested ? '-' + context : ''
  writeFileSync(`artifacts/entry-${variant}-${direct ? 'download' : 'local'}${suffix}.json`, JSON.stringify(report) + '\n')
  console.log('PASS', variant, context, direct ? 'download and cache' : 'local and CLI')
}
