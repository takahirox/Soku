import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import { api } from '../src/native.js'
import { withChrome } from '../bench/compare/session.js'
import { verify } from './combined.js'

const dawn = await verify(api)
console.log('Dawn combined operators', dawn.records.length)
if (process.argv.includes('--browser')) {
  await withChrome(new Map(), async (browser, origin) => {
    const page = await browser.newPage()
    await page.goto(origin)
    const chrome = await page.evaluate(async () => (await import('/previous.js')).verify(navigator.gpu))
    for (const result of [chrome, dawn]) assert.equal(result.records.length, 18)
    const revision = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
    await mkdir('artifacts', { recursive: true })
    await writeFile('artifacts/combined-operators.json',
      JSON.stringify({ revision, browser: browser.version(), chrome, dawn }, null, 2) + '\n')
    console.log('Chrome combined operators', chrome.records.length)
  }, 'tests/combined.js')
}
