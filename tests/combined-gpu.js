import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import { api } from '../src/native.js'
import { withChrome } from '../bench/compare/session.js'
import { verify } from './combined.js'

const products = process.argv.includes('--products')
const dawn = await verify(api, products)
console.log('Dawn combined operators', dawn.records.length)
if (process.argv.includes('--browser')) {
  await withChrome(new Map(), async (browser, origin) => {
    const page = await browser.newPage()
    await page.goto(origin)
    const chrome = await page.evaluate(async flag => (await import('/previous.js')).verify(navigator.gpu, flag), products)
    for (const result of [chrome, dawn]) assert.equal(result.records.length, products ? 48 : 18)
    const revision = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
    await mkdir('artifacts', { recursive: true })
    await writeFile(products ? 'artifacts/products-operators.json' : 'artifacts/combined-operators.json',
      JSON.stringify({ revision, browser: browser.version(), chrome, dawn }, null, 2) + '\n')
    console.log('Chrome combined operators', chrome.records.length)
  }, 'tests/combined.js')
}
