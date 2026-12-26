import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import { api } from '../src/native.js'
import { withChrome } from '../bench/compare/session.js'
import { verify } from './epilogue.js'

const dawn = await verify(api)
await withChrome(new Map(), async (browser, origin) => {
  const page = await browser.newPage()
  await page.goto(origin)
  const chrome = await page.evaluate(async () => (await import('/previous.js')).verify(navigator.gpu))
  assert.equal(chrome.records.length, dawn.records.length)
  const revision = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
  await mkdir('artifacts', { recursive: true })
  await writeFile('artifacts/epilogue-operators.json', JSON.stringify({ revision, browser: browser.version(), chrome, dawn }) + '\n')
  console.log('Epilogue operators on each backend', dawn.records.length)
}, 'tests/epilogue.js')
