import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import { api } from '../src/native.js'
import { withChrome } from '../bench/compare/session.js'
import { verify } from './rope-operator.js'

await mkdir('artifacts', { recursive: true })
const revision = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
const dawn = await verify(api)
await withChrome(new Map(), async (browser, origin) => {
  const page = await browser.newPage()
  await page.goto(origin)
  const chrome = await page.evaluate(async () => (await import('/previous.js')).verify(navigator.gpu))
  const record = { revision, browser: browser.version(), dawn, chrome }
  await writeFile('artifacts/rope-operator.json', JSON.stringify(record, null, 2) + '\n')
  for (const backend of [chrome, dawn]) console.log(backend.adapter, backend.cases.map(c => c.errors))
}, 'tests/rope-operator.js')
