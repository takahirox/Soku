import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import { api } from '../../src/native.js'
import { withChrome } from '../compare/session.js'
import { operators } from './operators.js'

const revision = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
const dawn = await operators(api)
if (process.argv.includes('--native')) console.log('Attention operators passed on Dawn')
else await withChrome(new Map(), async (browser, origin) => {
  const page = await browser.newPage()
  await page.goto(origin)
  const chrome = await page.evaluate(async () => (await import('/previous.js')).operators(navigator.gpu))
  await mkdir('artifacts', { recursive: true })
  await writeFile('artifacts/attention-operators.json', JSON.stringify({ revision, browser: browser.version(), dawn, chrome }) + '\n')
  for (const result of [chrome, dawn]) for (const { rows, start, samples } of result['3b'].cases)
    if (samples.reference.ms) console.log(rows, start, ...Object.values(samples).map(s => s.median.toFixed(5)))
}, 'bench/attention/operators.js')
