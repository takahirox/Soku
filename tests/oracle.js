import { execFileSync } from 'node:child_process'
import { filename } from '../src/artifacts.js'

const english = 'Count from 1 to 20, separated by commas.'
const japanese = '日本の首都はどこですか？'

function run(variant, prompt) {
  const output = execFileSync('artifacts/reference', ['models/' + filename(variant), prompt],
    { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })
  const [formatted, rest] = output.split('IDS ')
  const [ids, ...steps] = rest.trim().split('\n')
  const numbers = line => line.split(' ').map(Number)
  return { prompt, formatted, promptIds: numbers(ids), steps: steps.map(numbers) }
}
console.log(JSON.stringify({
  revision: 'llama.cpp bb4caa754', q4_0: run('q4_0', english),
  fp16: run('fp16', english), japanese: run('q4_0', japanese),
}, null, 2))
