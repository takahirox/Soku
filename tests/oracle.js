import { execFileSync } from 'node:child_process'
import { filename } from '../src/artifacts.js'

const english = 'Count from 1 to 20, separated by commas.'
const japanese = '日本の首都はどこですか？'

function run(variant, prompt, ...options) {
  const output = execFileSync('artifacts/reference', ['models/' + filename(variant), prompt, ...options],
    { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })
  const [formatted, rest] = output.split('IDS ')
  const [ids, ...steps] = rest.trim().split('\n')
  const numbers = line => line.split(' ').map(Number)
  const fixture = { prompt, formatted, promptIds: numbers(ids) }
  if (steps.length) fixture.steps = steps.map(numbers)
  return fixture
}
const tags = count => 'Count these tags:\n' + '<tool_call></tool_call>\n'.repeat(count)
console.log(JSON.stringify({
  revision: 'llama.cpp bb4caa754', q4_0: run('q4_0', english),
  fp16: run('fp16', english), japanese: run('q4_0', japanese),
  toolCall: run('q4_0', 'What does <tool_call> mean?', '--tokenize-only'),
  repeatedTags: run('q4_0', tags(64)),
  nearSteps: run('q4_0', tags(149)).steps,
}, null, 2))
