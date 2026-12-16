import { readFile } from 'node:fs/promises'
import { parseArgs } from 'node:util'
import { api } from './native.js'
import { load, generate } from './model.js'

let model
try {
  const { values } = parseArgs({
    options: {
      model: { type: 'string' }, prompt: { type: 'string' },
      'max-new-tokens': { type: 'string', default: '64' },
      temperature: { type: 'string', default: '0' }, seed: { type: 'string', default: '42' },
    },
  })
  if (!values.model || !values.prompt)
    throw Error('Usage: soku --model FILE --prompt TEXT [--max-new-tokens 64] [--temperature 0] [--seed 42]')
  model = await load(api, () => readFile(values.model), console.error)
  const result = await generate(model, {
    prompt: values.prompt, maxNewTokens: Number(values['max-new-tokens']),
    temperature: Number(values.temperature), seed: Number(values.seed),
  }, text => process.stdout.write(text))
  process.stdout.write('\n')
  console.error(JSON.stringify({ runtime: process.version, ...result }))
} catch (error) {
  console.error('Soku:', error.message)
  process.exitCode = 1
} finally {
  model?.gpu.close()
}
