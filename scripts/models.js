import { createHash } from 'node:crypto'
import { createReadStream, existsSync, mkdirSync, renameSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { filename, hashes, source } from '../src/artifacts.js'

mkdirSync('models', { recursive: true })
for (const variant of process.argv.length > 2 ? process.argv.slice(2) : ['q4_0', 'fp16']) {
  const name = filename(variant)
  const path = 'models/' + name
  const download = !existsSync(path)
  const input = download ? path + '.part' : path
  if (download) {
    console.log('Downloading', name)
    execFileSync('curl', ['-fsSL', '--retry', '2', '-o', input,
      source(variant)])
  }
  const hash = createHash('sha256')
  for await (const chunk of createReadStream(input)) hash.update(chunk)
  const actual = hash.digest('hex')
  if (actual !== hashes[variant]) throw Error(`SHA-256 mismatch for ${input}: ${actual}`)
  if (download) renameSync(input, path)
  console.log(actual, path)
}
