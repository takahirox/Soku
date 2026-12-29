import { createHash } from 'node:crypto'
import { createReadStream, existsSync, mkdirSync, renameSync, rmSync, statSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { filesFor } from '../src/artifacts.js'

mkdirSync('models', { recursive: true })
for (const variant of process.argv.length > 2 ? process.argv.slice(2) : ['q4_0', 'fp16']) {
  for (const { name, url, sha256, bytes } of filesFor(variant)) {
    const path = 'models/' + name
    const download = !existsSync(path)
    const input = download ? path + '.' + process.pid + '.part' : path
    try {
      const start = performance.now()
      if (download) {
        console.error('Downloading', name)
        execFileSync('curl', ['-fsSL', '--retry', '2', '-o', input, url])
      }
      const verify = performance.now()
      if (bytes && statSync(input).size !== bytes) throw Error('Incorrect size for ' + name)
      const hash = createHash('sha256')
      for await (const chunk of createReadStream(input)) hash.update(chunk)
      if (hash.digest('hex') !== sha256) throw Error('SHA-256 mismatch for ' + name)
      if (download) renameSync(input, path)
      console.log(JSON.stringify({ name, sha256, bytes, downloadMs: download ? verify - start : null,
        verifyMs: performance.now() - verify }))
    } finally {
      if (download) rmSync(input, { force: true })
    }
  }
}
