import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'

const localHeaders = {
  'Content-Security-Policy': "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; connect-src https://huggingface.co https://us.aws.cdn.hf.co; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
  'Cache-Control': 'no-store',
}

// Only serve the browser build, even when weights live in the checkout.
export function serve(port, base = '/', headers = localHeaders) {
  const types = new Map([['', 'text/html'], ['app.js', 'text/javascript'], ['style.css', 'text/css']])
  return createServer(async ({ url }, res) => {
    const file = url.slice(base.length)
    if (!url.startsWith(base) || !types.has(file)) return res.writeHead(404).end()
    try {
      const bytes = await readFile('dist/web/' + (file || 'index.html'))
      res.writeHead(200, {
        'Content-Type': types.get(file) + '; charset=utf-8',
        ...headers,
      }).end(bytes)
    } catch {
      res.writeHead(500).end('Run npm run build first')
    }
  }).listen(port, '127.0.0.1')
}

if (import.meta.main) {
  serve(8080)
  console.log('Soku at http://127.0.0.1:8080')
}
