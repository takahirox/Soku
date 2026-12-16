import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'

// Only serve the browser build, even when weights live in the checkout.
export function serve(port) {
  const types = new Map([['/', 'text/html'], ['/app.js', 'text/javascript'], ['/style.css', 'text/css']])
  return createServer(async ({ url }, res) => {
    if (!types.has(url)) return res.writeHead(404).end()
    try {
      const bytes = await readFile('dist/web' + (url === '/' ? '/index.html' : url))
      res.writeHead(200, {
        'Content-Type': types.get(url) + '; charset=utf-8',
        'Content-Security-Policy': "default-src 'self'; connect-src 'none'; img-src data:; base-uri 'none'; frame-ancestors 'none'",
        'Cache-Control': 'no-store',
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
