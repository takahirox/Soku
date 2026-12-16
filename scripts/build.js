import { build } from 'esbuild'
import { copyFile, chmod } from 'node:fs/promises'

await build({
  entryPoints: ['src/cli.js'], platform: 'node', format: 'esm', target: 'node26',
  bundle: true, external: ['webgpu'], banner: { js: '#!/usr/bin/env node' }, outfile: 'dist/soku',
})
await chmod('dist/soku', 0o755)
await build({
  entryPoints: ['web/app.js'], platform: 'browser', format: 'esm', target: 'es2022',
  bundle: true, outfile: 'dist/web/app.js',
})
for (const file of ['index.html', 'style.css']) await copyFile('web/' + file, 'dist/web/' + file)
