import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { basename } from 'node:path'
import { build } from 'esbuild'

export const base = 'e8da824a754be9c1fa7fc1a5d267431182145c42'

// Private bundles only. Fail on changed instrumentation points instead of
// silently collecting a different workload. Use the same markers in all arms.
export async function bundle(arm, browser) {
  const result = await build({
    entryPoints: [browser ? 'web/app.js' : 'src/model.js'],
    format: 'esm', bundle: true, write: false, target: 'es2022',
    plugins: [{ name: 'loading', setup(builder) {
      builder.onLoad({ filter: /\/(app|download|serial|checkpoint|model|gpu|qwen)\.js$/ }, async ({ path }) => {
        let contents = await readFile(path, 'utf8')
        function edit(from, to) {
          assert.equal(contents.split(from).length, 2, path + ' ' + from)
          contents = contents.replace(from, () => to)
        }
        const mark = (from, label) => edit(from, `performance.mark('${label}'); ${from}`)
        switch (basename(path)) {
          case 'app.js':
            // Keep the historical single-file manual control on the same
            // contiguous byte path as the serial and overlapping arms.
            edit('() => file, status', 'async () => new Uint8Array(await file[0].arrayBuffer()), status')
            if (!arm.includes('A')) edit("'./checkpoint.js'", "'../bench/loading/serial.js'")
            break
          case 'download.js':
            edit('fetch(modelURL,', "fetch('/' + modelURL.split('/').pop(),")
            edit('progress(received)', "if (received === modelSize) performance.mark('lastByte'); progress(received)")
            break
          case 'serial.js':
          case 'checkpoint.js':
            if (arm.includes('B')) {
              edit('async function read()', 'async function read(failure)')
              edit('return download(checkpoint, signal, progress)', `const stop = AbortSignal.any([signal, failure])
                stop.throwIfAborted()
                return download(checkpoint, stop, progress)`)
            }
            if (arm.includes('A')) {
              mark('const handle = await root.getFileHandle(staging, { create: true })\n    writer =', 'save')
              edit('await handle.move(cacheName)\n  } catch', "await handle.move(cacheName); performance.mark('commit')\n  } catch")
            } else {
              mark('const handle = await root.getFileHandle(cacheName, { create: true })', 'save')
              edit('await writer.close()', "await writer.close(); performance.mark('commit')")
            }
            break
          case 'model.js':
            if (arm.includes('B')) {
              edit('export async function load(api, read,', `
                import { early } from '../bench/loading/early.js'
                export function load(api, read, ...args) {
                  return early(api, read, (take, input) => loadCore(take, input, ...args))
                }
                async function loadCore(take, read,`)
              edit("await connect(api, half, variant === '3b' && Boolean(prefillPlan?.subgroups))", 'await take()')
            }
            mark('const bytes = await read()', 'read')
            mark('const digest = await', 'hash')
            mark('await onVerified?.(bytes)', 'verified')
            mark('parsed = parseGGUF(bytes)', 'parse')
            mark("status('Initializing WebGPU')", 'parsed')
            mark('const { forward, prefill, greedy, weightBytes, weightLayout }', 'upload')
            mark('const formats = {}', 'prepared')
            break
          case 'qwen.js':
            mark("status('Compiling WebGPU kernels')", 'setup')
            break
          case 'gpu.js':
            mark('const adapter = await', 'adapter')
            mark('let device', 'device')
            mark('const limits = device.limits', 'connected')
        }
        return { contents }
      })
    } }],
  })
  return result.outputFiles[0].text
}
