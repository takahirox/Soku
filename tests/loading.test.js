import assert from 'node:assert/strict'
import test from 'node:test'
import { early } from '../bench/loading/early.js'
import { summarize } from '../bench/loading/report.js'

test('failed read waits for and destroys a late device before retry', async () => {
  const pending = Promise.withResolvers()
  let closed = 0
  const api = { requestAdapter: async () => ({
    info: {}, requestDevice: () => pending.promise,
  }) }
  const attempt = early(api, async () => { throw Error('read failed') }, (_, read) => read())
  await new Promise(resolve => setImmediate(resolve))
  pending.resolve({
    limits: {}, addEventListener() {}, lost: new Promise(() => {}), destroy() { closed++ },
  })
  await assert.rejects(attempt, /read failed/)
  assert.equal(closed, 1)
})

test('adapter failure interrupts outstanding I/O without an unhandled rejection', async () => {
  await assert.rejects(early(null, signal => new Promise((_, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason))
  }), (_, read) => read()), /No WebGPU adapter/)
})

test('compare paired load times against the same round, excluding ties and warmup', () => {
  const pairs = [70, 1, 90, 35, 45, 60, 10].map((ready, i) => ({
    cached: { B: { ready }, base: { ready: (i + 1) * 10 } },
  }))
  const { cached } = summarize({ pairs })
  assert.deepEqual(cached.B.ready, { min: 1, median: 45, max: 90, wins: 4, deltaPct: 12.5 })
  assert.throws(() => summarize({ pairs: pairs.slice(1) }))
})

test('streaming bounds and privacy options apply even without Content-Length', async t => {
  const { download } = await import('../web/download.js')
  const checkpoint = { url: 'https://huggingface.co/test', bytes: 4 }
  const signal = new AbortController().signal
  let length
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, checkpoint.url)
    assert.deepEqual(options, {
      method: 'GET', mode: 'cors', credentials: 'omit', referrerPolicy: 'no-referrer', cache: 'no-store', signal,
    })
    return new Response(new ReadableStream({
      start(controller) {
        controller.enqueue(new Uint8Array(2))
        controller.enqueue(new Uint8Array(length - 2))
        controller.close()
      },
    }))
  })
  for (length of [3, 4, 5]) {
    const progress = []
    const attempt = download(checkpoint, signal, bytes => progress.push(bytes))
    if (length === 4) assert.equal((await attempt).length, length)
    else await assert.rejects(attempt, length < 4 ? /Incomplete model/ : /exceeds/)
    assert.deepEqual(progress, length > 4 ? [0, 2, null] : [0, 2, length, null])
  }
})
