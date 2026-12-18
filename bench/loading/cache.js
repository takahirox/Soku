// Candidate A. The benchmark exports the existing bounded transfer unchanged.
import { cacheName, download, modelSize, unavailable } from '../../web/checkpoint.js'
import { IntegrityError, load } from '../../src/model.js'

export { modelSize }

const staging = cacheName + '.part'

async function remove(root, name) {
  try {
    await root.removeEntry(name)
    return true
  } catch (error) {
    if (error.name !== 'NotFoundError') throw error
    return false
  }
}

export function clearCache() {
  return navigator.locks.request(cacheName, async () => {
    const root = await navigator.storage.getDirectory()
    await remove(root, staging)
    return remove(root, cacheName)
  })
}

async function persist(root, bytes, signal, notice) {
  let writer
  try {
    const handle = await root.getFileHandle(staging, { create: true })
    writer = await handle.createWritable()
    // Bound any browser snapshot of a BufferSource. Each view shares the GGUF.
    const chunk = 8 * 1024 * 1024
    for (let i = 0; i < bytes.length; i += chunk) {
      signal.throwIfAborted()
      await writer.write(bytes.subarray(i, i + chunk))
    }
    await writer.close()
    writer = null
    if ((await handle.getFile()).size !== modelSize) throw Error('Incomplete write')
    signal.throwIfAborted()
    await handle.move(cacheName)
  } catch {
    await writer?.abort().catch(() => {})
    await remove(root, staging).catch(() => {})
    notice(unavailable)
    return
  }
  notice('Model saved in this browser. The browser may evict it.')
}

// Keep the origin lock through commit even when the caller already has a
// model. A new document can discard an interrupted tab's unpublished file.
export function loadQ4(api, { signal, status, progress, notice }) {
  const ready = Promise.withResolvers()
  const hidden = new AbortController()
  const cancel = () => hidden.abort()
  window.addEventListener('pagehide', cancel)
  signal = AbortSignal.any([signal, hidden.signal])
  async function run(locked) {
    let root, cached = false, pending
    async function read(failure) {
      const stop = failure ? AbortSignal.any([signal, failure]) : signal
      status('Checking model cache…')
      try {
        if (!locked) throw Error('Cache lock unavailable')
        root = await navigator.storage.getDirectory()
        await remove(root, staging)
        const handle = await root.getFileHandle(cacheName)
        const file = await handle.getFile()
        cached = true
        status('Reading cached model…')
        if (file.size !== modelSize) throw new IntegrityError('Incorrect cached model size.')
        return new Uint8Array(await file.arrayBuffer())
      } catch (error) {
        if (error instanceof IntegrityError) throw error
        cached = false
        if (!root || error.name !== 'NotFoundError') {
          root = null
          notice(unavailable)
        }
      }
      stop.throwIfAborted()
      return download(stop, progress)
    }
    function onVerified(bytes) {
      signal.throwIfAborted()
      if (cached) return notice('Loaded from verified browser cache.')
      if (!root) return
      notice('Saving verified model…')
      pending = persist(root, bytes, signal, notice)
    }
    try {
      const model = await load(api, read, status, { expectedVariant: 'q4_0', onVerified })
      if (signal.aborted) {
        model.gpu.close()
        signal.throwIfAborted()
      }
      ready.resolve(model)
    } catch (error) {
      if (cached && error instanceof IntegrityError) {
        try {
          await remove(root, cacheName)
          notice('Invalid cached model removed. Click Load model to download again.')
        } catch {
          notice('Could not remove the damaged cache. Clear site data or choose a local file.')
        }
      }
      throw error
    } finally {
      await pending
    }
  }
  async function coordinate() {
    let acquired = false
    try {
      await navigator.locks.request(cacheName, { signal }, () => {
        acquired = true
        return run(true)
      })
    } catch (error) {
      if (acquired || signal.aborted) throw error
      // A browser storage policy can also deny access to Web Locks.
      await run(false)
    } finally {
      window.removeEventListener('pagehide', cancel)
    }
  }
  coordinate().catch(ready.reject)
  return ready.promise
}
