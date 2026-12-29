import { download, unavailable } from './download.js'
import { IntegrityError, load } from '../src/model.js'

function names({ sha256 }) {
  const cacheName = `soku-${sha256}.gguf`
  return { cacheName, staging: cacheName + '.part' }
}

async function remove(root, name) {
  try {
    await root.removeEntry(name)
    return true
  } catch (error) {
    if (error.name !== 'NotFoundError') throw error
    return false
  }
}

export async function clearCache(checkpoint) {
  if (checkpoint.files?.length > 1) {
    return navigator.locks.request(checkpoint.variant, async () => {
      const root = await navigator.storage.getDirectory()
      let found = false
      for (const pin of checkpoint.files) {
        const { cacheName, staging } = names(pin)
        await remove(root, staging)
        found = await remove(root, cacheName) || found
      }
      return found
    })
  }
  const { cacheName, staging } = names(checkpoint)
  return navigator.locks.request(cacheName, async () => {
    const root = await navigator.storage.getDirectory()
    await remove(root, staging)
    return remove(root, cacheName)
  })
}

async function persist(root, checkpoint, bytes, signal, notice) {
  const { cacheName, staging } = names(checkpoint)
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
    if ((await handle.getFile()).size !== checkpoint.bytes) throw Error('Incomplete write')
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
export function loadQ4(api, checkpoint, { signal, status, progress, notice, context }) {
  if (checkpoint.files?.length > 1)
    return loadSplit(api, checkpoint, { signal, status, progress, notice, context })
  const { cacheName, staging } = names(checkpoint)
  status('Checking model cache…')
  const ready = Promise.withResolvers()
  const hidden = new AbortController()
  const cancel = () => hidden.abort()
  window.addEventListener('pagehide', cancel)
  signal = AbortSignal.any([signal, hidden.signal])

  async function run(locked) {
    let root, cached = false, pending
    async function read() {
      try {
        if (!locked) throw Error('Cache lock unavailable')
        root = await navigator.storage.getDirectory()
        await remove(root, staging)
        const handle = await root.getFileHandle(cacheName)
        cached = true
        const file = await handle.getFile()
        status('Reading cached model…')
        if (file.size !== checkpoint.bytes) throw new IntegrityError('Incorrect cached model size.')
        const bytes = new Uint8Array(await file.arrayBuffer())
        signal.throwIfAborted()
        return bytes
      } catch (error) {
        if (cached) throw error
        if (!root || error.name !== 'NotFoundError') {
          root = null
          notice(unavailable)
        }
      }
      signal.throwIfAborted()
      return download(checkpoint, signal, progress)
    }

    function onVerified(bytes) {
      signal.throwIfAborted()
      if (cached) return notice('Loaded from verified browser cache.')
      if (!root) return
      notice('Saving verified model…')
      pending = persist(root, checkpoint, bytes, signal, notice)
    }

    try {
      const model = await load(api, read, status, { expectedVariant: checkpoint.variant, onVerified, signal, context })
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

// Split downloads require disk staging. Hold the lock until upload finishes
// because moving an OPFS file can invalidate its outstanding File snapshots.
async function loadSplit(api, checkpoint, { signal, status, progress, notice, context }) {
  if (!navigator.locks || !navigator.storage?.getDirectory)
    throw Error('Browser storage unavailable. Select all local GGUF shards.')
  const hidden = new AbortController()
  const cancel = () => hidden.abort()
  window.addEventListener('pagehide', cancel)
  signal = AbortSignal.any([signal, hidden.signal])
  try {
    return await navigator.locks.request(checkpoint.variant, { signal }, async () => {
      const root = await navigator.storage.getDirectory()
      const staged = []
      const files = []
      let model
      try {
        for (const [i, pin] of checkpoint.files.entries()) {
          signal.throwIfAborted()
          const { cacheName, staging } = names(pin)
          await remove(root, staging)
          try {
            const file = await (await root.getFileHandle(cacheName)).getFile()
            if (file.size === pin.bytes) {
              files.push(file)
              continue
            }
            await remove(root, cacheName)
          } catch (error) {
            if (error.name !== 'NotFoundError') throw error
          }
          const handle = await root.getFileHandle(staging, { create: true })
          staged.push({ handle, cacheName, staging })
          const writer = await handle.createWritable()
          try {
            await download(pin, signal, n => progress(n, pin, i), writer)
            await writer.close()
          } catch (error) {
            await writer.abort().catch(() => {})
            throw error
          }
          files.push(await handle.getFile())
        }
        model = await load(api, () => files, status, {
          signal, context, expectedVariant: checkpoint.variant,
          invalid: pin => remove(root, names(pin).cacheName),
        })
        for (const { handle, cacheName } of staged) {
          signal.throwIfAborted()
          await handle.move(cacheName)
        }
        signal.throwIfAborted()
        notice(staged.length ? 'Verified shards saved in this browser.' : 'Loaded from verified browser cache.')
        return model
      } catch (error) {
        model?.gpu.close()
        if (error.name === 'QuotaExceededError') throw Error('Insufficient browser storage. Select local shards.')
        throw error
      } finally {
        for (const { staging } of staged) await remove(root, staging).catch(() => {})
      }
    })
  } finally {
    window.removeEventListener('pagehide', cancel)
  }
}
