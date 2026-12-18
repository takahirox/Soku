// Serial cache path from e8da824. Shares the real download and model loader.
import { cacheName, download, modelSize, unavailable } from '../../web/download.js'
import { IntegrityError, load } from '../../src/model.js'

export { modelSize }

export async function clearCache() {
  const root = await navigator.storage.getDirectory()
  try {
    await root.removeEntry(cacheName)
    return true
  } catch (error) {
    if (error.name === 'NotFoundError') return false
    throw error
  }
}

export async function loadQ4(api, { signal, status, progress, notice }) {
  let root, cached = false
  async function read() {
    status('Checking model cache…')
    try {
      root = await navigator.storage.getDirectory()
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
    return download(signal, progress)
  }

  async function onVerified(bytes) {
    if (cached) return notice('Loaded from verified browser cache.')
    if (!root) return
    status('Saving verified model…')
    try {
      const handle = await root.getFileHandle(cacheName, { create: true })
      // Changes to an origin-private file become visible only on successful close.
      const writer = await handle.createWritable()
      await writer.write(bytes)
      await writer.close()
      notice('Model saved in this browser. The browser may evict it.')
    } catch {
      // Creating a new handle can leave an empty file if the write failed.
      await clearCache().catch(() => {})
      notice(unavailable)
    }
  }

  try {
    return await load(api, read, status, { expectedVariant: 'q4_0', onVerified })
  } catch (error) {
    if (cached && error instanceof IntegrityError) {
      try {
        await clearCache()
        notice('Invalid cached model removed. Click Load model to download again.')
      } catch {
        notice('Could not remove the damaged cache. Clear site data or choose a local file.')
      }
    }
    throw error
  }
}
