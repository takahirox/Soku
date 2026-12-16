import { filename, hashes } from '../src/artifacts.js'
import { IntegrityError, load } from '../src/model.js'

export const modelURL = 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/' + filename('q4_0')
export const modelSize = 428730208
const cacheName = `soku-${hashes.q4_0}.gguf`
const unavailable = 'Model cache unavailable or full. You may need to download again next time.'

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

async function download(signal, progress) {
  progress(0)
  try {
    const response = await fetch(modelURL, {
      method: 'GET', mode: 'cors', credentials: 'omit', referrerPolicy: 'no-referrer',
      cache: 'no-store', signal,
    })
    if (!response.ok) {
      await response.body?.cancel()
      throw Error(`Model request failed (HTTP ${response.status}).`)
    }
    if (!response.body) throw new IntegrityError('Empty model response.')
    // Bound the transfer even when the server omits Content-Length.
    const bytes = new Uint8Array(modelSize)
    let received = 0
    for await (const chunk of response.body) {
      if (received + chunk.length > modelSize) throw new IntegrityError('Model exceeds the expected size.')
      bytes.set(chunk, received)
      received += chunk.length
      progress(received)
    }
    signal.throwIfAborted()
    if (received !== modelSize)
      throw new IntegrityError(`Incomplete model. Received ${received} of ${modelSize} bytes.`)
    return bytes
  } catch (error) {
    signal.throwIfAborted()
    if (error instanceof TypeError) throw Error('Download failed. Check your connection and access to Hugging Face.')
    throw error
  } finally {
    progress(null)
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
