import { filename, hashes } from '../src/artifacts.js'
import { IntegrityError } from '../src/model.js'

export const modelURL = 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/' + filename('q4_0')
export const modelSize = 428730208
export const cacheName = `soku-${hashes.q4_0}.gguf`
export const unavailable = 'Model cache unavailable or full. You may need to download again next time.'

export async function download(signal, progress) {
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
