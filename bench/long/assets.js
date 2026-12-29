import { prepare } from '../compare/assets.js'
import mlc from './mlc.json' with { type: 'json' }

export function assets(size, includeMLC = true) {
  const sources = {}
  if (includeMLC && size === '7') {
    for (const [key, sha256] of Object.entries(mlc.hashes)) {
      const source = key === 'webllm.wasm' ? mlc.wasm : mlc.base + key.slice(4)
      sources[key] = { source, sha256 }
    }
  }
  return prepare(size, { sources })
}
