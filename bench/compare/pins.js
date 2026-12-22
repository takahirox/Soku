import { hashes, filename, source, variantFor } from '../../src/artifacts.js'
import digests from './hashes.json' with { type: 'json' }
import scaling from './scaling.json' with { type: 'json' }

const small = {
  hashes: digests,
  sources: {
    mlc: 'https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/resolve/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad/',
    onnx: 'https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/resolve/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/',
    'webllm.wasm': 'https://raw.githubusercontent.com/mlc-ai/binary-mlc-llm-libs/b8abdcc3cf23f1ad9ad72c865377d246961ffdc4/web-llm-models/v0_2_87/base/Qwen2-0.5B-Instruct-q4f16_1_cs1k-webgpu.wasm',
  },
}

export function pinsFor(size) {
  const variant = variantFor(size)
  const { sources, hashes: files } = size === '0.5' ? small : scaling[size]
  const result = { ['gguf/' + filename(variant)]: { sha256: hashes[variant], source: source(variant) } }
  for (const [key, sha256] of Object.entries(files)) {
    const [group, ...path] = key.split('/')
    result[key] = { sha256, source: sources[group] + path.join('/') }
  }
  return result
}
