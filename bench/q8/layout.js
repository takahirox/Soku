import { wordLayout } from '../../src/q8.js'

// Block pairs occupy 17 words. Move raw halfwords to preserve even NaN payloads.
export function splitQ8(bytes, scratch = new Uint8Array(bytes.length)) {
  if (!bytes.length || bytes.length % 68 || scratch.length < bytes.length)
    throw Error('Expected Q8 block pairs and sufficient staging space')
  const src = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2)
  const dst = new Uint16Array(scratch.buffer, scratch.byteOffset, src.length)
  const blocks = src.length / 17
  for (let b = 0; b < blocks; b++) {
    dst[blocks * 16 + b] = src[b * 17]
    for (let j = 0; j < 16; j++) dst[b * 16 + j] = src[b * 17 + 1 + j]
  }
  return scratch.subarray(0, bytes.length)
}

const planes = `
  let scales = w[arrayLength(&w) / 17u * 16u + b / 2u];
  let codes = w[b * 8u + word];`

export function layout(split, lanes = 8) {
  const word = wordLayout(split ? planes : undefined, lanes)
  return split ? { ...word, pack: splitQ8 } : word
}
