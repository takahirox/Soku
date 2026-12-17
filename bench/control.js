import { wordLayout } from '../src/q4.js'

// Same lanes and arithmetic as split, reconstructing words from GGUF.
export const control = wordLayout(`
  let base = b * 9u / 2u;
  let scales = w[base];
  let i = base + word;
  var codes = w[i + 1u];
  if (b % 2u == 0u) { codes = (w[i] >> 16u) | (codes << 16u); }`)
