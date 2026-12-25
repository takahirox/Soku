export const hashes = {
  q4_0: '7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed',
  fp16: '8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc',
  '1.5b': 'dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb',
  '3b': '670d82d0fbee6289b661eb323612c65bd2e97ec8c65cdbd9131aa44d30e9816a',
}
const revisions = {
  '0.5': '9217f5db79a29953eb74d5343926648285ec7e67',
  '1.5': '91cad51170dc346986eccefdc2dd33a9da36ead9',
  '3': '7dabda4d13d513e3e842b20f0d435c732f172cbe',
}
export const sizes = ['0.5', '1.5', '3']
export function variantFor(size) {
  if (!sizes.includes(size)) throw Error('Expected model size 0.5, 1.5 or 3')
  return size === '0.5' ? 'q4_0' : size + 'b'
}
function sizeOf(variant) {
  if (!Object.hasOwn(hashes, variant)) throw Error('Choose q4_0, fp16, 1.5b or 3b')
  return variant.endsWith('b') ? variant.slice(0, -1) : '0.5'
}
export const filename = variant =>
  `qwen2.5-${sizeOf(variant)}b-instruct-${variant === 'fp16' ? 'fp16' : 'q4_0'}.gguf`
export function source(variant) {
  const size = sizeOf(variant)
  return `https://huggingface.co/Qwen/Qwen2.5-${size}B-Instruct-GGUF/resolve/${revisions[size]}/${filename(variant)}`
}

const q4Bytes = { q4_0: 428730208, '1.5b': 1066227232, '3b': 1997879712 }
export const checkpoints = Object.fromEntries(sizes.map(size => {
  const variant = variantFor(size)
  return [variant, {
    size, variant, bytes: q4Bytes[variant], sha256: hashes[variant], url: source(variant),
  }]
}))
