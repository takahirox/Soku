export const hashes = {
  q4_0: '7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed',
  fp16: '8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc',
  '1.5b': 'dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb',
  '3b': '670d82d0fbee6289b661eb323612c65bd2e97ec8c65cdbd9131aa44d30e9816a',
}
const revisions = {
  '0.5': '9217f5db79a29953eb74d5343926648285ec7e67',
  '1.5': '91cad51170dc346986eccefdc2dd33a9da36ead9',
  '7': 'bb5d59e06d9551d752d08b292a50eb208b07ab1f',
  '14': 'b466e1f8c07172155743e8e1307507d8a4f91fbd',
  '3': '7dabda4d13d513e3e842b20f0d435c732f172cbe',
}
const split = {
  '7b': [
    [3983228352, '09cda9ec3aff8b5d3a760ddd16d26351e2dbf01f5c4ad4d05e18ac666708a6a2'],
    [448162496, 'db92b5c30da42fbfa33af1c501f4be6fcba1c85348d879d794b475154c0fe564'],
  ],
  '14b': [
    [4003609056, '932d7df8082ed7d6778891514b75662da2700f1dd7c5ccfd38e6bdd61d958d15'],
    [3835573056, 'e84c54dfb8bc83e2a03e672f9b48235dbb6d8b72929d9562a12e13346cf5df1e'],
    [678543744, '81baf220ca260644f43f02cfdd0000eee9c80a53cfeba6ea5e80dbec5c5159e5'],
  ],
}
export const controls = ['0.5', '1.5', '3']
export const sizes = [...controls, '7', '14']
export function variantFor(size) {
  if (!sizes.includes(size)) throw Error('Expected model size 0.5, 1.5, 3, 7 or 14')
  return size === '0.5' ? 'q4_0' : size + 'b'
}
function sizeOf(variant) {
  if (!Object.hasOwn(hashes, variant) && !Object.hasOwn(split, variant)) throw Error('Choose q4_0, fp16, 1.5b, 3b, 7b or 14b')
  return variant.endsWith('b') ? variant.slice(0, -1) : '0.5'
}
export function filename(variant, index = 0) {
  const count = split[variant]?.length
  const suffix = count ? `-0000${index + 1}-of-0000${count}` : ''
  return `qwen2.5-${sizeOf(variant)}b-instruct-${variant === 'fp16' ? 'fp16' : 'q4_0'}${suffix}.gguf`
}
export function source(variant, index = 0) {
  const size = sizeOf(variant)
  return `https://huggingface.co/Qwen/Qwen2.5-${size}B-Instruct-GGUF/resolve/${revisions[size]}/${filename(variant, index)}`
}

const q4Bytes = { q4_0: 428730208, '1.5b': 1066227232, '3b': 1997879712 }
export function filesFor(variant) {
  return (split[variant] ?? [[q4Bytes[variant], hashes[variant]]]).map(([bytes, sha256], i) => ({
    name: filename(variant, i), url: source(variant, i), bytes, sha256,
  }))
}
export const checkpoints = Object.fromEntries(sizes.map(size => {
  const variant = variantFor(size)
  const files = filesFor(variant)
  return [variant, {
    size, variant, files, bytes: files.reduce((sum, f) => sum + f.bytes, 0),
    sha256: hashes[variant], url: source(variant), context: files.length > 1 ? 4096 : 512,
  }]
}))
