import { sha256 } from '@noble/hashes/sha2.js'
import { bytesToHex } from '@noble/hashes/utils.js'
import { checkpoints, hashes } from './artifacts.js'
import { parseGGUF } from './gguf.js'

export class IntegrityError extends Error {}
export const chunkBytes = 8 * 1024 * 1024

// Files are immutable snapshots. Retain only a directory and range readers
// after hashing. Never materialize a whole shard (or concatenate shards).
export async function inspect(file, pin, status, signal) {
  if (pin && file.size !== pin.bytes) throw new IntegrityError('Incorrect size for ' + pin.name)
  const hash = globalThis.process?.getBuiltinModule?.('node:crypto').createHash('sha256') ?? sha256.create()
  let header, previous
  const start = performance.now()
  for (let offset = 0; offset < file.size; offset += chunkBytes) {
    signal?.throwIfAborted()
    const end = Math.min(file.size, offset + chunkBytes)
    const bytes = new Uint8Array(await file.slice(offset, end).arrayBuffer())
    if (bytes.length !== end - offset) throw new IntegrityError('Truncated GGUF shard')
    header ??= bytes
    hash.update(bytes)
    const percent = Math.floor(end * 100 / file.size)
    if (previous !== percent) status(`Verifying SHA-256 · ${pin?.name ?? file.name ?? 'GGUF'} · ${percent}%`)
    previous = percent
  }
  const digest = bytesToHex(hash.digest())
  const verifyMs = performance.now() - start
  const variant = pin ? pin.sha256 === digest && pin.variant : Object.keys(hashes).find(k => hashes[k] === digest)
  if (!variant) throw new IntegrityError('SHA-256 mismatch for ' + (pin?.name ?? 'GGUF'))
  return { ...parseGGUF(header, file), variant, digest, verifyMs }
}

export function mergeShards(parts) {
  const tensors = new Map()
  const { meta } = parts[0]
  const count = meta['split.tensors.count']
  for (const [index, part] of parts.entries()) {
    if (part.meta['split.no'] !== index || part.meta['split.count'] !== parts.length ||
        part.meta['split.tensors.count'] !== count)
      throw new IntegrityError('Invalid GGUF split metadata for shard ' + (index + 1))
    for (const [key, value] of Object.entries(part.meta))
      if (index && !key.startsWith('split.') && value !== meta[key])
        throw new IntegrityError('Inconsistent GGUF metadata ' + key)
    for (const [name, tensor] of part.tensors) {
      if (tensors.has(name)) throw new IntegrityError('Duplicate tensor ' + name)
      tensors.set(name, tensor)
    }
  }
  if (tensors.size !== count) throw new IntegrityError('Missing GGUF tensors')
  return { meta, tensors }
}

export async function readFiles(files, status, signal, invalid) {
  const split = Object.values(checkpoints).find(c => c.files.length > 1 &&
    c.files.some(pin => files.some(file => file.size === pin.bytes)))
  if (!split && files.length === 1) {
    const part = await inspect(files[0], undefined, status, signal)
    return { parsed: part, variant: part.variant, sha256: part.digest, verifyMs: [part.verifyMs] }
  }
  if (!split || files.length !== split.files.length) throw new IntegrityError('Select all GGUF shards of one model')
  const ordered = split.files.map(pin => {
    const matches = files.filter(file => file.size === pin.bytes)
    if (matches.length !== 1) throw new IntegrityError('Missing, truncated or duplicate shard ' + pin.name)
    return { file: matches[0], pin }
  })
  const parts = []
  for (const { file, pin } of ordered) {
    try {
      parts.push(await inspect(file, { ...pin, variant: split.variant }, status, signal))
    } catch (error) {
      if (error instanceof IntegrityError) await invalid?.(pin)
      throw error
    }
  }
  return { parsed: mergeShards(parts), variant: split.variant, sha256: parts.map(p => p.digest),
    verifyMs: parts.map(p => p.verifyMs) }
}
