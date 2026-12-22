// Only the private benchmark bundle redirects model.js here. Keep adapter
// metadata intact and use the same verified loader and graph for both arms.
import { prepare as original } from '../../src/qwen.js'
import { split } from '../../src/q4.js'

let layout
export function select(name) {
  layout = name === 'split' ? split : null
}

export function prepare(gpu, tensors, status) {
  return original(gpu, tensors, status, { q4: layout })
}
