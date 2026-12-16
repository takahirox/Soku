import { create, globals } from 'webgpu'

Object.assign(globalThis, globals)
export const api = create([])
