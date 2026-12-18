import { connect } from '../../src/gpu.js'

// Candidate B. The regular loader takes ownership at its normal connect
// point, after validation. Observe failure even if the read hasn't settled.
export async function early(api, read, run) {
  const failure = new AbortController()
  const device = connect(api).catch(error => { failure.abort(error) })
  let taken = false
  async function take() {
    const gpu = await device
    failure.signal.throwIfAborted()
    taken = true
    return gpu
  }
  try {
    return await run(take, async () => {
      const bytes = await read(failure.signal)
      failure.signal.throwIfAborted()
      return bytes
    })
  } finally {
    if (!taken) (await device)?.close()
  }
}
