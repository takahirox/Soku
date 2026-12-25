// The output shards dispatch up to 32768 groups. RoPE binds five storage
// buffers and the step uniform. Attention uses one lane per head element.
export function supportsCompute(limits, lanes = 64) {
  return limits.maxStorageBuffersPerShaderStage >= 5 && limits.maxComputeInvocationsPerWorkgroup >= lanes &&
    limits.maxComputeWorkgroupSizeX >= lanes && limits.maxComputeWorkgroupsPerDimension >= 32768 &&
    limits.maxComputeWorkgroupStorageSize >= 2048
}

export class SetupError extends Error {}
export class BatchSetupError extends SetupError {}

// The backend owns the device and its allocations for exactly one model.
export async function connect(api, half = false, subgroups = false) {
  const adapter = await api?.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) throw Error('No WebGPU adapter. Check GPU drivers and use a WebGPU browser on localhost.')
  const info = adapter.info ?? {}
  const requestHalf = half && adapter.features?.has('shader-f16')
  const requestGroups = subgroups && adapter.features?.has('subgroups')
  const requiredFeatures = []
  if (requestHalf) requiredFeatures.push('shader-f16')
  if (requestGroups) requiredFeatures.push('subgroups')
  let device
  try {
    device = await adapter.requestDevice(requiredFeatures.length ?
      { label: 'Soku', requiredFeatures } : { label: 'Soku' })
  } catch (error) {
    // A failed request can consume the adapter.
    if (requestGroups) return connect(api, half)
    if (!requestHalf) throw error
    return connect(api)
  }
  const limits = device.limits
  if (!supportsCompute(limits)) {
    device.destroy()
    throw Error('Insufficient WebGPU compute limits for Soku')
  }
  const description = {
    ...(subgroups && { subgroups: Boolean(device.features?.has('subgroups')),
      subgroupMinSize: info.subgroupMinSize, subgroupMaxSize: info.subgroupMaxSize }),
    vendor: info.vendor, architecture: info.architecture, device: info.device,
    description: info.description, fallback: info.isFallbackAdapter,
    maxBindingBytes: limits.maxStorageBufferBindingSize, shaderF16: Boolean(device.features?.has('shader-f16')),
  }
  return new Backend(device, description)
}

class Backend {
  bytes = 0
  pipelines = new Map()
  dispatches = {}
  submissions = 0
  constructor(device, info) {
    this.device = device
    this.info = info
    device.addEventListener('uncapturederror', e => { this.error = e.error.message })
    device.lost.then(reason => { this.error = 'WebGPU device lost: ' + reason.message })
  }
  check() {
    if (this.error) throw Error(this.error)
  }
  // Only the synchronous build is optional. No commands may be submitted
  // until all error scopes have resolved and the device is still healthy.
  setupBatch(build) {
    return this.setupOptional('batch', build, BatchSetupError)
  }
  async setupOptional(name, build, Failure = SetupError) {
    const { device, bytes, pipelines } = this
    const buffers = []
    const allocate = (...args) => {
      const buffer = this.buffer(...args)
      buffers.push(buffer)
      return buffer
    }
    const scopes = ['internal', 'out-of-memory', 'validation']
    this.pipelines = new Map(pipelines)
    try {
      for (const scope of scopes) device.pushErrorScope(scope)
      let graph, failure
      try {
        graph = build(allocate)
      } catch (error) {
        failure = error instanceof Error ? error : Error(String(error))
      }
      const errors = await Promise.all(scopes.map(() => device.popErrorScope()))
      this.check()
      failure ??= errors.find(Boolean)
      if (failure) throw new Failure('WebGPU ' + name + ' setup failed: ' + failure.message, { cause: failure })
      return graph
    } catch (error) {
      for (const buffer of buffers) buffer.destroy()
      this.bytes = bytes
      this.pipelines = pipelines
      throw error
    }
  }
  buffer(label, size, data, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC) {
    const { limits } = this.device
    if (size > limits.maxBufferSize || size > limits.maxStorageBufferBindingSize)
      throw Error(`WebGPU buffer limit too small for ${label} (${size} bytes)`)
    const buffer = this.device.createBuffer({ label, size, usage, mappedAtCreation: !!data })
    if (data) {
      new Uint8Array(buffer.getMappedRange()).set(data)
      buffer.unmap()
    }
    this.bytes += size
    return buffer
  }
  kernel(label, code, bindings, groups) {
    let pipeline = this.pipelines.get(code)
    if (!pipeline) {
      const module = this.device.createShaderModule({ label, code })
      pipeline = this.device.createComputePipeline({
        label, layout: 'auto', compute: { module, entryPoint: 'main' },
      })
      this.pipelines.set(code, pipeline)
    }
    const bindGroup = this.device.createBindGroup({
      label, layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map((b, binding) => ({ binding, resource: b.buffer ? b : { buffer: b } })),
    })
    return (pass, rows = 1) => {
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(groups, rows)
      this.dispatches[label] = (this.dispatches[label] ?? 0) + 1
    }
  }
  submit(encoder) {
    this.device.queue.submit([encoder.finish()])
    this.submissions++
  }
  staging(size) {
    return this.buffer('readback', size, null, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
  }
  copyReadback(encoder, source, staging) {
    encoder.copyBufferToBuffer(source, 0, staging, 0, source.size)
    this.trace?.copies.push(source.size)
  }
  async read(staging, ArrayType = Float32Array) {
    await staging.mapAsync(GPUMapMode.READ)
    const range = staging.getMappedRange()
    this.trace?.maps.push(range.byteLength)
    const values = new ArrayType(range).slice()
    staging.unmap()
    this.check()
    return values
  }
  close() { this.device.destroy() }
}
