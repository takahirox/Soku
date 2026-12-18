// The backend owns the device and its allocations for exactly one model.
export async function connect(api) {
  const adapter = await api?.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) throw Error('No WebGPU adapter. Check GPU drivers and use a WebGPU browser on localhost.')
  const info = adapter.info
  const device = await adapter.requestDevice({ label: 'Soku' })
  const limits = device.limits
  if (limits.maxStorageBuffersPerShaderStage < 5 || limits.maxComputeInvocationsPerWorkgroup < 64 ||
      limits.maxComputeWorkgroupSizeX < 64 || limits.maxComputeWorkgroupsPerDimension < 32768 ||
      limits.maxComputeWorkgroupStorageSize < 2048) {
    device.destroy()
    throw Error('Insufficient WebGPU compute limits for Soku')
  }
  const description = {
    vendor: info.vendor, architecture: info.architecture, device: info.device,
    description: info.description, fallback: info.isFallbackAdapter,
    maxBindingBytes: limits.maxStorageBufferBindingSize,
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
  async read(staging) {
    await staging.mapAsync(GPUMapMode.READ)
    const values = new Float32Array(staging.getMappedRange()).slice()
    staging.unmap()
    this.check()
    return values
  }
  close() { this.device.destroy() }
}
