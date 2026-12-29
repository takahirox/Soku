import { expandedFixture } from './expanded.js'
import { refineArms, matchesRefinements } from '../bench/tiles/refine.js'
import { wideArms } from '../bench/tiles/wide.js'
import { panelArms, slabPlan } from '../bench/tiles/slabs.js'
import { epilogueArms } from '../bench/tiles/epilogue.js'
import { headArms, thresholds } from '../bench/tiles/head.js'
import { subgroupArms, subgroupBase } from '../bench/tiles/subgroups.js'
import { gateArms, gateBase } from '../bench/tiles/gate.js'
import { downArms } from '../bench/tiles/down.js'
import { reuseArms } from '../bench/tiles/reuse.js'
import { capture, weights } from './range.js'
import { productArms, precisionArms, selectedPlan } from '../bench/tiles/precision.js'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFile, writeFile, mkdtemp, unlink, rmdir } from 'node:fs/promises'
import { filename, controls as sizes, variantFor } from '../src/artifacts.js'
import { api } from '../src/native.js'
import * as runtime from '../src/model.js'
import { withChrome } from '../bench/compare/session.js'
import { attentionArms } from '../bench/attention/plans.js'
import { combinations } from '../bench/tiles/combined.js'
import { finalists } from '../bench/mixed/plans.js'
import { scalingProtocol } from '../bench/compare/protocol.js'

// Playwright serializes this function. Run the same checks with the bundled
// browser module and the native module, returning only bounded diagnostics.
async function exercise({ refine, wide, panels, slabs, epilogue, previous, head, variant, fixture, steps, plans, boundaryIds, extras, combined, attention, reuse, down, gate, subgroups, rope, products, precision, sampleWeights }, native) {
  const paired = slabs || epilogue || head || reuse || down || gate || subgroups
  const { load, generate, sampler } = native?.runtime ?? await import('/soku.js')
  const read = native?.read ?? (async path => new Uint8Array(await (await fetch(path)).arrayBuffer()))
  const api = native?.api ?? navigator.gpu
  const open = (prefillPlan, source = api) => load(source, () => read('/model.gguf'), undefined,
    { expectedVariant: variant, prefillPlan })
  const model = await open(plans && !extras ? { tile: 4, capacity: 32 } : { tile: 16, capacity: 64 })
  function check(ok, message) { if (!ok) throw Error(message) }
  try {
    const { info, gpu, forward, prefill } = model
    check(info.adapter.fallback === false && info.weightLayout === 'split' && prefill, 'Expected hardware and batching')
    const { prompt, promptIds } = fixture
    check(String(model.tokens.encode(prompt)) === String(promptIds), 'Unexpected input IDs')
    const reference = await read('/logits')
    const logits = new Float32Array(reference.buffer, reference.byteOffset, reference.length / 4)
    const expanded = await read('/expanded')
    const fp32 = new Float32Array(expanded.buffer, expanded.byteOffset, expanded.length / 4)
    check(fp32.length === logits.length, 'Incomplete FP32 reference')
    const sample = sampler(0, 42)
    const serial = []
    let prediction
    for (const [i, id] of promptIds.entries()) prediction = await forward(id, i, i === promptIds.length - 1)
    for (const [i, [id]] of steps.entries()) {
      serial.push(prediction)
      if (i + 1 < steps.length) prediction = await forward(id, promptIds.length + i, true)
    }
    prediction = await prefill(promptIds)
    function verifyStep(prediction, i) {
      const [id, margin] = steps[i]
      const n = prediction.length
      check(n === 151936 && logits.length === n * steps.length, 'Incomplete logits')
      let max = 0, squares = 0, batchDelta = 0, fp32Max = 0, oracleDelta = 0
      for (let j = 0; j < n; j++) {
        const d = Math.abs(prediction[j] - logits[i * n + j])
        const control = fp32[i * n + j]
        oracleDelta = Math.max(oracleDelta, Math.abs(logits[i * n + j] - control))
        fp32Max = Math.max(fp32Max, Math.abs(prediction[j] - control), Math.abs(serial[i][j] - control))
        max = Math.max(max, d)
        squares += d * d
        batchDelta = Math.max(batchDelta, Math.abs(serial[i][j] - prediction[j]))
      }
      const rms = Math.sqrt(squares / n)
      const greedy = sample(prediction)
      const result = { id, margin, greedy, rms, max, batchDelta, oracleDelta, fp32Max,
        directWithinBounds: max <= 2 && rms <= 0.5 }
      check(Number.isFinite(rms) && max <= oracleDelta + 0.001 && fp32Max <= 0.001 && batchDelta <= 0.001 &&
        (result.directWithinBounds || (variant === '3b' && [3, 6].includes(i))) &&
        (margin <= 1 || (id === greedy && id === sample(serial[i]))), JSON.stringify(result))
      let best = -Infinity, second = -Infinity, winner = -1
      for (let j = 0; j < n; j++) {
        const value = fp32[i * n + j]
        if (value > best) {
          second = best
          best = value
          winner = j
        } else second = Math.max(second, value)
      }
      check(best - second <= 1 || greedy === winner, 'FP32 high-margin mismatch')
      return { ...result, fp32Greedy: winner, fp32Margin: best - second }
    }
    const decisions = [], batchLogits = []
    for (const [i, [id]] of steps.entries()) {
      batchLogits.push(prediction)
      decisions.push(verifyStep(prediction, i))
      if (i + 1 < steps.length) prediction = await forward(id, promptIds.length + i, true)
    }
    check(decisions.filter(r => r.fp32Margin > 1).length >= 3, 'Too few FP32 decisions')
    function measure(actual, expected, half) {
      check(actual.length === 151936 && expected.length === actual.length, 'Incomplete comparison')
      let max = 0, squares = 0, second = -Infinity
      const greedy = sample(actual), winner = sample(expected)
      for (let j = 0; j < actual.length; j++) {
        const error = Math.abs(actual[j] - expected[j])
        max = Math.max(max, error)
        squares += error * error
        if (j !== winner) second = Math.max(second, expected[j])
      }
      const margin = expected[winner] - second
      const rms = Math.sqrt(squares / actual.length)
      const pass = (half ? rms <= 0.1 && max <= 0.5 : max <= 0.001) &&
        (margin <= 1 || greedy === winner)
      return { max, rms, greedy, winner, margin, pass }
    }
    const controls = new Map()
    const selectedVectors = new Map()
    let arithmetic, differences, currentArm
    function matched(key, prediction, half, kernel) {
      if (!combined && !precision && !paired) return
      if (epilogue && currentArm === 'L128B1') selectedVectors.set(key, prediction)
      if (epilogue && currentArm === 'P') {
        const selected = selectedVectors.get(key)
        check(selected?.length === prediction.length && selected.every((v, i) => v === prediction[i]),
          'Production changed logits at ' + key)
      }
      const name = [half, paired ? 'paired' : kernel, arithmetic, key].join('/')
      if (!controls.has(name)) controls.set(name, prediction)
      const control = controls.get(name)
      let max = 0
      for (let i = 0; i < prediction.length; i++) max = Math.max(max, Math.abs(prediction[i] - control[i]))
      if (paired) {
        const delta = measure(prediction, control, half)
        check(delta.pass, 'Candidate changed logits beyond the control bounds at ' + name)
        if (max !== 0) differences.push({ key, ...delta })
      } else check(max === 0, 'Fusion changed logits at ' + name + ' by ' + max)
    }
    // Match complete vectors on identical prefixes, independently of
    // the mixed-vs-oracle tolerance. D is the unforced production path.
    const baseline = new Map()
    function match(arm, key, vector) {
      if (!rope || arm === 'F') return
      if (arm === 'D') {
        baseline.set(key, vector)
        return
      }
      const control = baseline.get(key)
      check(control?.length === 151936 && vector.length === control.length, 'Missing baseline ' + key)
      for (let j = 0; j < vector.length; j++)
        if (!Number.isFinite(vector[j]) || vector[j] !== control[j]) throw Error('RoPE changed ' + key + ' logit ' + j)
      return 0
    }
    async function quality(candidate, half, arm) {
      const results = []
      for (const { prompt, ids, route, continuation } of extras) {
        check(String(candidate.tokens.encode(prompt)) === String(ids), 'Oracle prompt mismatch')
        const bytes = await read(route)
        const values = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4)
        check(values.length === continuation.length * 151936, 'Incomplete additional logits')
        let prediction = await candidate.prefill(ids)
        const comparisons = []
        for (const [i, id] of continuation.entries()) {
          matched(route + '/' + i, prediction, half, candidate.gpu.batchPlan.attention)
          const comparison = measure(prediction, values.subarray(i * 151936, (i + 1) * 151936), half)
          check(id === comparison.winner, 'Oracle ID mismatch')
          if (rope) comparison.productionDelta = match(arm, route + '/' + i, prediction)
          comparisons.push(comparison)
          if (i + 1 < continuation.length) prediction = await candidate.forward(id, ids.length + i, true)
        }
        let text = ''
        const result = await generate(candidate, { prompt, maxNewTokens: 24 }, piece => { text += piece })
        if (arm === 'B' && rope) {
          const prior = trials.find(t => t.arm === 'D').quality.find(q => q.route === route)
          check(String(prior.ids) === String(result.ids) && prior.text === text, 'Changed generation')
        }
        results.push({ route, comparisons, ids: result.ids, text })
      }
      return results
    }
    const trials = [], recoveries = []
    if (plans) {
      function compare(a, b) {
        check(a.length === 151936 && a.length === b.length, 'Incomplete comparison')
        let max = 0
        for (let j = 0; j < a.length; j++) max = Math.max(max, Math.abs(a[j] - b[j]))
        check(max <= 0.001, 'Logit error ' + max)
        return max
      }
      const edge = boundaryIds.slice(0, -1)
      const capacity = plans.at(-1).capacity
      const lengths = new Set([33, capacity - 1, capacity, capacity + 1, 225, 480, 511])
      if (slabs) for (const n of [16, 32, 42, 63, 64, 65, 127, 128, 129, 224, 255, 256, 257]) lengths.add(n)
      if (gate || head || epilogue) lengths.add(224)
      if (head) for (const t of head.thresholds) for (const offset of [-1, 0, 1]) lengths.add(t + offset)
      if (panels) lengths.add(1)
      if (refine) for (const n of [31, 95, 96, 97]) lengths.add(n)
      const cases = [...lengths].filter(n => n <= 511).map(n => edge.slice(0, n))
      const references = []
      for (const ids of cases) {
        const initial = await prefill(ids)
        const next = await forward(steps[0][0], ids.length, true)
        references.push({ initial, next })
      }
      // Observe the actual allocations without changing production usage
      // flags or attaching test-only readback methods to the model.
      const digests = new Map()
      const kvBytes = panels && await read('/kv')
      const kvReference = panels && new Float32Array(kvBytes.buffer, kvBytes.byteOffset, kvBytes.length / 4)
      const { kv, layers } = info.config
      if (panels) check(kvReference.length === 2 * boundaryIds.length * kv, 'Incomplete llama.cpp KV')
      function compareCache(buffers, values, length) {
        const result = {}
        for (const [part, name] of ['keys', 'values'].entries()) {
          const index = buffers.findIndex(b => b.label === 'blk.' + (layers - 1) + '.' + name)
          check(index >= 0, 'Missing final-layer ' + name)
          let max = 0, maxRowRms = 0
          for (let row = 0; row < length; row++) {
            const actual = (index * length + row) * kv
            const expected = (part * boundaryIds.length + row) * kv
            let squares = 0
            for (let i = 0; i < kv; i++) {
              const error = Math.abs(values[actual + i] - kvReference[expected + i])
              squares += error * error
              max = Math.max(max, error)
            }
            maxRowRms = Math.max(maxRowRms, Math.sqrt(squares / kv))
            check(max <= 0.5 && maxRowRms <= 0.1, JSON.stringify({ currentArm, name, length, row, max, maxRowRms }))
          }
          result[name] = { max, maxRowRms }
        }
        return result
      }
      function observeCache(buffers) {
        return { async requestAdapter(options) {
          const adapter = await api.requestAdapter(options)
          return { info: adapter.info, features: adapter.features, async requestDevice(descriptor) {
            const device = await adapter.requestDevice(descriptor)
            const create = device.createBuffer.bind(device)
            device.createBuffer = desc => {
              const buffer = create(desc)
              if (/^blk\.\d+\.(keys|values)$/.test(desc.label)) buffers.push(buffer)
              return buffer
            }
            return device
          } }
        } }
      }
      async function verifyCache(gpu, buffers, length, chunk) {
        check(buffers.length === 2 * info.config.layers, 'Missing caches')
        const bytes = length * info.config.kv * 4
        const stage = gpu.device.createBuffer({ size: bytes * buffers.length,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
        try {
          const encoder = gpu.device.createCommandEncoder()
          buffers.forEach((b, i) => encoder.copyBufferToBuffer(b, 0, stage, i * bytes, bytes))
          gpu.submit(encoder)
          const values = await gpu.read(stage)
          check(values.every(Number.isFinite), 'Nonfinite KV')
          const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', values)).toHex()
          // Regrouping the softmax changes rounding. Require identical cache
          // bytes within each attention schedule and compare both to llama.cpp.
          const tiles = wide && plans.find(p => p.arm === currentArm).tiles
          // FMA and different split boundaries also change FP32 rounding.
          const family = refine ? [tiles.refine?.qkv?.fma, tiles.refine?.down?.full?.depth] : tiles?.attention
          const key = [family, length, chunk].join('/')
          if (!digests.has(key)) digests.set(key, hash)
          check(hash === digests.get(key), 'Cache mismatch at ' + key)
          return { cache: hash, versusLlamaKV: compareCache(buffers, values, length) }
        } finally { stage.destroy() }
      }
      const prior = [], priorLogits = []
      let baselineBytes
      for (const prefillPlan of plans) {
        // Keep #35's D as a separate-projection control after #38.
        // Freeze the older studies at their original 3B graph.
        const production = refine ? prefillPlan.arm === 'C' : slabs ? false : variant === '3b' ? false : head ? prefillPlan.arm === 'P' :
          ((paired || products) && prefillPlan.arm === 'A') || prefillPlan.arm === 'P' || (rope && prefillPlan.arm === 'D') ||
          (!paired && attention && prefillPlan.arm === 'A')
        const buffers = []
        const candidate = await open(production ? undefined : prefillPlan, panels ? observeCache(buffers) : api)
        try {
          const { gpu, prefill, forward } = candidate
          currentArm = prefillPlan.arm
          differences = []
          const serialDeltas = []
          if (epilogue && prefillPlan.epilogue?.cache) {
            let vector
            for (const [i, id] of promptIds.entries()) vector = await forward(id, i, i === promptIds.length - 1)
            for (const [i, [id]] of steps.entries()) {
              serialDeltas.push(measure(vector, fp32.subarray(i * 151936, (i + 1) * 151936), true))
              if (i + 1 < steps.length) vector = await forward(id, promptIds.length + i, true)
            }
          }
          if (reuse && prefillPlan.packing) {
            let vector
            for (const [i, id] of promptIds.entries()) vector = await forward(id, i, i === promptIds.length - 1)
            for (const [i, [id]] of steps.entries()) {
              serialDeltas.push({ ...verifyStep(vector, i), versusSerial: compare(vector, serial[i]) })
              if (i + 1 < steps.length) vector = await forward(id, promptIds.length + i, true)
            }
          }
          arithmetic = prefillPlan.precision?.policy ?? prefillPlan.precision?.products
          const sampleRange = precision && !products && prefillPlan.arm === 'A' &&
            (native?.capture ?? (await import('/previous.js')).capture)(gpu, sampleWeights)
          let prediction = await prefill(promptIds)
          const fresh = prediction
          const effective = gpu.batchPlan
          check(effective.tile === prefillPlan.tile && effective.capacity === prefillPlan.capacity &&
            !gpu.batchFallback, 'Unexpected fallback')
          const { arm, ropeTable } = prefillPlan
          if (rope) check(Boolean(ropeTable) === Boolean(effective.ropeTable) && !gpu.ropeFallback &&
            (gpu.dispatches['rope.init'] ?? 0) === Number(Boolean(ropeTable)), 'Wrong RoPE path')
          if (head) {
            check(gpu.q6Lanes === (prefillPlan.q6Lanes || undefined) && !gpu.q6Fallback, 'Wrong Q6_K path')
          }
          if (slabs) {
            if (arm === 'A') baselineBytes = gpu.bytes
            if (wide) {
              check(effective.prune && gpu.bytes === baselineBytes, 'Unexpected memory or final layer')
              if (prefillPlan.tiles?.attention) check(effective.attentionMinRows === 64 &&
                effective.shortAttention === 'combined', 'Missing short attention')
              for (const op of ['gate', 'down']) {
                const tile = prefillPlan.tiles?.[op]
                check(Boolean(tile) === Boolean(effective[op].tile) &&
                  Object.entries(tile ?? {}).every(([k, v]) => effective[op].tile[k] === v), 'Wrong ' + op + ' tile')
              }
            } else if (panels) check(effective.prune === prefillPlan.prune &&
              effective.down.panel === prefillPlan.down.panel && effective.gate.panel === prefillPlan.gate.panel &&
              gpu.bytes === baselineBytes + (effective.prune ? 8 : 0), 'Panel/pruning mismatch')
            else if (arm === 'P') check(gpu.bytes === baselineBytes + 7307520, 'Unexpected 128-row allocation')
            check(gpu.q6Lanes === 16 && !gpu.q6Fallback && !gpu.epilogueFallback &&
              effective.epilogue?.lanes === 128 && effective.epilogue.output && !effective.epilogue.cache &&
              gpu.dispatches['down.norm'] === 35 && gpu.dispatches['down.reduce'] === 1 &&
              effective.down.parts === 8 && effective.down.fma && effective.gate.fma &&
              effective.gate.tail === 'adaptive' && effective.down.order === prefillPlan.down.order &&
              effective.gate.order === prefillPlan.gate.order &&
              effective.down.scratchBytes === effective.capacity * 65536, 'Slab graph mismatch')
          }
          if (epilogue) {
            if (arm === 'A') baselineBytes = gpu.bytes
            const { cache, output, lanes } = prefillPlan.epilogue ?? {}
            check(gpu.q6Lanes === 16 && !gpu.epilogueFallback &&
              JSON.stringify(effective.epilogue) === JSON.stringify(prefillPlan.epilogue) &&
              gpu.bytes === baselineBytes - (cache ? 18 * 2 ** 20 : 0) - (output ? 262144 : 0) &&
              (gpu.dispatches['down.norm'] ?? 0) === (lanes ? 35 : 0) &&
              gpu.dispatches['down.reduce'] === (lanes ? 1 : 36), 'Unexpected epilogue selection ' + gpu.epilogueFallback)
          }
          if (subgroups) {
            if (arm === 'A') baselineBytes = gpu.bytes
            check(!gpu.subgroupFallback && gpu.bytes === baselineBytes &&
              JSON.stringify(effective.subgroups) === JSON.stringify(prefillPlan.subgroups) &&
              effective.gate?.tail === 'adaptive' && effective.gate.fma &&
              effective.down?.parts === 8 && effective.down.fma, 'Subgroup graph mismatch')
          }
          if (gate) {
            if (arm === 'A') baselineBytes = gpu.bytes
            check(gpu.bytes === baselineBytes + (effective.gate?.scratchBytes ?? 0) &&
              effective.down?.parts === 8 && effective.down.fma &&
              Boolean(effective.gate) === Boolean(prefillPlan.gate) &&
              Object.entries(prefillPlan.gate ?? {}).every(([k, v]) => effective.gate[k] === v) &&
              (gpu.dispatches['gate.reduce'] ?? 0) === (prefillPlan.gate?.parts > 1 ? info.config.layers : 0),
              'Unexpected gate schedule')
          }
          if (down && arm === 'A') baselineBytes = gpu.bytes
          if (down) check(gpu.bytes === baselineBytes + (effective.down?.scratchBytes ?? 0) &&
            Boolean(effective.down) === Boolean(prefillPlan.down) &&
            Object.entries(prefillPlan.down ?? {}).every(([k, v]) => effective.down[k] === v) &&
            (gpu.dispatches['down.reduce'] ?? 0) === (prefillPlan.down?.parts > 1 ? info.config.layers : 0),
            'Unexpected down schedule')
          if (reuse) {
            const layout = prefillPlan.packing ? 'tile16x' + prefillPlan.packing * 32 : 'split'
            check(candidate.info.weightLayout === layout && effective.headTile === ({ h4: 4, h8: 8, combined: 1 })[prefillPlan.attention],
              'Unexpected reuse variant')
          }
          const half = Boolean(prefillPlan.half)
          if (precision || rope || paired) check(JSON.stringify(effective.precision) === JSON.stringify(prefillPlan.precision) &&
            !gpu.dispatches.convert, 'Wrong precision')
          if (attention || combined || precision || rope) check(effective.attention === (prefillPlan.subgroups?.attention && !prefillPlan.subgroups.adaptive ? 'subgroup' : prefillPlan.tiles?.attention ?? prefillPlan.attention), 'Wrong attention')
          if (extras) check(JSON.stringify(effective.shapes) === JSON.stringify(prefillPlan.shapes) &&
            effective.half === prefillPlan.half && effective.reuse === prefillPlan.reuse, 'Wrong geometry')
          if (combined || attention || precision || rope) check(effective.qkv === prefillPlan.qkv && effective.ffn === prefillPlan.ffn,
            'Unexpected combined path')
          const errors = []
          for (const [i, [id]] of steps.entries()) {
            const productionDelta = match(arm, 'count/' + i, prediction)
            matched('count/' + i, prediction, half, effective.attention)
            if (half) {
              const error = measure(prediction, fp32.subarray(i * 151936, (i + 1) * 151936), true)
              if (attention) {
                if (prefillPlan.arm === 'A') priorLogits.push(prediction)
                error.versusA = measure(prediction, priorLogits[i], true)
                check(error.versusA.pass, 'Logit regression against A')
              }
              errors.push(error)
            } else {
              const baselineDelta = compare(prediction, batchLogits[i])
              errors.push({ ...verifyStep(prediction, i), baselineDelta })
            }
            if (rope) errors.at(-1).productionDelta = productionDelta
            if (i + 1 < steps.length) prediction = await forward(id, promptIds.length + i, true)
          }
          const boundaries = []
          let range
          for (const [index, ids] of cases.entries()) {
            // Observe the live length and absolute cache position sent to the GPU.
            const queue = gpu.device.queue
            const write = queue.writeBuffer
            const before = gpu.submissions
            const slabSteps = []
            if (slabs) queue.writeBuffer = function (buffer, offset, data, ...args) {
              if (buffer.label === 'step') slabSteps.push([...data])
              return write.call(this, buffer, offset, data, ...args)
            }
            const initial = await prefill(ids)
            if (slabs) {
              queue.writeBuffer = write
              const rows = prefillPlan.capacity
              const expected = Array.from({ length: Math.ceil(ids.length / rows) }, (_, i) =>
                [Math.min(rows, ids.length - i * rows), i * rows])
              check(effective.chunk === rows && gpu.submissions - before === expected.length &&
                JSON.stringify(slabSteps) === JSON.stringify(expected), 'Incorrect slab submissions')
            }
            const cache = panels && await verifyCache(gpu, buffers, ids.length)
            if (sampleRange && ids.length === 225) range = await sampleRange(33)
            const next = await forward(steps[0][0], ids.length, true)
            matched('prefill/' + index, initial, half, effective.attention)
            matched('decode/' + index, next, half, effective.attention)
            const ref = references[index]
            const productionDelta = rope ? {
              prefill: match(arm, 'prefill/' + ids.length, initial),
              decode: match(arm, 'decode/' + ids.length, next),
            } : undefined
            const delta = half ? (a, b) => measure(a, b, true) : compare
            let versusA
            if (attention && half) {
              if (prefillPlan.arm === 'A') prior.push({ initial, next })
              versusA = { prefill: measure(initial, prior[index].initial, true), decode: measure(next, prior[index].next, true) }
            }
            boundaries.push({ ...(slabs && { slabSteps }), ...cache, versusA, productionDelta, length: ids.length, prefill: delta(initial, ref.initial), decode: delta(next, ref.next) })
          }
          if (panels) {
            // No cached decode or generation budget remains after 512 IDs.
            const ids = boundaryIds
            const vector = await prefill(ids)
            matched('full', vector, true, effective.attention)
            boundaries.push({ length: 512, ...await verifyCache(gpu, buffers, 512),
              prefill: measure(vector, await model.prefill(ids), true) })
          }
          if (slabs) for (const chunk of [33, 64, 65, ...(refine ? [95, 96, 97] : []), 128, 129, 256].filter(n => n < effective.capacity)) {
            const initial = await prefill(edge, undefined, chunk)
            check(gpu.batchPlan.chunk === chunk && gpu.batchPlan.capacity === effective.capacity, 'Incorrect live chunk')
            const cache = panels && await verifyCache(gpu, buffers, edge.length, chunk)
            const next = await forward(steps[0][0], edge.length, true)
            const ref = references[cases.findIndex(ids => ids.length === edge.length)]
            boundaries.push({ length: edge.length, chunk, ...cache, prefill: measure(initial, ref.initial, true),
              decode: measure(next, ref.next, true) })
          }
          // Re-evaluate row 32 after changing only later rows of a slab.
          // A 97-row custom chunk and a full slab can use different K
          // partitions. Hold the geometry fixed for the causality check.
          if (refine) await prefill(edge)
          const prefix = await forward(edge[32], 32, true)
          await prefill(edge.map((id, i) => i > 32 ? 17 : id))
          check(compare(prefix, await forward(edge[32], 32, true)) === 0, 'Future-token leak')
          if (extras) {
            const controller = new AbortController()
            const submit = gpu.submit.bind(gpu)
            gpu.submit = encoder => { submit(encoder); controller.abort() }
            const before = gpu.submissions
            check(await prefill(edge, controller.signal) === undefined && gpu.submissions === before + 1, 'Expected cancellation')
            gpu.submit = submit
            check(compare(await prefill(promptIds), fresh) === 0, 'Reset mismatch')
          }
          if (rope) check((gpu.dispatches['rope.init'] ?? 0) === Number(Boolean(ropeTable)), 'Rebuilt table')
          if (products && arithmetic) check(gpu.productRange?.policy === arithmetic &&
            gpu.productRange.paths.length === info.config.layers, 'Missing range proof')
          if (head) {
            const { prompt } = fixture
            const options = { prompt, maxNewTokens: 5 }
            const ids = async extra => (await generate(candidate, { ...options, ...extra }, () => {})).ids
            check(String(await ids({})) === String(await ids({ selection: 'cpu' })), 'Greedy mismatch')
            const sampling = { temperature: 0.6, seed: 819 }
            check(String(await ids(sampling)) === String(await ids(sampling)), 'Sampling mismatch')
          }
          trials.push({ arm, ...(paired && { differences, serialDeltas }), productRange: gpu.productRange, effective, production, range, errors, boundaries, quality: extras && await quality(candidate, half, arm) })
        } finally { candidate.gpu.close() }
      }
      async function verifyRecovery(candidate, reason) {
        let prediction = await candidate.prefill(promptIds)
        const { batchPlan, batchFallback } = candidate.gpu
        check(batchFallback?.includes(reason) && batchPlan.tile === (extras ? 16 : 4) &&
          batchPlan.capacity === (extras ? 64 : 32) && !batchPlan.shapes && !batchPlan.attention,
          'Expected baseline recovery')
        const errors = []
        for (const [i, [id]] of steps.entries()) {
          errors.push({ ...verifyStep(prediction, i), baselineDelta: compare(prediction, batchLogits[i]) })
          if (i + 1 < steps.length) prediction = await candidate.forward(id, promptIds.length + i, true)
        }
        recoveries.push({ batchPlan, batchFallback, errors })
      }
      if (extras) {
        const masked = await open(epilogue ? undefined : head ? plans.at(-1) : precision || paired ? plans.find(p => p.arm === 'D') : undefined, {
          async requestAdapter(options) {
            const adapter = await api.requestAdapter(options)
            return { info: adapter.info, features: new Set(), requestDevice(descriptor) {
              check(!descriptor.requiredFeatures, 'Requested unavailable feature')
              return adapter.requestDevice(descriptor)
            } }
          },
        })
        try { await verifyRecovery(masked, 'Unsupported') }
        finally { masked.gpu.close() }
      }
      if (combined) {
        const retry = await open(plans.find(p => p.arm === 'D'))
        try {
          const kernel = retry.gpu.kernel.bind(retry.gpu)
          retry.gpu.kernel = (...args) => {
            if (args[0] === 'batch.swiglu') throw Error('Injected FFN setup failure')
            return kernel(...args)
          }
          matched('count/0', await retry.prefill(promptIds), true)
          const { batchPlan, batchFallback } = retry.gpu
          check(batchPlan.half && !batchPlan.qkv && !batchPlan.ffn &&
            batchFallback?.includes('Injected FFN'), 'Combined setup recovery failed')
          recoveries.push({ batchPlan, batchFallback })
        } finally { retry.gpu.close() }
      }
      if (rope) {
        const retry = await open(plans.at(-1))
        try {
          const { gpu } = retry
          const original = gpu.kernel.bind(gpu)
          gpu.kernel = (...args) => {
            if (args[0] === 'rope.lookup') throw Error('Injected lookup failure')
            return original(...args)
          }
          const fresh = await retry.prefill(promptIds)
          check(gpu.ropeFallback?.includes('Injected') && !gpu.batchFallback && !gpu.batchPlan.ropeTable &&
            gpu.batchPlan.half && gpu.batchPlan.qkv && gpu.batchPlan.ffn === 'swiglu' &&
            JSON.stringify(gpu.batchPlan.precision) === JSON.stringify(plans[1].precision) &&
            gpu.batchPlan.attention === plans[1].attention && !gpu.dispatches['rope.init'], 'Failed to recover trig graph')
          const productionDelta = match('B', 'count/0', fresh)
          recoveries.push({ productionDelta, batchPlan: gpu.batchPlan, ropeFallback: gpu.ropeFallback })
        } finally { retry.gpu.close() }
      }
      if (gate) {
        const selectedGate = await open(previous)
        try {
          const { gpu } = selectedGate
          const kernel = gpu.kernel.bind(gpu)
          gpu.kernel = (...args) => {
            if (args[0] === 'gate.tail') throw Error('Injected tail failure')
            return kernel(...args)
          }
          const prediction = await selectedGate.prefill(promptIds)
          check(gpu.batchFallback?.includes('Injected tail') && gpu.bytes === baselineBytes &&
            compare(prediction, priorLogits[0]) === 0 &&
            JSON.stringify(gpu.batchPlan) === JSON.stringify(trials[0].effective), 'Selected gate rollback')
          recoveries.push({ batchPlan: gpu.batchPlan, batchFallback: gpu.batchFallback, recoveredBytes: gpu.bytes })
        } finally { selectedGate.gpu.close() }
      }
      if (subgroups) {
        const masked = await open(head ? plans.find(p => p.arm === 'C') : plans.at(-1), {
          async requestAdapter(options) {
            const adapter = await api.requestAdapter(options)
            return { info: adapter.info, features: new Set(['shader-f16']), requestDevice(descriptor) {
              check(String(descriptor.requiredFeatures) === 'shader-f16', 'Requested unavailable subgroups')
              return adapter.requestDevice(descriptor)
            } }
          },
        })
        try {
          const { gpu } = masked
          check(compare(await masked.prefill(promptIds), priorLogits[0]) === 0 &&
            gpu.subgroupFallback === 'Unsupported subgroups' && gpu.bytes === baselineBytes &&
            JSON.stringify(gpu.batchPlan) === JSON.stringify(trials[0].effective), 'Feature rollback')
          recoveries.push({ batchPlan: gpu.batchPlan, reason: gpu.subgroupFallback, bytes: gpu.bytes })
        } finally { masked.gpu.close() }
      }
      if (epilogue || slabs) for (const plan of panels ?
        [plans.find(p => p.arm === 'D'), ...(refine ? [undefined] : [])] : slabs ?
        [plans.find(p => p.arm === 'D'), plans.find(p => p.arm === 'P')] :
        plans.filter(p => ['L256Both', 'L128B1'].includes(p.arm))) {
        // Reject the last fused binding, after serial and most of batch
        // have bound the cache (half experiment and FP32 production). Verify recovery before use.
        let allocated = 0, destroyed = 0
        const retry = await open(plan, {
          async requestAdapter(options) {
            const adapter = await api.requestAdapter(options)
            return { info: adapter.info, features: adapter.features, async requestDevice(descriptor) {
              const device = await adapter.requestDevice(descriptor)
              const create = device.createBuffer.bind(device)
              device.createBuffer = desc => {
                const buffer = create(desc)
                if (allocated || desc.label === 'blk.0.keys') {
                  allocated++
                  const destroy = buffer.destroy.bind(buffer)
                  buffer.destroy = () => { destroyed++; destroy() }
                }
                return buffer
              }
              const bind = device.createBindGroup.bind(device)
              let seen = 0
              device.createBindGroup = desc => {
                if (panels ? desc.label === 'rope.q' : desc.label === 'down.norm' && ++seen === 35) {
                  // Fail only the candidate. The same-capacity retry
                  // also binds rope.q when it preserves pruning.
                  device.createBuffer = create
                  device.createBindGroup = bind
                  throw Error('Injected late failure')
                }
                return bind(desc)
              }
              return device
            } }
          },
        })
        try {
          const { gpu } = retry
          check(allocated > 72 && allocated === destroyed, 'Leaked optional graph buffers')
          check(!gpu.submissions && gpu.epilogueFallback?.includes('Injected'), 'Missing transactional rollback')
          check(compare(await retry.prefill(promptIds), priorLogits[0]) === 0 && gpu.bytes === baselineBytes &&
            compare(await retry.forward(steps[0][0], promptIds.length, true), priorLogits[1]) === 0 &&
            JSON.stringify(gpu.batchPlan) === JSON.stringify(trials[0].effective), 'Incompatible rollback cache')
          recoveries.push({ production: !plan, allocated, destroyed, batchPlan: gpu.batchPlan, reason: gpu.epilogueFallback, bytes: gpu.bytes })
        } finally { retry.gpu.close() }
      }
      // Exercise separate-projection failure independently of lookup recovery.
      const retry = await open(epilogue || slabs ? { ...plans[0], prune: undefined, tiles: undefined, epilogue: undefined, down: undefined, gate: undefined, precision: undefined } : head && !subgroups ? { ...plans.at(-1), attention: 'combined' } : head && subgroups ? plans.find(p => p.arm === 'C') : down && variant === '3b' ? previous : paired ? plans.at(-1) : rope ? { ...plans[1], attention: undefined, precision: undefined, qkv: undefined, ffn: undefined } :
        precision && !products && variant === '3b' ? plans.find(p => p.arm === 'B') :
        attention ? (variant === '3b' ? plans.find(p => p.arm === 'C') : plans[1]) :
        extras ? plans.find(p => p.arm === (combined ? 'A' : 'D')) : plans.at(-1))
      try {
        const original = retry.gpu.kernel.bind(retry.gpu)
        let inject = true
        retry.gpu.kernel = (...args) => {
          // Both the selected gate and its rollback use split down.
          if ((inject || down) && (!head || !subgroups || args[1].includes('enable subgroups')) && args[0] === (gate ? 'gate.reduce' : down ? 'down.reduce' : attention ? 'attention' : 'gather.q4_0')) {
            inject = false
            throw Error('Injected candidate failure')
          }
          return original(...args)
        }
        if (subgroups) {
          const { gpu } = retry
          check(compare(await retry.prefill(promptIds), priorLogits[0]) === 0 &&
            gpu.subgroupFallback?.includes('Injected') && gpu.bytes === baselineBytes &&
            JSON.stringify(gpu.batchPlan) === JSON.stringify(trials[0].effective), 'Subgroup setup rollback')
          recoveries.push({ batchPlan: gpu.batchPlan, reason: gpu.subgroupFallback, bytes: gpu.bytes })
        } else if (gate) {
          const prediction = await retry.prefill(promptIds)
          const { batchPlan, batchFallback } = retry.gpu
          check(batchFallback?.includes('Injected') && !batchPlan.gate && retry.gpu.bytes === baselineBytes &&
            compare(prediction, priorLogits[0]) === 0 &&
            JSON.stringify(batchPlan) === JSON.stringify(trials[0].effective), 'Gate setup recovery failed')
          recoveries.push({ batchPlan, batchFallback, baselineBytes, recoveredBytes: retry.gpu.bytes })
        } else if (down) {
          const prediction = await retry.prefill(promptIds)
          const { batchPlan, batchFallback } = retry.gpu
          check(batchFallback?.includes('Injected') && !batchPlan.down && retry.gpu.bytes === baselineBytes &&
            batchPlan.half && batchPlan.ffn === 'swiglu' && batchPlan.qkv &&
            JSON.stringify(batchPlan.precision) === JSON.stringify(plans[0].precision) &&
            measure(prediction, priorLogits[0], true).pass, 'Down setup recovery failed')
          if (variant === '3b') check(compare(prediction, priorLogits[0]) === 0 &&
            JSON.stringify(batchPlan) === JSON.stringify(trials[0].effective), 'Expected original narrow graph')
          recoveries.push({ batchPlan, batchFallback, baselineBytes, recoveredBytes: retry.gpu.bytes })
        } else if (reuse) {
          const prediction = await retry.prefill(promptIds)
          const { batchPlan, batchFallback } = retry.gpu
          check(batchFallback?.includes('Injected') && batchPlan.half && batchPlan.qkv && batchPlan.ffn === 'swiglu' &&
            batchPlan.attention === plans.at(-1).attention && !batchPlan.precision, 'Reuse setup recovery failed')
          const delta = measure(prediction, fp32.subarray(0, 151936), true)
          check(delta.pass, 'Recovery logits')
          recoveries.push({ batchPlan, batchFallback, delta })
        } else if (precision) {
          const prediction = await retry.prefill(promptIds)
          const { batchPlan, batchFallback } = retry.gpu
          check(batchFallback?.includes('Injected') && !batchPlan.precision && batchPlan.half &&
            batchPlan.qkv && batchPlan.ffn === 'swiglu' && batchPlan.attention === plans[0].attention,
            'Expected original mixed graph')
          if (products) arithmetic = undefined
          matched('count/0', prediction, true, batchPlan.attention)
          recoveries.push({ batchPlan, batchFallback })
        } else if (attention) {
          const prediction = await retry.prefill(promptIds)
          const { batchPlan, batchFallback } = retry.gpu
          check(batchFallback?.includes('Injected') && !batchPlan.attention && batchPlan.half &&
            batchPlan.qkv === plans[0].qkv && batchPlan.ffn === plans[0].ffn &&
            JSON.stringify(batchPlan.shapes) === JSON.stringify(plans[0].shapes), 'Lost projection plan on recovery')
          const delta = measure(prediction, fp32.subarray(0, 151936), true)
          check(delta.pass, 'Recovery logits')
          recoveries.push({ batchPlan, batchFallback, delta })
        } else await verifyRecovery(retry, 'Injected')
      } finally { retry.gpu.close() }
    }
    async function stream(stop) {
      const controller = new AbortController()
      const pieces = []
      const summary = await generate(model, { prompt, maxNewTokens: 16 }, (text, id) => {
        pieces.push(text)
        if (stop && pieces.length === 3) controller.abort()
      }, controller.signal)
      const count = stop ? 3 : 16
      const { dispatches, prefillSubmissions } = summary
      check(summary.reason === (stop ? 'stopped' : 'length') && pieces.length === count &&
        summary.generated === count && summary.prefill === 'batch' && !summary.prefillFallback &&
        dispatches.attention === (prefillSubmissions + count - 1) * info.config.layers &&
        dispatches['ffn.swiglu'] === (count - 1) * info.config.layers &&
        dispatches['matvec.' + info.config.output] === count * 5 &&
        dispatches['greedy.final'] === count, 'Incomplete graph or stream')
      return { text: pieces.join(''), ids: summary.ids, dispatches }
    }
    const first = await stream(false)
    const stopped = await stream(true)
    const reset = await stream(false)
    check(first.text === '1, 2, 3, 4, 5, 6' && stopped.text === '1, ' &&
      JSON.stringify(first) === JSON.stringify(reset), 'Stream or reset mismatch')
    return { info, decisions, trials, recoveries, ...((combined || precision) && { exactControlVectors: controls.size }), ...(paired && { comparedVectors: controls.size }), first, stopped, reset: true }
  } finally { model.gpu.close() }
}

const args = process.argv.slice(2)
let plans
const alternate = args[0] === '--alternate'
const reuse = alternate || args[0] === '--reuse'
const down = args[0] === '--down'
const gate = args[0] === '--gate'
const refine = args[0] === '--refine'
const wide = refine || args[0] === '--wide'
const panels = wide || args[0] === '--panels'
const slabs = panels || args[0] === '--slabs'
const epilogue = args[0] === '--epilogue'
const head = args[0] === '--head' && { thresholds }
if (head) {
  const [lanes, threshold, minRows] = args.splice(1, 3).map(Number)
  assert.ok([8, 16, 32].includes(lanes) && thresholds.includes(threshold) && [1, 16, 32].includes(minRows))
  Object.assign(head, { lanes, threshold, minRows })
}
let subgroups = args[0] === '--subgroups'
const attention = slabs || epilogue || Boolean(head) || subgroups || gate || down || reuse || args[0] === '--attention'
const combined = args[0] === '--combined'
const products = args[0] === '--products'
const precision = products || args[0] === '--precision'
const rope = args[0] === '--rope'
const mixed = rope || precision || attention || combined || args[0] === '--mixed'
if (mixed) {
  args.shift()
}
if (args[0] === '--tiles') {
  args.shift()
  const [tile, capacity] = args.splice(0, 2).map(Number)
  assert.ok([8, 16, 32].includes(tile) && [64, 128, 256, 512].includes(capacity))
  plans = [{ tile, capacity: 32 }, { tile: 4, capacity }, { tile, capacity }]
}
const selected = args.length ? args : sizes
for (const size of selected) {
  if (wide) {
    assert.equal(size, '3')
    const base = wideArms(size).D
    const arms = refine ? refineArms(size, base, 'verify') : wideArms(size)
    plans = Object.entries(arms).map(([arm, plan]) => ({ arm, ...(plan ?? base) }))
  } else if (panels) {
    assert.equal(size, '3')
    const { B, C, D } = panelArms(size)
    const A = slabPlan(128)
    const G = { ...A, gate: { ...A.gate, panel: 'major' } }
    plans = Object.entries({ A, B, C, D, G }).map(([arm, plan]) => ({ arm, ...plan }))
  } else if (slabs) {
    assert.equal(size, '3')
    const arms = { A: slabPlan(), P: slabPlan(128), D: slabPlan(256) }
    for (const capacity of [64, 128, 256])
      arms['gateOnly' + capacity] = slabPlan(capacity, 'transpose', 'original')
    for (const order of ['transpose', 'group2', 'group4'])
      for (const capacity of [64, 128, 256]) arms[order + capacity] = slabPlan(capacity, order, order)
    plans = Object.entries(arms).map(([arm, plan]) => ({ arm, ...plan }))
  } else if (epilogue) {
    assert.equal(size, '3')
    const base = subgroupBase(size)
    const { A, B1, B2, Both } = epilogueArms(size, 'storage')
    const arms = { A, B1, B2, Both }
    for (const lanes of [64, 128, 256]) {
      arms['L' + lanes] = { ...base, epilogue: { lanes } }
      for (const policy of ['B1', 'B2', 'Both'])
        arms['L' + lanes + policy] = epilogueArms(size, 'final', lanes, policy).D
    }
    arms.P = arms.L128B1
    plans = Object.entries(arms).map(([arm, plan]) => ({ arm, ...(plan ?? base) }))
  } else if (head) {
    assert.ok(['3', '1.5'].includes(size))
    subgroups = size === '3'
    const arms = headArms(size, 'final', head.lanes, head.threshold, head.minRows)
    arms.P = { ...subgroupBase(size), q6Lanes: size === '3' ? 16 : 8 }
    plans = Object.entries(arms).map(([arm, plan]) => ({ arm, ...(plan ?? subgroupBase(size)) }))
  } else if (subgroups) {
    assert.equal(size, '3')
    plans = Object.entries(subgroupArms(size, 'final')).map(([arm, plan]) => ({ arm, ...(plan ?? subgroupBase(size)) }))
  } else if (gate) {
    assert.equal(size, '3')
    const base = gateBase(size)
    const arms = { ...gateArms(size, 'final'), ...gateArms(size, 'split'),
      M: { ...base, gate: { tail: 'mask' } }, T: { ...base, gate: { parts: 4, tail: 'prefix', fma: true } } }
    plans = Object.entries(arms).map(([arm, plan]) => ({ arm, ...(plan ?? base) }))
  } else if (down) {
    plans = Object.entries(downArms(size, 'final')).map(([arm, plan]) => ({ arm, ...(plan ?? selectedPlan(size)) }))
  } else if (reuse) {
    assert.equal(size, '3')
    plans = Object.entries(reuseArms(size, alternate ? 'alternate' : 'final')).map(([arm, plan]) => ({ arm, ...(plan ?? selectedPlan(size)) }))
  } else if (rope) {
    const { A } = finalists(size)
    const D = selectedPlan(size)
    plans = [{ arm: 'F', ...A, ropeTable: true }, { arm: 'D', ...D }, { arm: 'B', ...D, ropeTable: true }]
  } else if (attention) {
    plans = Object.entries(attentionArms(size)).map(([arm, plan]) => ({ arm, ...plan }))
    for (const { arm, attention } of plans.slice(1))
      plans.push({ arm: arm + '-fp32', tile: 16, capacity: 64, attention })
  } else if (mixed) plans = Object.entries(finalists(size)).map(([arm, plan]) => ({ arm, ...plan }))
  const variant = variantFor(size)
  if (combined) {
    const arms = combinations(variant)
    plans = [false, true].flatMap(half => Object.entries(combinations(variant, half))
      .map(([arm, plan]) => ({ arm: half ? arm : arm + '32', ...plan })))
    // Compare fusion bit-for-bit with the same attention on both sides.
    if (size === '3') plans.push({ arm: 'A37', ...arms.A, attention: 'combined' })
    plans.push({ arm: 'P', ...arms.D, ...(size === '3' && { attention: 'combined' }) })
  }
  if (products) {
    plans = Object.entries(productArms(size)).map(([arm, plan]) => ({ arm, ...(plan ?? selectedPlan(size)) }))
  } else if (precision) {
    const arms = precisionArms(size)
    plans = Object.entries({ ...arms, P: size === '3' ? arms.B : arms.A }).map(([arm, plan]) => ({ arm, ...plan }))
  }
  const { short: fixture, long: { promptIds: longIds } } = scalingProtocol(size).fixtures
  const boundaryIds = [...longIds, ...longIds, ...longIds.slice(0, 61), 17]
  const files = new Map([['/model.gguf', 'models/' + filename(variant)], ['/logits', 'artifacts/' + variant + '.f32']])
  const extras = mixed ? [] : undefined
  const digest = variant === '3b' && process.env.SOKU_3B_FP32
  const replay = digest && await expandedFixture(digest)
  function reference(path, flag, route, promptText = fixture.prompt, count) {
    const saved = replay && flag === '--fp32-logits'
    const args = saved ? [files.get('/model.gguf'), promptText, '--tokenize-only'] :
      [path, promptText, flag, files.get(route), ...count ? [String(count)] : []]
    const output = execFileSync('artifacts/reference', args,
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })
    const [prompt, ...rows] = output.split('IDS ')[1].trim().split('\n')
    const numbers = line => line.split(' ').map(Number)
    const decisions = saved ? replay(route) : rows.map(numbers)
    if (count) extras.push({ prompt: promptText, ids: numbers(prompt), route,
      continuation: decisions.map(row => row[0]) })
    else assert.deepEqual(numbers(prompt), fixture.promptIds)
    return decisions
  }
  const path = files.get('/model.gguf')
  execFileSync(process.execPath, ['scripts/models.js', variant], { stdio: 'inherit' })
  const steps = reference(path, '--logits', '/logits')
  // The direct GGUF CPU path may quantize activations. Independently
  // expand the same file with llama.cpp for a precision-matched control.
  files.set('/expanded', 'artifacts/' + variant + '-expanded.f32')
  const directory = !replay && await mkdtemp('artifacts/oracle-')
  const full = directory ? directory + '/model.gguf' : path
  try {
    if (!replay) execFileSync('llama-quantize', ['--allow-requantize', '--pure', path, full, 'F32'])
    const control = reference(full, '--fp32-logits', '/expanded')
    if (panels) {
      // All boundary cases are causal prefixes of this single 512-ID sequence.
      assert.equal(boundaryIds.length, 512)
      files.set('/kv', 'artifacts/' + variant + '-kv.f32')
      if (!replay) execFileSync('artifacts/reference', [full, '--fp32-kv', files.get('/kv')], { input: boundaryIds.join(' ') })
    }
    if (mixed) {
      const prompts = [
        '日本の首都はどこですか？',
        'What is 17 plus 26? Answer with a number.',
        'Explain why ice floats in one sentence.',
        'Read the list and name the final color. ' + 'red blue green '.repeat(80) + 'purple',
        scalingProtocol(size).fixtures.long.prompt,
      ]
      for (const [i, prompt] of prompts.entries()) {
        const route = '/extra-' + i
        files.set(route, 'artifacts/' + variant + '-extra-' + i + '.f32')
        reference(full, '--fp32-logits', route, prompt, 4)
      }
    }
    assert.deepEqual(control.map(s => s[0]), steps.map(s => s[0]), 'Different oracle prefixes')
  } finally {
    if (directory) {
      await unlink(full).catch(error => { if (error.code !== 'ENOENT') throw error })
      await rmdir(directory)
    }
  }
  assert.equal(steps.length, 16)
  assert.ok(steps.filter(([, margin]) => margin > 1).length >= 3)
  const sampleWeights = precision && !products && weights(await readFile(path), variant)
  // The old default keeps the narrower fallback tile on split-K failure.
  const previous = size === '3' && { ...selectedPlan(size), gate: { fma: true, tail: 'adaptive' },
    down: { ...subgroupBase(size).down, shape: subgroupBase(size).shapes.ffn_down } }
  const input = { refine, wide, panels, slabs, epilogue, previous, head, subgroups, gate, down, reuse, rope, products, precision, sampleWeights, variant, fixture, steps, plans, extras, combined, attention, boundaryIds }
  const dawn = await exercise(input, { api, runtime, capture, read: path => readFile(files.get(path)) })
  await withChrome(files, async (browser, origin) => {
    const page = await browser.newPage()
    await page.goto(origin)
    const chrome = await page.evaluate(exercise, input)
    assert.deepEqual(chrome.first, dawn.first)
    const record = { revision: execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
      browser: browser.version(), ...(digest && { fp32Digest: digest }), oracle: 'llama.cpp bb4caa754', fixture, extras, dawn, chrome }
    await writeFile((refine ? 'artifacts/refine-scaling-' : wide ? 'artifacts/wide-scaling-' : panels ? 'artifacts/panels-scaling-' : slabs ? 'artifacts/slabs-scaling-' : epilogue ? 'artifacts/epilogue-scaling-' : head ? 'artifacts/head-scaling-' : subgroups ? 'artifacts/subgroups-scaling-' : gate ? 'artifacts/gate-scaling-' : down ? 'artifacts/down-scaling-' : alternate ? 'artifacts/alternate-scaling-' : reuse ? 'artifacts/reuse-scaling-' : products ? 'artifacts/products-scaling-' : rope ? 'artifacts/rope-scaling-' : precision ? 'artifacts/precision-scaling-' : attention ? 'artifacts/attention-scaling-' : combined ? 'artifacts/combined-scaling-' : mixed ? 'artifacts/mixed-scaling-' : plans ? 'artifacts/tiles-scaling-' : 'artifacts/scaling-') + size + '.json', JSON.stringify(record, null, 2) + '\n')
    if (mixed) for (const backend of [chrome, dawn]) for (const trial of backend.trials) {
      if (refine) assert.ok(matchesRefinements(trial.effective, plans.find(p => p.arm === trial.arm).tiles.refine))
      if (combined || attention || precision) {
        const control = backend.trials.find(t => t.arm === (attention || trial.effective.half ? 'A' : 'A32'))
        const ids = t => t.quality.map(q => q.ids)
        if (epilogue || precision && trial.effective.precision?.products) {
          if (JSON.stringify(ids(trial)) !== JSON.stringify(ids(control)))
            console.log('Review free generation differences', size, trial.arm)
        } else assert.deepEqual(ids(trial), ids(control))
      }
      const results = [...(trial.serialDeltas ?? []), ...trial.errors, ...trial.quality.flatMap(q => q.comparisons),
        ...trial.boundaries.flatMap(b => [b.prefill, b.decode, ...Object.values(b.versusA ?? {})])]
      const failed = results.filter(r => r?.pass === false)
      if (failed.length) {
        console.error('Rejected', size, trial.effective, failed.length, failed[0])
        process.exitCode = 1
      }
    }
    for (const [name, result] of Object.entries({ chrome, dawn })) {
      if (rope) {
        const trial = result.trials.find(t => t.arm === 'B')
        const extra = trial.quality.flatMap(q => q.comparisons)
        const edges = trial.boundaries.flatMap(b => [b.prefill, b.decode])
        const checks = [...trial.errors, ...extra, ...edges]
        assert.equal(extra.length, extras.reduce((sum, x) => sum + x.continuation.length, 0))
        console.log(size, name, 'B counting, extra, boundary, greedy matches, total, high-margin',
          trial.errors.length, extra.length, edges.length, checks.filter(c => c.greedy === c.winner).length,
          checks.length, checks.filter(c => c.margin > 1).length)
      }
      console.log(size, name, result.first.text, 'maximum direct and FP32 errors',
        ...['max', 'fp32Max'].map(key => Math.max(...result.decisions.map(s => s[key]))))
    }
  }, precision ? 'tests/range.js' : undefined)
}
