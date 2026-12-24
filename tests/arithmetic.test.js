import assert from 'node:assert/strict'
import test from 'node:test'
import { chooseProduct, weightBound, policies } from '../src/products.js'
import { supported } from '../src/panels.js'
import { models } from '../src/gguf.js'
import { selectedPlan } from '../bench/tiles/precision.js'

test('all finite Q4 scale encodings bound every rounded code and short partial', () => {
  const block = new Uint8Array(18)
  const view = new DataView(block.buffer)
  for (let bits = 0; bits < 65536; bits++) {
    view.setUint16(0, bits, true)
    const scale = view.getFloat16(0, true)
    if (!(Math.abs(scale) <= 65504 / 8)) {
      assert.throws(() => weightBound(block))
      continue
    }
    const bound = weightBound(block)
    const policy = chooseProduct('short', bound)
    for (let code = -8; code < 8; code++) {
      const w = Math.abs(Math.f16round(scale * code))
      assert.ok(w <= bound)
      if (chooseProduct('direct', bound)) assert.ok(Math.f16round(w * 65504) <= 65504)
      if (policy) {
        const product = w * (policy === 'short' ? 65504 : 1024)
        assert.ok(4 * product * (1 + 2 ** -10) ** 4 + 1 < 65504)
        let sum = 0
        for (let i = 0; i < 4; i++) sum = Math.f16round(sum + Math.f16round(product))
        assert.ok(Number.isFinite(sum))
      }
    }
  }
  assert.equal(chooseProduct('packed', 1), 'packed')
  assert.equal(chooseProduct('direct', 1.001), false)
  assert.equal(chooseProduct('short', 0.25), 'checked-short')
  assert.equal(chooseProduct('short', 16), false)
})

test('experimental products need half panels, supported limits and known policies', () => {
  const valid = (policy, f16 = true, bytes = 16384) =>
    supported({ ...selectedPlan('3'), precision: { products: 'all', policy } },
      models['3b'], { maxComputeWorkgroupStorageSize: bytes }, new Set(f16 ? ['shader-f16'] : []))
  for (const policy of policies) {
    assert.ok(valid(policy))
    assert.ok(!valid(policy, false))
    assert.ok(!valid(policy, true, 2048))
  }
  assert.ok(!valid('checked-short'))
  assert.ok(!valid('unknown'))
})
