# Prefill activation storage and product precision for #42

The [#45 follow-up](products.md) isolates guard, conversion and
reduction costs against the production plan selected here.

## Experiment

The [plans](../bench/tiles/precision.js) start with #40's fused mixed
projections and #41's tiled attention on 3B. All use 64-ID chunks,
FP32 residuals and KV, the same weight bytes and the existing decode
graph. Only the experimental plans request the following changes.

| Arm | RMSNorm storage | Fused SwiGLU storage | QKV, gate/up and down products |
| --- | --- | --- | --- |
| A | FP32 | FP32 | FP32 |
| B | FP16 | FP16 | FP32 |
| C | FP32 | FP32 | guarded FP16 |
| D | FP16 | FP16 | guarded FP16 |

N and G screen the two stores separately. Q, F and L screen the product
change on grouped QKV, fused gate/up and down respectively. P loads
without an override. The attention output and vocabulary projections
remain unchanged in every arm.

**Stores.** RMSNorm reduces and scales in FP32. Fused SwiGLU evaluates
the activation in FP32. A direct producer clamps its completed result to
±65504 and narrows once in the store. The consumer loads a vector of
four halves into the same workgroup panel. There is no duplicate slab
or conversion dispatch. B saves 128 × (width + hidden) allocated bytes
per graph. At 3B this is 1,671,168 bytes. On a full 64-row chunk each
normalized scalar otherwise undergoes conversion in 160 QKV channel
tiles or 344 gate/up tiles, and each activated scalar in 128 down tiles.
These are logical counts. Cache traffic, bandwidth, occupancy and
hardware instruction throughput were not measured.

**Products.** Weight expansion still multiplies the signed code by
its GGUF scale in FP16. For finite half operands, if both magnitudes
in any lane exceed one, the [kernel](../src/q4.js) conservatively
widens the entire vector before multiplication. Otherwise every
product is in range. It multiplies two vec4h values, bitcasts the four
products to two u32 words and unpacks each pair to FP32. It sums
(x + y) + (z + w) in FP32, then updates the FP32 channel accumulators.
No half dot or saturation is used. A preliminary direct widening
expression failed the Dawn rounding probe for 65504 × 0.75 plus
4863 × 0.75. It returned 52775.25 instead of 52767.25. The explicit
bit representation makes that rounding observable in the test.

**Recovery.** The optional plan requires shader-f16 and the shape,
storage and binding limits for the combined kernels. A recoverable
setup failure rolls back all trial allocations and tries the original
fused mixed plan, including the selected attention. The existing
reference attention, separate projections and FP32 fallbacks remain
available. A missing optional feature never forces a half shader.
Device loss and errors after submission propagate.

## Reproduction

Use the [reference Mac and oracle](scaling.md#run-the-checks) on a
clean committed source tree. Keep the GPU exclusive and run commands
serially. Use a fresh artifacts directory for the comparison.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run test:smoke
npm run test:gpu
npm run models
npm run models -- 1.5b 3b
mkdir -p artifacts
c++ -std=c++17 -O2 -I/opt/homebrew/include tests/reference.cpp -L/opt/homebrew/lib -lllama -o artifacts/reference
npm run test:real
npm run test:prefill
npm run test:scaling
npm run test:mixed
npm run test:combined
npm run test:precision
npm run bench:precision -- --mode screen
npm run bench:precision -- --mode final
npm run bench:precision -- --mode final --tag repeat
npm run bench:precision -- --mode stores --model 3
npm run bench:precision -- --mode production
node bench/tiles/report.js --precision docs/evidence/precision/*-precision-*.json > docs/precision-results.md
npm ci --ignore-scripts --prefix bench/compare
npm run bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
```

The [operator checks](../tests/combined.js) cover both layouts and
all three model shapes, including 35 live rows and poisoned outputs.
They compare direct stores to rounded FP32 results and use a separate
[CPU reference](../tests/products.js) for binary16 operands and
products, FP32 reduction and residual addition. The first extreme
row starts with 65504 followed by ones. It exposes half accumulation
and exercises recovery with weight 2. Other rows isolate ties,
underflow and a negative extreme.

The [model checks](../tests/scaling.js) retain the [FP32 gates](scaling.md#correctness-criteria)
and [mixed gates](mixed.md#acceptance-fixed-before-screening).
They require zero maximum logit delta within each arithmetic group
(A/B/P and C/D) on 16 counting steps, 19 or 20 additional teacher-forced
steps and 14 boundary vectors including cached decode. The extra
prompts also run freely for up to 24 IDs. Each A record samples
the final 33 rows of the 225-ID fixture and channel zero of the last
layer's gate, up and down matrices. The [sample](../tests/range.js)
counts rounding, overflow and nonzero products rounded to zero before
recovery. Maximum error includes recovery. This sample does not bound
all products in the model.

The [runner](../bench/tiles/workload.js) keeps a loaded graph per arm
and checks effective plans, dispatches and matched IDs. It records first
use and warmup separately. Screening rotates six arms. Confirmation
rotates four arms and reverses the second cycle for eight paired trials.
The stores-only repeat and A/P production runs use 16 trials. Stops follow the trial order
or 24 alternating pairs for production. Append `--model 3 --tag repeat`
to repeat one model. Each isolated sample covers 16 dispatches on 32
rows divided by 16. After a warmup, seven samples use GPU timestamps
when available or host time from encoding through queue completion
after a drain. The RMSNorm sample includes its store. Requested buffer
sizes exclude runtime and driver allocations.

## Correctness

Measured revision `20e6c9b2eaf8868940483900610345f1627644cd` includes
main through #41. The [18 operator configurations](evidence/precision/combined-operators.json)
passed on both backends. The table gives the worst per-step RMS and
maximum absolute error over the count and extra prompts versus expanded
llama.cpp, and over 33/63/64/65/225/480/511 IDs and subsequent decode
versus the FP32 batch control. Chrome and Dawn agreed at the precision
shown. The arithmetic prompt ended one step early on both larger models.

| Model and raw run | Vectors per arm | A/B/P RMS | A/B/P max | C/D RMS | C/D max |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0.5B](evidence/precision/precision-scaling-0.5.json) | 50 | 0.00465 | 0.02581 | 0.00572 | 0.03257 |
| [1.5B](evidence/precision/precision-scaling-1.5.json) | 49 | 0.01089 | 0.04101 | 0.00900 | 0.03411 |
| [3B](evidence/precision/precision-scaling-3.json) | 49 | 0.00808 | 0.04235 | 0.01216 | 0.05616 |

No greedy mismatch, nonfinite logit or free generation ID difference
occurred. Direct storage preserved every compared logit within each
arithmetic group. Causal prefixes, cancellation and fresh sequences
passed. Masking shader-f16 selected FP32. Injecting failure at graph
setup recovered A with both fusions intact.

| Sample | Products | Rounded | Rounded to zero | Peak magnitude | Max product error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 219648 | 192876 | 6 | 1.2131 | 0.000235 |
| 1.5B | 397056 | 342497 | 3 | 1.9268 | 0.000488 |
| 3B | 498432 | 439634 | 9 | 3.3757 | 0.000678 |

None of these samples overflowed or required recovery. The synthetic
down projection tested recovery and accumulation beyond 65504.

## Screening and selection

See the [per-trial records, medians, ranges and paired wins](precision-results.md).
Screens and both four-arm confirmations used `20e6c9b`. All timings
below are milliseconds on the M4 Max. We monitored local GPU jobs
before and during timed runs and waited for other work to finish.
Chrome and Dawn ran serially. No timing from an overlapping run was used.

**Reject C and D.** On Chrome 3B the isolated 32-row QKV median rose
from 0.0819 to 0.1475 with Q, fused SwiGLU from 0.4055 to 1.1551
with F, and down from 0.4628 to 0.7782 with L. The first screen
included large first-round outliers. Over eight paired 225-ID requests
A/B/C/D medians were 309.6/296.6/670.9/666.2. The repeat measured
321.6/299.3/703.6/677.2. This tests the guarded implementation with
explicit product rounding. It cannot isolate the cost of the guard,
the unpack or the hardware multiply.

**Select both stores for 3B only.** B won only four of eight 225-ID
Chrome pairs in each confirmation, despite lower medians. It won
13 of 16 at 480 IDs. To separate close storage results from the much
slower product arms, revision `0e1d6b5` added a 16-round A/N/G/B test
with the same runtime. On 225 IDs Chrome medians were respectively
319.7, 333.6, 323.5 and 308.6. B won 12 pairs with a median paired
delta of −10.2. It won all 16 at 480 and 12 each on the two short
workloads. Dawn B won 11/16 and 12/16 on 225 and 480. Neither store
alone matched this consistency. On 1.5B the 225-ID Chrome median
changed by −0.5% and +1.4% across the two confirmations. On 0.5B
the 225-ID gains were small in absolute time and the long and short
total times were mixed. Both smaller models retain A.

## Unforced default and setup

Revision `b70b5748f8937945b581612411064a90f55f71a6` enabled both
stores for 3B. The [selected operator run](evidence/precision/selected/combined-operators.json)
and [0.5B](evidence/precision/selected/precision-scaling-0.5.json),
[1.5B](evidence/precision/selected/precision-scaling-1.5.json) and
[3B](evidence/precision/selected/precision-scaling-3.json) checks
verified unforced P, injected recovery and missing shader-f16.
The 3B default selected both direct stores, grouped QKV, fused
SwiGLU and combined attention. The other sizes selected A. The
injected 3B setup failure reverted to A with the same logits.

| 3B IDs | Chrome A → P first ID | P wins / 16 | Dawn A → P first ID | P wins / 16 |
| --- | ---: | ---: | ---: | ---: |
| 225 → 17 | 305.6 → 290.9 | 12 | 300.5 → 289.4 | 9 |
| 480 → 17 | 602.3 → 579.6 | 14 | 636.7 → 601.1 | 14 |
| 42 → 17 | 60.4 → 59.8 | 14 | 63.4 → 60.0 | 10 |
| 42 → 49 | 60.8 → 58.4 | 16 | 59.0 → 57.6 | 10 |

[Chrome](evidence/precision/run-precision-production-3-chrome.json)
225-ID prefill fell from 304.6 to 289.9, decode changed from 269.5
to 270.2 and total fell from 574.8 to 561.7. Both used four submissions
and 1180 dispatches to first ID. The largest projection panel remained
6144 bytes. Requested GPU bytes fell from 2036014528 to 2034343360.
Median stop latency fell from 73.5 to 69.5 on Chrome and 77.5 to
72.5 on [Dawn](evidence/precision/run-precision-production-3-dawn.json).
All four Chrome total medians improved. Dawn short total changed by
+0.4 ms and the other three improved. All benchmark continuations
matched. On 0.5B and 1.5B the Chrome first-ID medians differed by
less than 1% on the identical paths.

In the multi-graph run Chrome P took 3329.6 to load versus 2421.8
for A. Dawn P took 26.3 for batch setup versus 13.3. Each was a
single observation with A loaded first and still resident when P
loaded. Revision `9f2bf8b4290441e553e03e3b6907d3c60e32dbdf`
added [a startup check](../bench/tiles/startup.js) with identical
runtime sources. Run `node bench/tiles/startup.js` after preparing the
models and artifacts directory. It destroys each device before the
next load and reverses order on alternate rounds. These are fresh
devices with potentially warm caches. The [eight pairs](evidence/precision/precision-startup.json)
did not reproduce the large differences.

| Backend | Ready A → P | Batch setup A → P | First-use TTFT A → P |
| --- | ---: | ---: | ---: |
| Chrome | 2339.1 → 2362.1 | 2.6 → 2.8 | 258.2 → 245.9 |
| Dawn | 2164.1 → 2082.4 | 11.9 → 13.7 | 274.4 → 263.0 |

The batch graph is built lazily after load. First-use TTFT includes
that setup. The [Series 3 refresh](benchmarks.md) used `9f2bf8b`.
An initial attempt overlapped another GPU benchmark and was stopped
and discarded. The [completed comparison](evidence/compare/2026-12-23T09-28-32.073Z.json)
preserves the existing protocol and N/A reasons. Soku and WebLLM
3B 225-ID first-ID medians were 288.9 and 275.0 respectively.
These engines use different formats. Only the within-Soku pairs
above inform the adoption decision.

## Validation record

The selected runtime tree is `40ae7d610bcde22e791966ad8428457f13cce36d`
at both `b70b574` and `9f2bf8b`. The subsequent report commit changes
only documentation and evidence. All sizes used the pinned files and
llama.cpp build 10566 at bb4caa754.

* AC1 passed locally. Clean install, build, 52 unit tests, smoke and
  native GPU checks passed, including both layouts and direct stores.
* AC2 passed locally. Both model commands verified all four SHA-256
  digests. Real generation, prefill, scaling, mixed, combined, attention
  and precision suites passed. See the [selected verification files](evidence/precision/selected/)
  for both runtimes. On the long color prompt all 0.5B arms answered
  green instead of purple. This pre-existing error was unchanged.
* AC3 and AC4 use the [paired trials](precision-results.md) and
  [startup measurements](evidence/precision/precision-startup.json).
  The product arms remain opt-in experimental controls only.
* AC5 includes the [refreshed table](benchmarks.md) and archived raw
  data. Both reports regenerated byte-for-byte. The local workflow
  checks passed. Hosted CI still needs to run on the eventual PR head.
  Recheck main and rerun affected measurements if it changes before
  merge. Publication checks follow a complete merge and Issue closure.
