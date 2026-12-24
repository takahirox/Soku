# Q4 prefill arithmetic for #45

## Policies and scope

A loads without a plan override. It uses FP16 panels, FP32 products and
accumulation, grouped QKV, fused SwiGLU and 64-ID slabs. Only 3B uses
direct half stores from RMSNorm and SwiGLU and combined attention.
The [experimental plans](../bench/tiles/precision.js) keep these choices
fixed. All run the same browser/native graph. Decode, residuals, KV,
attention, output projection and greedy selection are unchanged.

| Arm | Product and reduction | Range check |
| --- | --- | --- |
| A | Widen both operands, FP32 dot | None per dot |
| G | Explicit half bits, unpack, pairwise FP32 sum | Original #42 guard |
| B | Same explicit representation | Load-time bound or FP32 |
| H | Convert vector product directly to FP32, pairwise FP32 sum | Original guard |
| D | Same direct conversion | Load-time bound or FP32 |
| S | Widen the result of a four-term half dot | Load-time bound, input check or FP32 |
| R | Widen operands, FP32 multiply, explicit pairwise sum | None per dot |

The [shader generator](../src/products.js) keeps the long-running sum
in FP32 in all cases. The original guard widens the entire vector before
multiplication if any lane has both magnitudes above one. The compiler
may fuse or reassociate expressions. Neither backend exposes Metal
machine instructions through this harness. Timing a bitcast expression
does not establish that a bitcast instruction exists.

## Safety

During experimental setup, after SHA-256 and model validation and before
repacking, scan the sign-masked binary16 scale at every 18-byte Q4 block
boundary. Positive encodings order by magnitude. For a block with scale
s, the integer code lies in [−8, 7]. The upper endpoint 8 × |s| is
exactly representable even for a subnormal scale, provided it is finite
and at most 65504. Reject an invalid expansion. Rounding a smaller
magnitude to either adjacent half cannot exceed this endpoint. Use the
largest bound W across all matrices sharing a kernel in each layer.
The same proof covers GGUF and split because packing preserves the bits.
The pinned weights are unchanged. The production control skips the scan.

For finite producer outputs, either the direct store or the panel load
clamps inputs to ±65504 before narrowing. At W ≤ 1, every product is in
range. B and D use A for a whole projection group if W > 1. S uses a
short dot unconditionally at W ≤ 0.24. Otherwise at W ≤ 15 it tests all
four input magnitudes against 1024 before multiplying and uses A for a
failing vector. Above 15 it uses A throughout the group. Thus every
eligible partial result has absolute sum bounded before rounding by
4 × max(65504 × 0.24, 1024 × 15). Even inflating this by
(1 + 2⁻¹⁰)⁴ for one multiply and up to three additions and adding one
for subnormal error gives less than 65504. This covers any four-term
reduction tree, cancellation and fusion. No product is clipped.

[CPU tests](../tests/arithmetic.test.js) enumerate all scale encodings
and codes. [GPU tests](../tests/combined.js) exercise 35 rows, both
layouts, all model shapes, separate and fused writes, bias, residual
addition, ties, underflow and extreme finite values. Direct and short
expressions are checked against independent FP32 arithmetic with
rounding error allowances. The [probe](../tests/dot-probe.js) records
FP32, explicitly rounded product and half-tree references separately.
Optional setup still uses atomic rollback. Missing half support selects
FP32. Device loss propagates.

## Reproduction

Use the [reference Mac and oracle](scaling.md#run-the-checks), an idle
GPU and committed sources. Run serially. The nested install is only for
the Series 3 comparison.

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
npm run test:attention
npm run test:precision
npm run test:products
npm run bench:products -- --mode screen
npm run bench:products -- --mode final
npm run bench:products -- --mode production
npm ci --ignore-scripts --prefix bench/compare
npm run bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
```

The [screen](../bench/tiles/arithmetic.js) uses one verified model per
backend. After a 225-ID prefill, reuse the first 32 rows of the final
normalization and gate slabs with layer-zero weights. The fixed inputs
remain resident, with separate outputs to avoid overwriting the down
input. Each projection launches 32 rows divided by the actual tile
height in Y. Before running even diagnostic unguarded dots, check the
actual staged input maximum times W ≤ 15360. This permission applies
only to that frozen sample. Micro uses the same gate input and 32
expanded gate weight rows. Each of 8192 invocations consumes 256
indexed pairs of vec4h and stores a distinct FP32 output. Two extra
controls widen and sum both operands without multiplication.

Divide each GPU timestamp interval by 16 dispatches. After a warmup,
rotate the order once per arm. Read back a separate single dispatch
per arm and compare against A (direct widening for conversion only).
QKV differences cover Q. The operator tests independently check K and V.
Guard contrasts are G − B and H − D. Representation contrasts are
G − H and B − D. Their difference of differences G − B − H + D is
the interaction. R − A tests explicit reduction. All contrasts are
differences of medians in a particular kernel, including compiler
effects, data movement and scheduling. They cannot be added as
independent instruction costs.

## Numerical observations

[Operator evidence](evidence/products/products-operators.json) covers 48
configurations per backend. The single-dot observations agreed on Chrome
and Dawn. For 65504 followed by three ones, each times 0.75, A's CPU
reference gives 49130.25. Explicit unpack gave 49122.25, direct
conversion 49130.25 and short dot 49120. At 2⁻¹⁴ × 2⁻¹¹ direct kept
2⁻²⁵ while unpack and short dot returned zero. Four positive products
of magnitude 65504 × 0.21875 gave 57316 in FP32, 57312 with unpack
and 57315 with either direct expression. The last value is consistent
with one rounded product and three full products. The initial probe
assumed either all lanes rounded or none. The revised probe enumerates
the 16 lane choices. It does not infer a particular instruction sequence
or guarantee native half multiplication. The model gates were unchanged.

Worst per-step RMS / maximum absolute logit error over both backends
for each [scaling run](../tests/scaling.js) follows. All count and extra
prompts use the independent expanded llama.cpp control. The seven
boundary lengths 33/63/64/65/225/480/511 and the following cached
decode use the verified FP32 graph on identical prefixes.

| Model | Vectors per arm and backend | A | G | B | H | D | S | R |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| [0.5B](evidence/products/products-scaling-0.5.json) | 50 | .00465 / .02581 | .00572 / .03257 | .00438 / .02460 | .00468 / .02027 | .00392 / .02007 | .00802 / .04823 | .00519 / .04139 |
| [1.5B](evidence/products/products-scaling-1.5.json) | 49 | .01089 / .04101 | .00900 / .03411 | .00615 / .02852 | .01161 / .04374 | .00760 / .02980 | .00904 / .04159 | .01074 / .04214 |
| [3B](evidence/products/products-scaling-3.json) | 49 | .00808 / .04235 | .01216 / .05616 | .01117 / .05770 | .01518 / .07299 | .00772 / .03636 | .01930 / .10163 | .00878 / .04232 |

Every full vector was finite and met the existing 0.1 RMS and 0.5
maximum limits. All greedy IDs matched, including every margin above
one. Free generations agreed within each size. The 0.5B color answer
remained green instead of purple. Causal prefix invariance, cancellation,
fresh state, masking shader-f16 and injected setup failure passed.

| Model | Groups | B or D eligible QKV / FFN / down | S unconditional / checked / FP32 |
| --- | ---: | ---: | ---: |
| 0.5B | 72 | 21 / 19 / 19 | 1 / 71 / 0 |
| 1.5B | 84 | 24 / 20 / 7 | 0 / 84 / 0 |
| 3B | 108 | 30 / 21 / 8 | 3 / 103 / 2 |

## Operator diagnosis

The [factorial tables](product-costs.md) include all models, both
backends, raw samples, ranges and output comparisons. On 3B Chrome
the original guard cost 57, 598 and 201 µs per 32-row dispatch at
fixed explicit unpack for QKV, fused SwiGLU and down respectively.
At fixed direct conversion the contrasts were 51, 629 and 164 µs.
Packing without a guard added 4, 102 and 41 µs. The interactions
were +6, −31 and +37 µs. Dawn showed the same ordering. The guard
dominates the rejected expression, especially in the dual projection.
The conversion-only micro controls tied at 32.77 µs on 3B, near the
resolution of these quantized samples. The operator results show why
isolated conversion alone cannot predict the fused cost.

For 3B Chrome the unguarded direct and explicit FP32 reductions both
took 315 µs on fused SwiGLU, versus 356 µs for A. A short dot on the
fixed safe input took 340 µs but checking the input increased it to
553 µs. Most real groups require this check. Advance D, S and R for
end-to-end testing. G, B and H did not improve the primary projections.

## Paired measurements

**Refs #45. Retain the FP32 default and hold merge.** Direct
conversion and explicit FP32 reduction improved first-token latency
on Chrome 3B in both production passes. The Dawn finalist results
and variability in total request time warrant a repeat before
selecting either path. The short dot was consistently slower.

The [paired report](product-trials.md) links every retained request,
including first use, warmups, eight measured rounds, cancellation
samples and the fresh request after cancellation. Each round ran all
arms on the same four workloads. Order rotated for four rounds and
reversed in the second cycle. Compare arms within one file. The
following 3B results show warm median time to first ID at 225 → 17
in ms. Parentheses count wins over A. The last two columns give
median **paired differences** in total request time, in ms. Negative
values favor the candidate.

| Backend and pass | A | D | S | R | D − A total | R − A total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome retry | 310.8 | 304.6 (6) | 414.2 (0) | 297.4 (6) | −14.4 | −12.7 |
| Chrome confirm | 279.5 | 269.8 (4) | 384.1 (0) | 269.9 (6) | 0.0 | −14.5 |
| Dawn confirm | 319.1 | 311.2 (4) | 443.4 (0) | 328.3 (3) | +6.0 | +24.7 |
| Chrome production | 303.9 | 289.4 (6) | — | 297.8 (6) | −11.3 | −6.5 |
| Chrome production confirm | 250.8 | 241.0 (6) | — | 240.7 (8) | −7.5 | −10.8 |

S lost every 225- and 480-ID first-token pair at all three sizes on
both backends. Its checked path covers 103 of 108 groups on 3B.
In the Chrome confirmation, the 480-ID median rose from 545.3 to
754.3 ms and median cancellation from 71.0 to 96.5 ms. Drop S.

D beat A on some Chrome runs. The 480-ID paired total difference
went from +0.8 ms to −15.7 ms between finalist runs. On 3B Dawn it
was +9.4 ms and the extended decode case was +42.0 ms. On 1.5B
Chrome D won only three of eight 225-ID first-token pairs. The 0.5B
Chrome gain of 0.7 ms in paired first-token latency came with a
0.4 ms increase in paired total time. R, the FP32 reduction control,
also improved Chrome prefill. The 3B Dawn confirmation showed
18.6 ms slower paired decode and only two total-time wins at 225 IDs.
These results give no clear reason to attribute Chrome gains to
half multiplication.

### Production and fallback

Production mode compares A (unforced) to P (the frozen pre-experiment
plan) and repeats D and R. On the first Chrome 3B production pass,
P took 301.6 ms to first ID at 225, winning four pairs. On repeat
A and P both took 250.8 ms, again splitting the wins evenly.
P and A used identical plans, counters
and continuations. Cancellation after the first slab at 480 IDs
took 70.0 / 70.4 / 68.4 / 66.3 ms for A / P / D / R on the first pass
and 59.7 / 59.7 / 57.9 / 56.3 ms on repeat (24 alternating rounds).
All arms used four prefill
submissions and 1180 dispatches at 225, a 6144-byte maximum projection
panel and 2,034,343,360 requested GPU bytes. The corresponding
allocations were 438,845,376 and 1,094,913,984 bytes on 0.5B and 1.5B.

On the first Chrome 3B production pass, load through queue drain took
2549 / 3088 / 3379 / 3689 ms, including a 58.1 ms scan for D and
62.8 ms for R. On repeat it took 2485 / 2224 / 2224 / 2211 ms.
First-use TTFT was 254.7 / 261.0 / 246.5 / 240.2 ms on the first pass
and 251.7 / 245.9 / 239.1 / 235.5 ms on repeat. Each arm loads once
in fixed order, so cache state confounds differences in startup.
The report separates setup, lazy batch setup and first-use TTFT.
The JSON includes per-layer paths and scan cost in `configs[arm].range`.
A and P skip this scan. D used FP32 in 49 of 108 groups on 3B.

Verified actual plans and counters against the
[continuation checks](evidence/products/continuations.json). The
earlier pass overlapping mediaanalysisd contributes no timing data.
All retained runs used hardware Metal, shader-f16, split weights,
the selected fusion and attention paths and 64-ID slabs. There were
no unexpected fallbacks. Rechecked the archived missing-feature and
injected-failure tests for all sizes on both backends. They selected
FP32 panels and rolled back experimental products respectively.

### Regenerate the paired report

Use a clean tree and a fresh artifacts directory. Monitor Metal
AppUsage deltas with `ioreg -r -c AGXDeviceUserClient -d 1` before
and during each command. Wait for other workloads to finish. We
sampled every ten seconds and excluded whole backend runs when
another GPU job overlapped, retaining normal desktop activity.
The tags run, retry, repeat and confirm distinguish independent
invocations. To repeat 3B append `--model 3 --tag confirm`.
Keep all rounds in each accepted file. Run production after final
and before the Series 3 comparison. Regenerate the tables with

```sh
node bench/tiles/product-report.js docs/evidence/products/*-screen-*.json > docs/product-costs.md
node bench/tiles/report.js --products docs/evidence/products/*-products-final-*.json docs/evidence/products/*-products-production-*.json > docs/product-trials.md
```

## Validation record

GitHub main was `a1f103d860351ac67f8817be5dcd1c6b0b7bed79`, already an
ancestor of the worktree. The screen used `201278b`, the non-timing
request checks `05e80a5`, and the product suite `92f93cb`. All share
source tree `0ef882a1f25a54521786c6983e0f2879b3fcc15c`. The intervening
changes selected finalists, added the repeat and refined the isolated
rounding probe. The Mac used Chrome 159.0.8154.113, Dawn via webgpu
0.6.2, Node 26.12.1, npm 11.20.0 and llama.cpp 10566 (bb4caa754).

* AC1 passed locally. Clean install, build, 57 unit tests, smoke,
  native GPU and the additional Chrome/Dawn operator checks passed.
* AC2 passed locally. Both model commands verified all four files.
  Real generation, prefill, scaling, mixed, combined, attention,
  precision and products passed. The additional probe failure and
  correction are described above. Correctness tests supply no timings.
* AC3 now includes the screen and eight balanced rounds of A/D/S/R
  for all four workloads on Chrome and Dawn at each size, with an
  additional 3B Chrome pass. The paired measurements used GitWeave
  checkpoint `92bb4a66380488be72883a3c277e00446945dd82`, identical
  in file content to PR head `85cd601718f56b12e873214176603f8cd5f7999e`.
  The source tree matches the earlier correctness suite.
* AC4 has two A/P/D/R passes for Chrome 3B. On December 24 the
  original mediaanalysisd workload subsided. Separate Chrome and
  WebKit clients subsequently used the GPU during production runs.
  For example, during the 17:15–17:17 JST Dawn repeat, a WebKit
  client consumed 569 ms of GPU time in one ten-second sample.
  Competition continued through the 17:20 smaller-model trials.
  Excluded affected runs. When the reference GPU stays idle, repeat
  production mode for 3B Dawn and both backends on 0.5B and 1.5B,
  check the monitor again, then reassess the decision.
* AC5 remains open. All 136 comparison assets verified against their
  pins. The screen, paired report and [last Series 3 report](benchmarks.md)
  regenerate from the archives. After uncontended production testing,
  run the all-model comparison and report commands above. Preserve
  earlier archives and verify CI on the published head. Publication
  checks follow merge and closure.
