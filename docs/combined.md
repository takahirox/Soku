# Batched Q4 projection fusion for #38

See [direct FP16 activation storage](precision.md) for the later 3B change.

## Reproduce

Use the [reference Mac, verified models and CPU oracle build](scaling.md#run-the-checks).
Run the build, smoke, unit, GPU, real-model and scaling checks there, then
run the following on a clean source revision with no other GPU benchmarks
running. Install the comparison dependencies with
`npm ci --ignore-scripts --prefix bench/compare`.

```sh
npm run test:prefill
npm run test:mixed
npm run test:combined
npm run bench:combined -- --mode screen
npm run bench:combined -- --mode final
npm run bench:combined -- --mode production
node bench/tiles/report.js --combined artifacts/run-combined-*.json
npm run bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
```

Use only the three new Series 3 files in the last command. To measure
one size use `--model 3`, `--model 1.5` or `--model 0.5`. Use a different
`--tag` for repeats. Pass sizes after `--` to restrict the real-model test.
Individual samples, adapter, source revision, model digest, runtime versions,
plans, order, diagnostics and answers are in the JSON files. Run the report
on the archived files to check schedules, dispatches, prompts, continuations
and timing summaries.

## What changes

Use [MLC Qwen2](https://github.com/mlc-ai/mlc-llm/blob/44fd06d/python/mlc_llm/model/qwen2/qwen2_model.py#L96-L159)
as a reference for grouping Q/K/V and the two halves of the MLP.
Keep the existing split or GGUF weights in their original buffers throughout
loading, prefill and decode. Additional packing time and weight bytes are
zero by construction. All arms keep the [same staging precision and geometry](mixed.md),
64-ID capacity, FP32 accumulation and FP32 residuals, attention and KV.

| Arm | Biased Q/K/V | FFN before down | Dispatches per layer per chunk for these groups |
| --- | --- | --- | ---: |
| A | Separate | Separate gate, up, SwiGLU | 6 |
| B | Grouped | Separate gate, up, SwiGLU | 4 |
| J | Separate | Joint gate/up, separate SwiGLU | 5 |
| C | Separate | Joint gate/up with SwiGLU | 4 |
| D | Grouped | Joint gate/up with SwiGLU | 2 |
| P | Unforced production | Unforced production | See actual plan |

B assigns consecutive workgroups to Q, K and V. Each group selects its
own matrix and uses a local output-channel index. The three outputs keep
their original token strides and head order for RoPE and KV. Groups still
load their own input tiles. The kernel needs seven storage bindings and
three uniform bindings. Each bias already fits in a uniform buffer, so
the same bytes can also serve the storage binding for decode.

J and C load one normalized input panel per pair of weight panels. Each
lane accumulates two independent sets of four-channel FP32 sums in the
original reduction order. J stores both projections. C evaluates
`gate / (1 + exp(-gate)) * up` in the epilogue, leaving only the activation
needed by down. The doubled live sums can increase register pressure.
We do not measure compiler spills. Mixed scratch grows from 3072 to 5120
bytes at width 896 and from 4096 to 6144 bytes at the other widths.
J needs five storage bindings and C needs four.

For hidden width H, capacity 64 and FP32 outputs, C and D remove one
64 × H × 4 byte allocation reused across layers. For a chunk of L valid
rows padded to T gate tile rows, they avoid writing T × H elements and
reading two L × H arrays plus writing L × H elements in a separate
activation. They also avoid one input tile load per channel tile, as
does J. These are logical shader accesses. Caches, scheduling and physical
memory traffic can change their cost. For 3B at 225 IDs, T sums to
256 across four chunks. C removes 2,818,048 requested bytes and avoids
1,475,776,512 logical bytes of intermediate accesses across 36 layers.
Reading one fewer input panel per 32-channel tile also saves an estimated
25,971,130,368 logical bytes, including repeated reads of the same
normalized values.

## Validation and timing

[Operator checks](../tests/combined.js) use independent scalar GGUF
decoding and sampled CPU dot products at each actual shape. They exercise
positive and negative large gates, near zero, zero, distinct bias and
weight patterns, head boundaries and 35 live rows. Compare every live
output of Q, K, V, gate, up and the fused activation to separate GPU
operators in both layouts and both precisions. Seed fresh buffers with
NaNs to detect skipped writes.

[Real checkpoints](../tests/scaling.js) retain the [FP32](scaling.md#correctness-criteria)
and [mixed](mixed.md#acceptance-fixed-before-screening) criteria. Require
exact logits relative to the corresponding A in each precision on the
16 counting steps, five diverse prompts with up to four steps each (stop at EOS), and seven
boundary lengths (33, 63, 64, 65, 225, 480, 511) with one cached decode
each. Compare free generations as well. Exercise prefix causality, abort
after submission, fresh generation, missing features and injected setup
failure. A failed optional combined graph on a healthy device rolls back
before retrying separate panels. Existing FP32 and serial recovery remain
available. Execution errors and device loss propagate.

Use the [paired runner](../bench/tiles/workload.js) with fresh sequence
state, identical Series 3 counting prompts and budgets, and a 480-ID
extension. Record first use at 225 and warm each workload per arm before
timing. Screen A/B/J/C for four rotations. Run A/B/C/D and A/P for eight
rounds each, balancing positions by rotation and reversal. Require matching
IDs across arms, rounds and backends. Record the selected kernels, GPU
bytes, submissions, dispatch counts and stream events on every request.
Measure stop through queue drain after cancelling at the first submission
three times, then verify a fresh request. Time layer-zero operators on
32 rows in separate passes, 16 invocations per sample, discard one warmup
and retain seven samples. Use GPU timestamp queries where available,
otherwise amortize host time through queue drain. These isolated passes
reuse buffers and omit normal graph dependencies. Use paired request
timings for adoption.

## Results and decision

**Adopt D on eligible mixed-precision Q4 prefill.** The old default
remains available as `prefillPlan: tuned(width)`. Neither the FP32
fallback nor the FP16 checkpoint changes arithmetic or scheduling.
No new vendor or device checks. The [complete tables](combined-results.md)
link each run. Measurements used an Apple M4 Max, macOS 27.2.1,
Chrome 159.0.8154.113 and Node 26.12.1 with webgpu 0.6.2. All timed
runs selected hardware, split Q4 and shader-f16. Screening and both
finalist passes used `946198d72f6bb7fb319ba943aab699f855cf1441`.
The unforced production runs and final verification used
`8729fd975511bb322f222f913d3e7c7ce084cf13`, which enables D by default.
The subsequent evidence commit changes only documentation and data.

The four-round screen was noisy. On 3B Chrome, J's median 225-ID
first token took 651 ms against 474 for A and 441 for C. The sum of
isolated gate/up and activation medians was 0.565 ms for J, 0.500 for A
and 0.438 for C. J did save one dispatch but kept the intermediate
traffic. J was faster than C on some other isolated tests, including
3B Dawn, without a consistent request advantage. Advance full fusion
and measure it alone and with B. In the first eight-round 3B Chrome
run, Q/K/V medians summed to 0.217 ms versus 0.086 for B. Gate, up
and activation summed to 0.528 ms versus 0.422 for C. All operator
measurements used GPU timestamps. These sums omit graph dependencies.

### 3B Chrome, 225 prompt IDs and 17 generated IDs

Each row reports eight paired rounds. Times in ms are medians. The two
win counts are for first ID and end-to-end time relative to the A loaded
in that run. Absolute times varied between runs. Never compare arms
across runs.

| Run | Arm | First ID | Total | Wins |
| --- | --- | ---: | ---: | ---: |
| Final | A | 348.3 | 604.2 | — |
| Final | B | 334.6 | 594.8 | 7 / 7 |
| Final | C | 317.6 | 579.7 | 8 / 7 |
| Final | D | 314.3 | 573.5 | 8 / 8 |
| Repeat | A | 359.9 | 657.0 | — |
| Repeat | B | 340.1 | 639.1 | 5 / 4 |
| Repeat | C | 332.4 | 628.8 | 4 / 4 |
| Repeat | D | 321.8 | 629.1 | 8 / 5 |
| Production | A | 477.6 | 864.8 | — |
| Production | P | 445.9 | 815.8 | 8 / 8 |
| Production repeat | A | 510.3 | 879.5 | — |
| Production repeat | P | 440.3 | 836.5 | 6 / 7 |

The combined graph reached the first ID in 1,180 dispatches versus
1,756 with A. B and C each used 1,468, J used 1,612. All used four
submissions. P issued 144 grouped QKV and 144 fused FFN calls. The
16 subsequent decode steps retained 576 single-row fused FFN calls.
Requested GPU bytes fell from 2,038,832,576 to 2,036,014,528.

For 480 IDs D won 15 of 16 Chrome first-ID pairs and 14 total-time
pairs. The repeat's total median was higher (1167.8 vs 1147.9 ms)
despite six paired wins. Unforced production won seven of eight for
each, at 741.9 vs 886.5 ms to first ID and 1131.3 vs 1252.5 ms total.
On Dawn, D won 15 of 16 first-ID pairs at each long length. The
unforced 480-ID Dawn median rose from 800.8 to 843.1 ms despite six
paired wins. On repeating A/P, Dawn at 480 improved from 1005.0 to 880.5 ms
(eight first-ID and seven total wins). The same repeat showed a slower
Dawn total at 225 (947.1 to 966.2 ms) and 42 → 17 (459.2 to 503.5 ms),
including slower decode. See the paired analysis below.

At 0.5B and 1.5B the unforced Chrome first-ID medians for 225 IDs
fell from 78.4 to 65.4 and 168.1 to 144.3 ms respectively, eight wins
each. Dawn fell from 82.2 to 65.4 and 167.2 to 149.7 ms. Shorter
requests save fewer launches. At 42 → 49 the unchanged decode loop
dominates and total wins were inconsistent. The 0.5B Chrome production
paired median total delta was +1.2 ms. These measurements give no
evidence for a decode speedup.

### Variation and overhead

Pool only within-round differences of D or P minus its own A. The two
finalist runs and two production runs give 32 pairs per 3B workload.
The smaller models have 24 pairs each from two finalist runs and the
first production run. Win counts below refer to negative deltas.

| 3B backend | IDs | First ID wins | Median change (ms) | Total wins | Median change (ms) | Median decode change (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chrome | 225 → 17 | 30 | −39.2 | 28 | −39.0 | −1.0 |
| Chrome | 480 → 17 | 30 | −76.5 | 28 | −81.0 | +2.1 |
| Chrome | 42 → 17 | 23 | −9.8 | 22 | −9.2 | +1.1 |
| Chrome | 42 → 49 | 24 | −8.5 | 18 | −4.0 | −1.2 |
| Dawn | 225 → 17 | 25 | −29.6 | 20 | −15.0 | +6.6 |
| Dawn | 480 → 17 | 29 | −71.2 | 26 | −68.5 | −1.2 |
| Dawn | 42 → 17 | 18 | −4.7 | 17 | −2.3 | +2.5 |
| Dawn | 42 → 49 | 27 | −8.4 | 18 | −3.7 | +5.7 |

The Dawn short cases are close. The large changes in the last repeat
were not consistent across trials of the same graph. At 225 the paired
Dawn decode median changed by −14.3 ms in production and +55.8 ms on
repeat. Decode kernels, shapes, IDs and dispatch counts were identical.
The cause of the run-to-run variation is uncertain. At 0.5B on Chrome
the 42 → 49 total changed by +0.5 ms across 24 pairs, with 11 wins.
This is the least favorable smaller-model result. The launch savings
mainly help long prompts.

At 3B the first production Chrome load through queue drain was 5173 ms
for A and 5463 ms for P. On repeat it was 2694 and 2484 ms. Dawn had a
larger first-run spread (3063 and 5928 ms), then 1961 and 1857 ms.
These single cold observations include reading and verifying the whole
file. There is no consistent loading penalty. The first production
Chrome lazy batch setups took 13 and 11 ms. Median stop latency fell
from 113 to 95 ms, then 115 to 98 ms on repeat. Dawn stop changed from
81 to 82 ms and then 84 to 78 ms. Stop still waits for the submitted
chunk. See the tables for first use, scratch and requested allocations
on every graph.

### Correctness

All 24 [operator cases](evidence/combined/combined-operators.json) had
zero maximum observed difference from separate GPU results. Each of
the following links contains the full Chrome and Dawn decision records,
including both oracle paths and fallback diagnostics. Counts below are
per precision per backend. The arithmetic prompt reached EOS on the
third step on the two larger models. All combined outputs agreed
exactly with the matched same-precision controls across the full
vocabulary, including subsequent cache reads. No mixed greedy decision
differed from its reference in these comparisons.

| Q4 size | Vectors | Mixed max absolute error | Largest mixed RMS | Decisions with margin above 1 |
| --- | ---: | ---: | ---: | ---: |
| [0.5B](evidence/combined/combined-scaling-0.5.json) | 50 | 0.02582 | 0.00465 | 46 |
| [1.5B](evidence/combined/combined-scaling-1.5.json) | 49 | 0.04102 | 0.01089 | 48 |
| [3B](evidence/combined/combined-scaling-3.json) | 49 | 0.03423 | 0.00566 | 45 |

Errors are rounded up and use expanded CPU logits for counting and
diverse prompts, and the previous FP32 graph for boundary positions.
The 3B direct CPU maximum was 5.158, with the same two documented
[direct-oracle exceptions](scaling.md#correctness-criteria). The largest
3B counting error against expanded FP32 for the FP32 control was
0.000332. Free generations matched the corresponding control, including
existing mistakes. Setup injection recovered separate mixed panels after
a fused dispatch failed to build, and separate FP32 after mixed setup
failure or masking shader-f16. Cancellation, reset and causal-prefix
checks passed.

### Validation record

On the production source revision, local CI commands passed with Node
26.12.1 and npm 11.20.0. This includes `npm ci --ignore-scripts`,
`npm run build`, `npm test` (47 tests), `npm run test:smoke` and
`npm run test:gpu`. Both model commands verified the four pinned files.
The [real-model integration test](evidence/combined/results.json),
prefill ([Chrome GGUF](evidence/combined/verify-prefill-gguf-chrome.json),
[Chrome split](evidence/combined/verify-prefill-split-chrome.json),
[Dawn GGUF](evidence/combined/verify-prefill-gguf-native.json),
[Dawn split](evidence/combined/verify-prefill-split-native.json)),
scaling, mixed and combined commands passed.

The [Series 3 table](benchmarks.md) regenerated byte-for-byte from the
[archive](evidence/compare/2026-12-23T06-05-24.973Z.json). No protocol
changes. The 1.5B Transformers.js q4 load failed allocation and q4f16
produced invalid generations. The 3B export still failed type checking.
Keep those results excluded and preserve the earlier archives. This
comparison measures other engines separately from A/P.

To recreate the repeated measurements, append `--tag repeat` to final
mode for all sizes and to production mode with `--model 3`. Generate the
complete tables with the following command.

```sh
node bench/tiles/report.js --combined docs/evidence/combined/*-combined-*.json
```

After all required local runs and the 3B production repeat, Chrome
aborted at launch (SIGABRT) before an additional optional 1.5B repeat.
A subsequent smoke launch also failed. An extra Dawn diagnostic could
not reach MTLCompilerService during baseline RMS setup. No measurements
from failed launches were included. Both smaller models already had
two complete finalist runs and a full eight-round production comparison.
Retry the smoke and GPU checks once browser launch and Metal compilation
are available, then use a fresh tag for any additional production runs.
Hosted CI remains a separate pre-merge check. Verify Pages only after
merge and issue closure.
