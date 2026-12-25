# Fused 3B gate and up projection study

The [subgroup study](subgroups.md) retains the selected FMA and tail
schedule while testing activation exchange between channel lanes.

[Issue #51](https://github.com/takahirox/Soku/issues/51) asks whether
FP32 FMA, K partitioning and adaptive token tiles reduce time to first ID.
The selected 3B path uses unsplit FMA and adaptive tails. It retains
the eight-way down schedule. Use matched Soku runs for attribution. WebLLM uses a different checkpoint
format and also pads tiles.

## Design

The [gate schedule](../src/gate.js) targets the 2048 × 11008 pair with
direct half input and output, 64 lanes, 32 output channels and depth 32.
A lane owns four adjacent channels on each of one, two or four rows.
The 8, 16 and 32 row shaders need 4608, 5120 and 6144 workgroup bytes.
Their respective accumulator counts are two, four and eight FP32 vectors
per lane, plus temporaries. Hardware register allocation is unknown.

The [shared generator](../src/q4.js) widens staged terms before either
dot or transposed vector FMA. For P partitions and L panels, group Y
selects tile floor(Y/P) and partition p = Y mod P. Partition p owns
panels from floor(pL/P) up to but excluding floor((p+1)L/P).
All lanes cross both barriers for every panel. Each output vector
writes two independent FP32 partials in row, partition, vector order.
A subsequent dispatch reads all pairs in increasing partition order,
then evaluates SwiGLU once, clamps to ±65504 and stores FP16. An unsplit
dispatch does this directly. Neither path changes GGUF or split packing.

| Parts | Panels per group | Pair scratch | Partial write + read at 64 rows |
| ---: | ---: | ---: | ---: |
| 1 | 64 | 0 | 0 |
| 2 | 32 | 10.75 MiB | 21.5 MiB |
| 4 | 16 | 21.5 MiB | 43 MiB |

The graph reuses one allocation across layers and slabs. Eight parts
would need 43 MiB for only eight panels per group. The screen stops at
four. Each complete row tile reads an estimated 25,362,432 weight bytes.
Each live input row costs 344 × 2048 × 2 bytes across channel tiles,
and its final output costs 22,016 bytes. These are logical estimates.
Cache traffic and physical peak memory are unknown. Requested buffer
bytes include any gate scratch and the existing down scratch.

The fixed experimental shader guards input loads and stores on partial
slabs and retains all 32 rows of arithmetic. The unmodified A also
stages and writes padding inside the allocated slab. The mask shader
additionally guards each row's arithmetic in a single dispatch. Prefix
runs complete 32-row tiles with no guards, then one guarded 8, 16 or
32-row tile. Eight is the smallest tile using all lanes at this channel
width. At 33 rows the prefix path dispatches 40 slots and computes 33.
It reads the weight pair twice, just like A. At 63 it dispatches 64 and
computes 63. The extra dispatch and six tail pipelines can be costly.
The adaptive policy uses prefix for remainders of 1–16, falling back
to the guarded fixed shader for 17–31. This needs five tail pipelines.
The offset is a shader constant of 0 or 32. The existing step uniform
carries one live length and absolute position for the entire submission.
No host write separates the two dispatches. Row guards exclude barriers.
The [graph](../src/qwen.js) checks feature and resource limits and retries
the unchanged eight-part down graph after failed gate setup. Earlier
precision, fusion and FP32 recovery paths remain available.

## Reproduction

Use the [Series 3 reference Mac](scaling.md#series-3-protocol) and a
clean source revision. Run serially with an idle hardware GPU. The
[monitor](../bench/tiles/quiet.py) waits for three two-second intervals
at or below 150 ms of other GPU time. Inspect the entire log for
contention. Counters can miss transient clients. Retain each attempt and
use a different `--tag` for repetitions.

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
npm run test:reuse
npm run test:down
npm run test:gate
python3 bench/tiles/quiet.py artifacts/screen-activity.json bench:gate -- --mode screen
python3 bench/tiles/quiet.py artifacts/split-activity.json bench:gate -- --mode split --model 3
python3 bench/tiles/quiet.py artifacts/final-activity.json bench:gate -- --mode final --model 3
python3 bench/tiles/quiet.py artifacts/production-activity.json bench:gate -- --mode production
node bench/tiles/reuse-report.js artifacts/*-gate-{split,final,production}-*.json
npm ci --ignore-scripts --prefix bench/compare
python3 bench/tiles/quiet.py artifacts/compare-activity.json bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
npm run bench:report -- "$(find docs/evidence/compare -name '*.json' | sort | tail -1)"
git diff --exit-code -- docs/benchmarks.md
```

### AC1 and AC2

[Tests](../tests/gate.test.js) enumerate every slab length and simulate
insufficient device limits. The [GPU test](../tests/gate.js) checks both
layouts against scalar GGUF nibble extraction on dyadic operands, signed
scales and finite extremes. It checks every partial exactly for 11 and
64 panels, every live result after activation, and NaN sentinels in the
unused output and scratch. The reference uses the inverse partition map
to locate individual contributions. The [scaling suite](../tests/scaling.js)
uses the [FP32](scaling.md#correctness-criteria) and
[mixed gates](mixed.md#acceptance-fixed-before-screening) including
expanded llama.cpp logits, cached decode, prefix isolation, cancellation,
restart, feature masking and injected reduction setup failure.

At `dd20d14`, [operator results](evidence/gate/gate-operators.json)
cover 96 configurations × 14 lengths per backend. The maximum scaled
error was zero. For [3B full-model results](evidence/gate/gate-scaling-3.json),
each backend checked 16 counting steps, 19 additional oracle steps and
eight prefill boundaries with one cached step each. All 51 greedy IDs
per arm matched, as did the free continuations. The following maxima
cover all 51 comparisons on both Chrome and Dawn. Boundaries use the
independent FP32 panel graph, the other steps use expanded llama.cpp.

| Arm | Gate | Maximum RMS | Maximum absolute |
| --- | --- | ---: | ---: |
| A | Previous dot | 0.013313 | 0.070571 |
| B | FMA | 0.005312 | 0.032836 |
| C | Adaptive dot | 0.013313 | 0.070571 |
| D | Adaptive FMA | 0.005312 | 0.032836 |
| S | Two-part dot | 0.009351 | 0.050195 |
| F | Two-part FMA | 0.009600 | 0.047329 |
| Q | Four-part dot | 0.013246 | 0.070065 |
| R | Four-part FMA | 0.006707 | 0.032062 |
| M | Masked dot | 0.013313 | 0.070571 |
| T | Four-part prefix FMA | 0.006707 | 0.032062 |

Both dot tail variants preserved A's exact logits. The injected failure
while building T's reduction restored A's exact prediction, plan and
2,038,536,456 requested bytes. Missing shader-f16 recovered to FP32.
These correctness runs do not establish performance.

### AC3 protocol

The [resident screen](../bench/tiles/gate.js) uses the last layer's
retained FFN normalized activations and its weights after prefilling
each prefix. A separate instrumented pipeline counts visits per row and
K block at the first channel vector. Timings exclude instrumentation.
Each timestamp pair covers 16 complete operators including all partial
and reduction dispatches. Check the warmup output against A and rotate
twelve arms through all positions. The recorded grids are checked at
dispatch. Shader-level counts do not measure speculative hardware work.

The [generation trials](../bench/tiles/workload.js) use one resident
model per arm, first use, warmups and rotating and reversed rounds.
Finals use eight rounds and split uses twelve.
A was unforced in the split and final studies at `67a6e7a`. After
selection these commands freeze A explicitly to reproduce that graph.
The split study pairs it with FMA alone, two- and four-part dot and FMA. Finals pair A with FMA
(B), adaptive tails (C) and both (D). In production comparisons A freezes the
pre-study schedule and P loads unforced defaults. The 3B arms retain
eight-part FMA down, combined attention and the 64-ID chunk. At 33
and 511 IDs use one output ID to probe TTFT, with no decode interval.
The context cap is 512. Other edges use 17 outputs. Timed replays
measure GPU slab bodies for 225 and 480 separately from wall time.
The stop trials abort after the first submission, drain and immediately
restart on 42 IDs. The runner checks IDs and shader paths, and records
all observations including loading, setup, requested bytes and dispatches.

### AC3 resident measurements

The [Chrome](evidence/gate/trial-gate-screen-3-chrome.json) and
[Dawn](evidence/gate/trial-gate-screen-3-dawn.json) screen at `2d694a5`
used the [same idle window](evidence/gate/trial-screen-activity.json).
The highest other-client time was 88.34 ms in two seconds. The first
[exploratory screen](evidence/gate/screen-activity.json) had more
background activity and motivated the adaptive cutoff. The repeat below includes all three tail policies.
Each cell gives Chrome / Dawn medians in µs. The raw samples include
ranges and paired wins. S and F use two parts with dot and FMA.
Q and R use four parts with dot and FMA. C and D use the adaptive
policy. Mask and Prefix in this table use dot.

| Rows | A | B | S | F | Q | R | Mask | Prefix | C | D |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 395 / 356 | 340 / 317 | 371 / 348 | 319 / 295 | 356 / 326 | 295 / 279 | 182 / 172 | 121 / 115 | 125 / 117 | 121 / 115 |
| 2 | 537 / 389 | 477 / 346 | 528 / 385 | 444 / 326 | 498 / 354 | 414 / 307 | 250 / 186 | 168 / 129 | 174 / 127 | 166 / 125 |
| 4 | 664 / 449 | 588 / 399 | 655 / 442 | 551 / 373 | 610 / 418 | 520 / 352 | 322 / 221 | 225 / 145 | 217 / 150 | 217 / 141 |
| 8 | 627 / 496 | 559 / 444 | 618 / 487 | 526 / 422 | 580 / 463 | 496 / 395 | 328 / 260 | 254 / 203 | 252 / 201 | 244 / 190 |
| 16 | 563 / 512 | 508 / 461 | 567 / 512 | 479 / 434 | 530 / 481 | 451 / 408 | 414 / 381 | 377 / 338 | 375 / 344 | 360 / 319 |
| 17 | 520 / 451 | 475 / 408 | 526 / 451 | 449 / 383 | 496 / 428 | 424 / 369 | 459 / 387 | 455 / 385 | 516 / 440 | 473 / 406 |
| 31 | 504 / 471 | 463 / 434 | 520 / 483 | 442 / 414 | 496 / 467 | 426 / 397 | 588 / 549 | 590 / 549 | 508 / 473 | 463 / 434 |
| 32 | 508 / 467 | 463 / 422 | 522 / 479 | 451 / 410 | 504 / 461 | 434 / 397 | 512 / 469 | 510 / 467 | 510 / 467 | 463 / 422 |
| 33 | 1014 / 870 | 926 / 805 | 1028 / 889 | 879 / 762 | 1008 / 877 | 862 / 750 | 930 / 813 | 731 / 627 | 727 / 629 | 662 / 586 |
| 42 | 934 / 872 | 856 / 797 | 954 / 887 | 813 / 754 | 934 / 872 | 803 / 745 | 946 / 877 | 817 / 758 | 813 / 754 | 758 / 700 |
| 63 | 934 / 840 | 860 / 770 | 963 / 885 | 817 / 754 | 946 / 866 | 803 / 748 | 1110 / 1004 | 1100 / 995 | 934 / 840 | 858 / 786 |
| 64 | 911 / 877 | 827 / 793 | 936 / 901 | 795 / 770 | 928 / 889 | 791 / 756 | 911 / 877 | 913 / 874 | 905 / 874 | 829 / 793 |

The instrumented pipelines confirmed all 64 panels for each computed
row. B and D beat A in all 12 pairs at both 33 and 64 rows on each
backend. The smaller prefix tile helps at 33 and 42. At 63, an extra
guarded 32-row dispatch for the last 31 rows costs more than computing
one padded row. At 64, R saves roughly 4–5% relative to B in this
screen while requiring 21.5 MiB of additional scratch. The split trials
test whether that difference persists across generation.

### AC3 paired generation

These are measurements at `67a6e7a`. Each entry gives median time
to first ID in ms and wins over A in the same round. The raw JSON
includes all samples, ranges, paired deltas, stop and restart times.
Use `node bench/tiles/reuse-report.js docs/evidence/gate/*-gate-{split,final,production}-*.json`
to check the summaries. The following runs used `--tag quiet`.

| Split, 12 pairs | IDs | A | B | S | F | Q | R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Chrome](evidence/gate/quiet-gate-split-3-chrome.json) | 225 | 257.1 | 248.7 / 10 | 268.1 / 2 | 251.2 / 7 | 265.6 / 3 | 247.7 / 10 |
| Chrome | 480 | 485.9 | 458.8 / 11 | 505.6 / 3 | 476.3 / 8 | 507.6 / 3 | 475.4 / 11 |
| [Dawn](evidence/gate/quiet-gate-split-3-dawn.json) | 225 | 262.6 | 250.3 / 9 | 274.0 / 3 | 261.9 / 6 | 260.5 / 6 | 254.5 / 9 |
| Dawn | 480 | 498.7 | 479.2 / 11 | 527.7 / 3 | 499.6 / 8 | 520.8 / 2 | 486.5 / 11 |

The [split trace](evidence/gate/quiet-split-activity.json) recorded
478.93 s of runner GPU time and 5.74 s of other time from the first
runner sample. FMA alone won 41 of 48 pairs against A across the four
primary cases. Splitting dot generally slowed generation. Against
unsplit FMA, two parts won 4/12 and 3/12 on Chrome, 6/12 and 4/12 on
Dawn. Four parts won 7/12 and 6/12 on Chrome, 6/12 and 8/12 on Dawn.
Both split FMA variants had higher median TTFT than B on both 480-ID
runs. Their extra allocation and reduction are hard to justify.

| Finals, 8 pairs | IDs | A | B | C | D |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Chrome](evidence/gate/quiet-gate-final-3-chrome.json) | 225 | 238.1 | 238.3 / 6 | 235.7 / 6 | 228.1 / 6 |
| Chrome | 480 | 482.2 | 462.7 / 8 | 484.7 / 5 | 467.7 / 8 |
| [Dawn](evidence/gate/quiet-gate-final-3-dawn.json) | 225 | 253.7 | 244.2 / 5 | 246.5 / 4 | 237.0 / 7 |
| Dawn | 480 | 513.0 | 493.0 / 7 | 519.0 / 4 | 486.9 / 7 |

The [final trace](evidence/gate/quiet-final-activity.json) recorded
349.63 s of runner GPU time and 1.11 s of other time. Earlier
[factorial](evidence/gate/clean-final-activity.json) and
[split](evidence/gate/clean-split-activity.json) attempts tagged
`clean` actually saw 113.76 and 51.77 s of other activity. The
[second factorial](evidence/gate/run-final-activity.json) and
[second split](evidence/gate/run-split-activity.json) tagged `run`
saw 18.82 and 28.59 s. Their samples remain in the
[archive](evidence/gate/) for diagnosis. The quiet trials carry the
decision. The same directory contains a pre-selection A versus A
control tagged `run` in production mode.

At 225 IDs the adaptive shader computes 225 rows instead of 256,
with 1,360 prefill dispatches versus 1,324 across four submissions.
At 480 IDs both compute 480 rows with 2,640 dispatches across eight
submissions. At 42 IDs the count falls from 64 to 42 with 373 versus
337 dispatches in one submission. At 65 it falls from 96 to 65
without an extra dispatch. The 63 and 511 cases retain one padded
arithmetic row. No other projection schedule changes.

D improved median first ID and total time on all four primary cases.
For 225 IDs the separate GPU body replay fell from 234.06 to 216.60 ms
on Chrome and 231.24 to 217.06 ms on Dawn. At 480 it fell from
485.85 to 464.98 and 484.18 to 461.47 ms respectively. B and D
execute the same arithmetic at 480. At 225, D beat B in five of eight
pairs on each backend. The incremental tail effect is easier to see
in the isolated operator and at 65 IDs than in whole-request timing.
At 42 → 49, Dawn total rose from 772.69 to 807.43 ms while TTFT fell
from 78.81 to 70.77 ms. Decode uses identical shaders and this result
needs the independent production comparison below. The selected
graph requires the same 2,038,537,664 requested GPU bytes as A,
including greedy selection.

## AC4 production decision

Select D for 3B Q4 prefill. The [unforced default](../src/model.js)
uses FP32 FMA for the pair and the adaptive cutoff, with no gate
partitions. Retain eight-way down, the same attention, precision,
decode and all other model defaults. This avoids another reduction,
allocation and two large transfers per layer. The additional gate
dispatch on a short remainder fits in the existing submission.

The [production trace](evidence/gate/selected-production-activity.json)
at `dd20d14` recorded 266.94 s of runner time and 2.63 s of
other activity, with no sample above 131 ms of other activity
after launch. Run the production command with `--tag selected`.
The table gives median TTFT and total ms for frozen A → unforced P.
Wins count lower P TTFT in eight matched rounds.

| IDs | [Chrome](evidence/gate/selected-gate-production-3-chrome.json) TTFT | Wins | Total | [Dawn](evidence/gate/selected-gate-production-3-dawn.json) TTFT | Wins | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 225 → 17 | 249.94 → 231.38 | 7 | 510.57 → 489.74 | 247.85 → 232.73 | 6 | 509.57 → 495.96 |
| 480 → 17 | 489.12 → 465.34 | 8 | 814.91 → 792.19 | 472.51 → 461.35 | 7 | 793.75 → 792.68 |
| 42 → 17 | 51.44 → 47.17 | 8 | 255.55 → 250.87 | 50.19 → 45.84 | 8 | 254.60 → 250.20 |
| 42 → 49 | 52.23 → 48.51 | 8 | 694.53 → 689.82 | 50.64 → 46.16 | 7 | 702.95 → 706.19 |
| 33 → 1 | 55.26 → 46.40 | 8 | 55.27 → 46.43 | 52.39 → 44.39 | 8 | 52.42 → 44.41 |
| 63 → 17 | 62.66 → 60.51 | 8 | 282.47 → 281.62 | 59.66 → 58.13 | 7 | 282.77 → 281.43 |
| 64 → 17 | 63.45 → 61.27 | 8 | 286.74 → 283.34 | 61.99 → 59.06 | 8 | 281.86 → 281.86 |
| 65 → 17 | 96.41 → 81.96 | 8 | 316.88 → 301.10 | 93.82 → 79.33 | 8 | 322.08 → 297.48 |
| 224 → 17 | 224.69 → 212.13 | 6 | 483.62 → 469.72 | 220.36 → 210.43 | 8 | 479.61 → 469.27 |
| 511 → 1 | 527.17 → 523.71 | 6 | 527.19 → 523.72 | 536.17 → 501.38 | 5 | 536.19 → 501.40 |

P won 28/32 primary pairs. GPU replay medians for 225 and 480
fell from 233.57 to 216.69 and 481.33 to 461.31 ms on Chrome,
228.10 to 213.78 and 470.71 to 454.30 ms on Dawn. Median decode
rates at those lengths moved from 61.63 to 61.94 and 49.11 to 49.36
IDs/s on Chrome and 61.55 to 60.80 and 49.56 to 49.71 on Dawn.
Dawn 42 → 49 total split four wins each. Its 3.24 ms median increase
coincided with decode at 73.62 → 72.81 IDs/s. The larger earlier
slowdown did not repeat. The gain is primarily time to first ID.

Batch setup rose from 11.23 to 15.05 ms on Chrome and 13.78 to
23.61 ms on Dawn. First TTFT including lazy setup fell from 230.25 to
217.03 and 229.29 to 224.40 ms. Ready time was 2598 → 2221 and
1909 → 1868 ms. These are single observations in fixed load order,
sensitive to caches. Neither requested buffer bytes nor host packing
scratch changed. Median cancellation drain was 56.73 → 54.56 and
53.57 → 50.68 ms. The immediate restart improved from 54.18 to
49.31 and 51.94 to 46.71 ms, eight wins each.

The 0.5B controls on [Chrome](evidence/gate/selected-gate-production-0.5-chrome.json)
and [Dawn](evidence/gate/selected-gate-production-0.5-dawn.json) gave
225-ID TTFT of 51.07 → 50.72 and 47.42 → 47.31 ms. The corresponding
1.5B controls on [Chrome](evidence/gate/selected-gate-production-1.5-chrome.json)
and [Dawn](evidence/gate/selected-gate-production-1.5-dawn.json) gave
139.39 → 137.80 and 142.21 → 144.04 ms. Both arms use identical
schedules on these sizes.

## AC5 browser comparison and validation

The [Series 3 report](benchmarks.md) and
[archive](evidence/compare/2026-12-25T10-06-03.787Z.json) measure
`dd20d14e497f7bbb5c12f602bf61249baf1ef7de`. Subsequent documentation
and evidence do not change the measured sources. The
[comparison trace](evidence/gate/selected-compare-activity.json)
recorded 122.07 s of runner GPU time and 0.79 s of other activity.
Chrome 3B 225 → 17 TTFT was 197.7 ms for Soku and 242.5 ms for WebLLM.
Both the [pre-selection archive](evidence/compare/2026-12-25T09-39-17.289Z.json)
and [its activity log](evidence/gate/compare-activity.json) remain
available. Absolute times varied substantially across runs, including
for the other engines. The matched trials above isolate the Soku change.

The report retains the 1.5B Transformers.js q4 allocation failure
and invalid generations after q4f16 fallback, and the 3B q4f16
float/float16 Add type error. Regenerating from the latest archive
reproduced the Markdown byte for byte.

The [local check log](evidence/gate/validation/local.txt) covers
installation, build, 64 unit tests, Chrome smoke, Dawn GPU operators,
the four pinned model digests, [real inference](evidence/gate/validation/results.json)
and [prefill verification](evidence/gate/validation/). The
[gate suite](evidence/gate/gate-scaling-3.json) ran D unforced.
Injected failure of the selected tail pipeline restored the same
baseline bytes, plan and logits as the experimental split rollback.
The [down suite](evidence/gate/validation/down-scaling-3.json) also
exercises failure of the down reduction across both setup attempts.

All regression commands above passed again at `dd20d14`. The
[validation directory](evidence/gate/validation/) includes per-size
Chrome and Dawn records for [scaling](evidence/gate/validation/scaling-3.json),
[mixed](evidence/gate/validation/mixed-scaling-3.json),
[combined](evidence/gate/validation/combined-scaling-3.json),
[attention](evidence/gate/validation/attention-scaling-3.json),
[precision](evidence/gate/validation/precision-scaling-3.json) and
[reuse](evidence/gate/validation/reuse-scaling-3.json). Reuse targets
3B. The other studies include all three sizes.

The local checks in the [CI workflow](../.github/workflows/ci.yml)
passed on macOS. Hosted Ubuntu CI remains pending until the branch is
published. Verify the required check on the PR head before merge.
Leave Pages verification until after merge and Issue closure.
