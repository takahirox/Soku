# FP32 prefill attention experiments for #37

The [crossover measurements](head.md) compare this tiled kernel and
subgroup attention on matched prefixes with the production gate and down
projections.

The [subgroup follow-up](subgroups.md) compares combined attention
with one causal online softmax per workgroup.

The [cross-head study](reuse.md) uses the selected 3B combined kernel
as its control and preserves its FP32 softmax traversal.

## What changes

The control A uses the [original attention shader](../src/kernels.js)
with [fused QKV and SwiGLU](combined.md), [mixed Q4 panels](mixed.md)
and 64-ID chunks on the reference machine. Each layer and chunk uses
one QKV dispatch, one fused gate/up/SwiGLU dispatch and two separate
projections for attention output and FFN down.
The [three alternatives](../src/attention.js) change
only the attention dispatch in the batch graph. All four use the same
two FP32 cache heads, Q4 files and greedy output path. The serial graph
continues to serve short prompts, FP16 checkpoints and decode.

* **S** keeps the original score dot products and value traversal.
  Sixteen lanes reduce disjoint stripes of the live prefix, then share
  exponentials and partial sums. There is one exponential per score.
  At position zero the output is the only visible value. Scratch rises
  from 2,048 to 2,176 bytes.
* **B** assigns four rows of a query head to 64 lanes. Each group
  cooperatively reads a panel of at most 16 keys in four-channel vectors,
  computes the row-specific scores, then reuses the same storage for
  values. Each lane accumulates four or eight channels. For a new maximum
  m, multiply both the previous weighted numerator and denominator by
  exp(previous maximum − m) before adding the new panel's contributions.
  Divide once at the end. Each row's 16 lanes independently exponentiate
  the panel scores.
* **C** adds shared exponentials to B, using the barrier after loading V
  to publish the weights. Each visible score is exponentiated once.
  Online rescaling remains local. B/C use 4,352/4,608 bytes for 64
  channels and 8,448/8,704 bytes for 128. These are WGSL workgroup
  allocations. Register usage and physical bandwidth were not measured.

The original shader already stores scores locally. B and C reuse KV across
up to four adjacent query rows. At a full panel, one group reads
2 × 16 × head size × 4 logical KV bytes. This says nothing about cache hits.
The live slab length and absolute start occupy the two existing uniform
words. The last active row bounds panel loads, and each row independently
bounds its score and value loops. Padded rows participate in barriers
without reading Q or writing results. No additional dispatch, submission
or GPU buffer is required. Unsupported limits skip the optional kernel.
On a healthy device, a failed optional build rolls back before submission
and retries the same projection plan with the reference attention.

## Reproduction

Use the [reference Mac and pinned llama.cpp build](scaling.md#run-the-checks).
Run from the committed checkout with no competing GPU workloads.
Use a fresh artifacts directory for a new series of runs.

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
npm run test:attention
npm run test:combined -- 3
npm run bench:attention -- --mode screen
npm run bench:attention -- --mode final
npm run bench:attention -- --mode final --tag repeat
npm run bench:attention -- --mode final --model 3 --tag recheck
npm run bench:attention -- --mode production
npm run bench:attention -- --mode production --model 3 --tag repeat
npm run bench:attention -- --mode production --model 3 --tag recheck
npm run bench:attention -- --mode production --tag balanced
node bench/tiles/report.js --attention artifacts/*-attention-*.json
npm ci --ignore-scripts --prefix bench/compare
npm run bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
```

Append `-- 3` to a verification command or `--model 3` to a benchmark
for one size. Use `--tag repeat` for independent repeats. P loads
without a plan override. A explicitly selects the production fusion
and geometry from #40. Screen uses four rotated rounds. Final uses
eight, reversing order on the second cycle. Production uses eight paired rounds. The [runner](../bench/tiles/workload.js)
records load, first use, warmups, each fresh request, aborts and a
fresh generation after reset. The original runs sampled three stops per
arm together. Production mode now alternates order for 24 pairs of
stops. Use the recorded revisions to reproduce the earlier ordering.
The runner checks exact prompt and output IDs, budgets, actual
dispatches and selected plans. Warm medians exclude
first use and warmup. Wins count lower times in the same round.
Requested bytes exclude driver and runtime overhead.

The [operator check](../bench/attention/operators.js) compares every
channel with a double-precision causal reference using the operator
suite's 0.0002 absolute plus 0.0002 relative tolerance. It checks
padded rows, extreme scores, poisoned cache tails and every 32/64-row
chunk start. Nonzero starts use a populated prefix. Timings cover
32 repeated dispatches on resident buffers divided by 32, dropping
one warmup and rotating order for eight samples. Use pass timestamps
when available, otherwise measure encoding through queue completion
after draining. The final single-row sample is diagnostic.

[Real-model verification](../tests/scaling.js) applies the unchanged
[FP32](scaling.md#correctness-criteria) and [mixed](mixed.md#acceptance-fixed-before-screening)
gates. It checks all 151,936 logits on oracle prefixes, teacher-forced
cached decode and diverse prompts. It also checks boundary prefill and
decode against the original FP32 path and compares mixed candidates
with A, varies future tokens, interrupts a slab and injects setup failure.

## Correctness on the reference Mac

At `9da5db84c4ab0f355f1a784475c98ff226e43b38` on Chrome 159.0.8154.113
and Dawn, each size passed the following checks. The links contain
per-step observations for both backends. The maxima below cover all
three candidates and the mixed control on both backends. We evaluated
16 counting steps and up to four steps on each of five additional
prompts against expanded llama.cpp FP32.

| Size | FP32 max | Mixed max | Mixed worst RMS | Original checks |
| --- | ---: | ---: | ---: | --- |
| [0.5B](evidence/attention/attention-scaling-0.5.json) | 0.000118 | 0.02582 | 0.00486 | [Scaling](evidence/attention/scaling-0.5.json), [mixed](evidence/attention/mixed-scaling-0.5.json) |
| [1.5B](evidence/attention/attention-scaling-1.5.json) | 0.000420 | 0.04071 | 0.01083 | [Scaling](evidence/attention/scaling-1.5.json), [mixed](evidence/attention/mixed-scaling-1.5.json) |
| [3B](evidence/attention/attention-scaling-3.json) | 0.000353 | 0.09901 | 0.02081 | [Scaling](evidence/attention/scaling-3.json), [mixed](evidence/attention/mixed-scaling-3.json) |

Values are rounded up. The two documented 3B direct GGUF exceptions
remain visible in the records. Changing FP32 reduction order can also
change later projection rounding. The 3B mixed maximum
against expanded FP32 rose from 0.03418 for A to 0.04236 for B/C
and 0.09901 for S. All satisfy the same gates. No high-margin errors
occurred. All five free generations matched A exactly on both backends.
At 33, 63, 64, 65, 225, 480 and 511 IDs, prefill and next cached decode
differed from the corresponding controls by at most 0.000358 for FP32
and 0.03151 for mixed versus A. Future-token changes, cancellation
and reset passed. Injected attention setup failure retained both
fused projections and the mixed panel shapes. Masking shader-f16 exercised the FP32 fallback.

## Operator and generation results

[Raw operator records](evidence/attention/attention-operators.json) include
a maximum absolute error below 0.00000023 across all shapes. These are
3B medians in microseconds per dispatch from WebGPU timestamps. Rows
refer to a single layer and slab. For example, the last slab of a
480-ID prompt starts at 448 and has 32 queries.

| Backend | Start | Rows | A | S | B | C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | 0 | 42 | 22.5 | 20.5 | 18.4 | 18.4 |
| Chrome | 0 | 64 | 45.1 | 43.0 | 28.7 | 29.7 |
| Chrome | 192 | 33 | 131.1 | 102.4 | 92.2 | 91.1 |
| Chrome | 416 | 64 | 469.0 | 354.3 | 208.9 | 205.8 |
| Chrome | 448 | 32 | 270.3 | 213.0 | 190.5 | 190.5 |
| Chrome | 511 | 1 | 104.4 | 81.9 | 186.4 | 188.4 |
| Dawn | 0 | 42 | 55.3 | 53.2 | 45.1 | 45.1 |
| Dawn | 0 | 64 | 74.8 | 70.7 | 45.1 | 50.2 |
| Dawn | 192 | 33 | 132.1 | 102.4 | 91.1 | 91.1 |
| Dawn | 416 | 64 | 469.0 | 354.3 | 207.9 | 204.8 |
| Dawn | 448 | 32 | 270.3 | 213.0 | 190.5 | 190.5 |
| Dawn | 511 | 1 | 102.4 | 81.9 | 187.4 | 188.4 |

B and C benefited most at full slabs late in the prompt. The cost of
cooperation was clear for a single row at 511. The production single-row
graph remains unchanged.

See [individual runs, ranges, wins and overheads](attention-results.md).
Each heading links the full raw record. Reproduce the tables with
`node bench/tiles/report.js --attention docs/evidence/attention/*-attention-*.json`.
All recorded requests matched the required continuations and budgets.
The screen covered all sizes on both backends. The four-round 3B
screen gave the following median first-ID times in ms for 17 output IDs.

| Backend | Prompt | A | S | B | C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chrome | 42 | 68.3 | 67.4 | 68.6 | 68.5 |
| Chrome | 225 | 261.8 | 266.3 | 259.3 | 254.2 |
| Chrome | 480 | 539.3 | 529.7 | 521.5 | 519.9 |
| Dawn | 42 | 69.5 | 69.8 | 70.6 | 70.8 |
| Dawn | 225 | 289.2 | 279.6 | 275.6 | 276.1 |
| Dawn | 480 | 560.8 | 549.1 | 541.7 | 557.2 |

## Selection

The screen, final and repeat used `24269b00c4e27bf18e26ea21c30001b2597979b6`
on top of main at `bd81317`. Each size completed two sets of eight
balanced finalist rounds per backend. We ran a third set at 3B because
Dawn's median stop time with C rose from 73.8 to 102.8 ms on repeat.
The recheck gave 79.4 for A and 74.2 for C. With only three aborts per
arm, the stop medians are sensitive to individual observations.

At 480 IDs, S, B and C won 21, 20 and 23 of the 24 Chrome pairs
respectively, and 19, 19 and 21 on Dawn. C reduced median first-ID
time in every 3B finalist set on both backends. At 225 IDs B won
17 Chrome pairs and C won 14. C also took 331.0 vs 312.4 ms on Dawn
in the recheck. At 42 IDs C won just 12 Chrome and 10 Dawn pairs.
The practical reason to choose C is the more consistent long-prompt
gain. No claims about hardware bandwidth follow from these timings.

At 0.5B, Chrome 480-ID medians fell from 107.2 to 101.5 ms for C
and from 106.2 to 100.3 on repeat. The short case stayed near 10 ms.
At 1.5B C improved Chrome 480-ID medians from 268.3 to 259.9 and
291.6 to 275.3, but the short median rose from 33.1 to 35.6 ms
on repeat. The small absolute gains at 0.5B and uncertainty on short
1.5B requests favor keeping both smaller defaults unchanged.

## Unforced production

The selected implementation at `9da5db84c4ab0f355f1a784475c98ff226e43b38`
uses **C for 3B with eligible fused mixed projections**. P selected that
kernel and A used the original attention. The table shows warm median
milliseconds for A → P. The first four columns after the run identify
input and output ID counts and report first-ID latency. Wins compare first
IDs for 480 → 17 within a round. The last column includes decode.

| Backend | Run | 42 → 17 | 225 → 17 | 480 → 17 | 42 → 49 | Wins | Total at 480 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | First | 54.4 → 54.4 | 246.2 → 241.5 | 517.8 → 495.1 | 54.4 → 54.3 | 8/8 | 815.8 → 793.9 |
| Chrome | Repeat | 58.1 → 58.0 | 268.7 → 277.0 | 605.1 → 575.0 | 58.2 → 57.9 | 7/8 | 920.4 → 897.9 |
| Chrome | Recheck | 57.2 → 56.5 | 271.0 → 268.4 | 575.2 → 542.8 | 56.5 → 57.3 | 8/8 | 900.5 → 866.9 |
| Dawn | First | 58.3 → 56.4 | 272.2 → 272.8 | 581.6 → 555.2 | 56.8 → 57.1 | 8/8 | 896.7 → 884.0 |
| Dawn | Repeat | 69.6 → 70.4 | 369.1 → 359.2 | 806.3 → 727.8 | 65.3 → 66.8 | 7/8 | 1188.6 → 1102.5 |
| Dawn | Recheck | 64.0 → 60.6 | 281.0 → 294.7 | 651.9 → 623.1 | 60.7 → 59.5 | 6/8 | 997.3 → 989.6 |

Absolute times varied across runs. In the 24 pairs above, the median
P − A first-ID difference at 480 was −22.5 ms on Chrome and −30.7 ms
on Dawn. Total time improved in 21 and 18 pairs respectively. At 225
the median paired difference was −4.7 ms on Chrome (18 wins) and
−0.03 ms on Dawn (12 wins). At 42 it was within 0.2 ms on both backends
and both output budgets. Differences between two medians can have a
different sign from the median of paired differences.

At 3B, all arms requested 2,036,014,528 buffer bytes and issued four
submissions and 1,180 dispatches through the first ID at 225. These
include 144 QKV, 144 SwiGLU and 288 separate projection dispatches.
The larger workgroup scratch is local to each attention workgroup.
First-use P at 225 ranged from 257.8 to 259.8 ms on Chrome and 265.0
to 267.5 ms on Dawn. A loaded first, so setup differences can include
cache warming. The largest median paired decode increase across these
workloads was 4.7 ms for 48 subsequent IDs on Dawn. The decode graph
is unchanged. At 480 the paired decode differences were −0.02 ms on
Chrome and +1.0 ms on Dawn. The 0.5B and 1.5B production comparisons
confirmed that A and P both selected reference attention with fusion.

The stop checks measure abort through completion of the first submitted
chunk. In the repeat and recheck the grouped P medians rose by 2.5 and
1.8 ms on Chrome and 7.4 and 4.8 ms on Dawn. A always went first.
The follow-up at `35243675ce7ea524695afe2596d304a695ea5c84` changed
only the timing harness and report. With 24 alternating 3B abort pairs,
median paired P − A fell to −0.7 ms on Chrome and −0.4 ms on Dawn.
The grouped slowdown did not persist. The same follow-up measured eight
more rounds per workload and size. On Chrome, 3B first-ID time at 480
fell from 676.0 to 618.6 ms (7 wins), and on Dawn from 663.1 to 626.0
(6 wins). At 225 the medians fell from 314.6 to 305.3 on Chrome and
308.0 to 303.5 on Dawn. The smaller controls used identical kernels,
yet the 1.5B Dawn 480 medians differed by 46.9 ms in this set. Treat
single-run differences cautiously.

Across all four unforced sets, 3B at 480 won 30/32 Chrome and 27/32
Dawn first-ID pairs. Total time improved in 27/32 and 23/32 pairs.
The 225-ID benefit was less consistent, particularly on Dawn. No
repeatable material regression emerged in short requests, decode, setup
or balanced stops. Retain C on the eligible 3B path only. Keep the
reference shader for the other sizes, unsupported devices, setup
recovery, serial prompts and decode.

## Validation and comparison

The M4 Max ran macOS 27.2.1 build 26B131, Chrome 159.0.8154.113,
Node 26.12.1, npm 11.20.0 and native webgpu 0.6.2. The CPU oracle
was llama.cpp build 10566 at `bb4caa754`. All four files passed digest
verification. Both clean installs, build, 50 unit tests, smoke, GPU,
[real-model](evidence/attention/results.json) and prefill checks passed.
The latter cover [Chrome GGUF](evidence/attention/verify-prefill-gguf-chrome.json),
[Chrome split](evidence/attention/verify-prefill-split-chrome.json),
[Dawn GGUF](evidence/attention/verify-prefill-gguf-native.json) and
[Dawn split](evidence/attention/verify-prefill-split-native.json).

Scaling, mixed and attention verification passed for all three sizes
after selection. The [fusion operators](evidence/attention/combined-operators.json)
and [3B fusion verification](evidence/attention/combined-scaling-3.json)
also passed. The latter compares P against separate projections using
the same tiled attention (A37) and checks the earlier projection arms
with reference attention. Each backend matched the corresponding
control exactly across 49 logit vectors per configuration.

The [Series 3 report](benchmarks.md) regenerated byte-for-byte from
[the new archive](evidence/compare/2026-12-23T07-17-34.733Z.json).
The protocol is unchanged. Transformers.js 1.5B q4 failed allocation,
q4f16 generated invalid outputs, and 3B failed ONNX type checking.
Those cases remain excluded. Compared with the
[previous archive](evidence/compare/2026-12-23T06-05-24.973Z.json),
3B Chrome median first-ID time moved from 290.9 to 277.0 ms at 225
and from 61.8 to 60.4 ms at 42. The ranges overlap. These separate
runs do not establish the attention effect. Use the paired results
above for that comparison.

The final evidence commit changes documentation and raw data only.
The [interrupted pre-fusion run](evidence/attention/historical/interrupted-attention-final-3-chrome.json)
is retained for provenance and excluded from all tables. Hosted CI must
run on the published revision before merge. Publication checks follow
merge and Issue closure.
