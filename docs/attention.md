# FP32 prefill attention experiments for #37

## What changes

The control A uses the [original attention shader](../src/kernels.js)
and [#35 projection plan](mixed.md) including 64-ID chunks on the
reference machine. The [three alternatives](../src/attention.js) change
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
npm run bench:attention -- --mode screen
npm run bench:attention -- --mode final
npm run bench:attention -- --mode production
node bench/tiles/report.js --attention artifacts/run-attention-{final,production}-*.json
npm ci --ignore-scripts --prefix bench/compare
npm run bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
```

Append `-- 3` to a verification command or `--model 3` to a benchmark
for one size. Use `--tag repeat` for independent repeats. P loads
without a plan override. A explicitly selects the #35 geometry. Screen
uses four rotated rounds. Final uses eight, reversing order on the
second cycle. Production uses eight paired rounds. The [runner](../bench/tiles/workload.js)
records load, first use, warmups, each fresh request, three aborts and
a fresh generation after reset. It checks exact prompt and output IDs,
budgets, actual dispatches and selected plans. Warm medians exclude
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

At `68d9dae9999e526cf2b98ea604cb49a7f194e453` on Chrome 159.0.8154.113
and Dawn, each size passed the following checks. The links contain
per-step observations for both backends. The maxima below cover all
three candidates, both backends, 16 counting steps and four steps on
each of five additional prompts against expanded llama.cpp FP32.

| Size | FP32 max | Mixed max | Mixed worst RMS | Original checks |
| --- | ---: | ---: | ---: | --- |
| [0.5B](evidence/attention/attention-scaling-0.5.json) | 0.000118 | 0.02535 | 0.00486 | [Scaling](evidence/attention/scaling-0.5.json), [mixed](evidence/attention/mixed-scaling-0.5.json) |
| [1.5B](evidence/attention/attention-scaling-1.5.json) | 0.000420 | 0.03061 | 0.00731 | [Scaling](evidence/attention/scaling-1.5.json), [mixed](evidence/attention/mixed-scaling-1.5.json) |
| [3B](evidence/attention/attention-scaling-3.json) | 0.000353 | 0.09902 | 0.02081 | [Scaling](evidence/attention/scaling-3.json), [mixed](evidence/attention/mixed-scaling-3.json) |

Values are rounded up. The two documented 3B direct GGUF exceptions
remain visible in the records. Changing FP32 reduction order can also
change later projection rounding. For example, the 3B mixed maximum
against expanded FP32 rose from 0.03418 for A to 0.04235 for B/C
and 0.09901 for S. All satisfy the same gates. No high-margin errors
occurred. All five free generations matched A exactly on both backends.
At 33, 63, 64, 65, 225, 480 and 511 IDs, prefill and next cached decode
differed from the corresponding controls by at most 0.000358 for FP32
and 0.03152 for mixed versus A. Future-token changes, cancellation
and reset passed. Injected attention setup failure retained the mixed
projection shapes. Masking shader-f16 exercised the FP32 fallback.

## Operator and generation results

[Raw operator records](evidence/attention/attention-operators.json) include
a maximum absolute error below 0.00000023 across all shapes. These are
3B medians in microseconds per dispatch from WebGPU timestamps. Rows
refer to a single layer and slab. For example, the last slab of a
480-ID prompt starts at 448 and has 32 queries.

| Backend | Start | Rows | A | S | B | C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | 0 | 42 | 24.6 | 24.6 | 20.5 | 20.5 |
| Chrome | 0 | 64 | 79.9 | 65.5 | 48.1 | 49.2 |
| Chrome | 192 | 33 | 146.4 | 107.5 | 94.2 | 97.3 |
| Chrome | 416 | 64 | 466.9 | 354.3 | 208.9 | 205.8 |
| Chrome | 448 | 32 | 270.3 | 213.0 | 190.5 | 190.5 |
| Chrome | 511 | 1 | 104.4 | 81.9 | 188.4 | 188.4 |
| Dawn | 0 | 42 | 54.3 | 60.4 | 53.2 | 36.9 |
| Dawn | 0 | 64 | 109.6 | 102.4 | 89.1 | 86.0 |
| Dawn | 192 | 33 | 328.7 | 246.8 | 247.8 | 257.0 |
| Dawn | 416 | 64 | 662.5 | 553.0 | 415.7 | 360.4 |
| Dawn | 448 | 32 | 408.6 | 395.3 | 363.5 | 335.9 |
| Dawn | 511 | 1 | 199.7 | 167.9 | 369.7 | 352.3 |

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
| Chrome | 42 | 93.5 | 105.7 | 92.1 | 92.4 |
| Chrome | 225 | 375.8 | 388.8 | 409.0 | 385.8 |
| Chrome | 480 | 803.0 | 767.4 | 701.6 | 782.1 |
| Dawn | 42 | 140.4 | 139.2 | 169.2 | 147.7 |
| Dawn | 225 | 527.1 | 500.6 | 531.1 | 508.6 |
| Dawn | 480 | 923.8 | 1041.9 | 842.1 | 792.2 |

Other Soku jobs used the same Mac during this study. In particular the
[interrupted 3B run](evidence/attention/interrupted-attention-final-3-chrome.json)
overlapped another benchmark. Its Chrome baseline spanned 315.8–857.6 ms
at 225. B and C showed lower median TTFT but B's median stop time
rose from 135.2 to 165.5 ms. All arms requested 2,038,832,576 GPU
buffer bytes and used four prefill submissions and 1,756 dispatches
at 225. Treat the timings as diagnostic only.

At 0.5B, C improved Chrome 480-ID TTFT from 128.9 to 123.4 ms
and from 138.8 to 133.5 ms on repeat. The 42-ID medians barely
changed. At 1.5B the first eight rounds favored C at 480 on Chrome
(367.1 to 349.7 ms), while the Dawn median changed little (518.3
to 515.5 ms). Dawn B regressed to 546.1 ms. The unforced 0.5B
production run confirmed the unchanged reference attention path.

## Decision and remaining checks

**Keep the current default for every size. Refs #37. Hold merge.**
The operator improvements warrant further measurement. The evidence
cannot establish repeatable 3B end-to-end gains or rule out shorter
prompt, setup and stop regressions.

* AC1 passed locally at the measured revision. Both clean installs,
  build, 48 Node tests, smoke and GPU tests passed. The [real model](evidence/attention/results.json)
  and [prefill](evidence/attention/) checks passed, including both
  layouts. AC2 passed with the commands above split by size and
  verified original GGUF files. No numerical limits were changed.
* AC3 and AC4 remain open. On 2026-12-23 after the 3B Chrome final
  measurements, Dawn lost access to MTLCompilerService during RMS
  pipeline setup. A fresh native operator process reported lookup
  error 141, including outside the sandbox. Chrome then aborted on
  launch with SIGABRT. No candidate was adopted. Retry in a healthy
  reference Mac session when Chrome launches, Metal compiles and
  competing GPU jobs have stopped. Check main for intervening work.
  Rerun the operator check and the full screen, final, repeat and
  production commands, especially 3B on both backends, the 1.5B
  repeat and the 1.5B/3B unforced comparisons. Review paired results
  and rerun correctness after any selection change.
* AC5 remains open. All Series 3 inputs verified but
  `npm run bench:compare -- --model all` failed launching Chrome.
  The [previous report](benchmarks.md) regenerated byte-for-byte from
  [its archive](evidence/compare/2026-12-23T02-51-01.523Z.json).
  Preserve that measured revision and N/A reasons until a fresh
  three-size comparison and report pass. Run hosted CI and attach
  current-head evidence before merge. Publication checks follow merge
  and closure.
