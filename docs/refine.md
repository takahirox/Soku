# Mixed FFN rows and wider projections for 3B

[Issue #69](https://github.com/takahirox/Soku/issues/69) starts at
b51dd9f. The [previous selection](wide.md) is the baseline.
[Acceptance is blocked](#acceptance-and-retry) by outside GPU activity. All arms
use the same 128-ID capacity, pruning, attention cutoff, FP32 K/V
cache, mixed stores, Q4 layout, eight down partitions and Q6_K head.
The smaller models are independent default loads.

## Implementation

On the pruned 3B plan, `tiles.refine` accepts independent `gate` and
`down` objects with `prefix: true` and/or a `full` shape. The
[planner](../src/tiles.js) uses complete 128-row tiles where requested,
then the existing complete 64-row tiles. Prefix mode permits one 64-row
tile before a narrow remainder. At 97 rows the gate runs 64, 32 and a
guarded 8 with one live row. At 96 it runs 64 and 32. Both start the
narrow shader at row 64. The last guarded tile at 97 starts at 96.
Rows below 64 and the one-query final suffix use the original kernels.

The [down shader](../src/down.js) offsets the activation and the
FP32 partial index together. It rounds the remainder up to 16 inside
the 128-row capacity. The padded scratch slots cannot feed the one
ordered live-row reduction. The first 35 layers also compute the next
RMSNorm there. Each workgroup owns a contiguous range of complete
panels from floor(p × panels / 8) up to floor((p + 1) × panels / 8).
Depth 32 gives 344 panels instead of 172. This changes FP32 grouping.
No layer retains the 8 MiB scratch across the reduction.

For QKV and attention output, `tiles.refine.qkv` and
`tiles.refine.output` select independent shapes and dot or FMA.
At 64 or more live rows the [shared generator](../src/q4.js) stages
FP16 panels cooperatively, reuses four output channels per lane and
accumulates in FP32. Only input reads and final writes are guarded.
All lanes execute both barriers per K panel. QKV adds a length uniform
at binding 10 after all three biases. KV-only skips the first 2048
channels. Output reads the direct FP16 attention result and adds to
the FP32 residual. Resource checks and a transactional retry preserve
the previous tiles and pruning before the existing recovery ladder.
The general cooperative tiling approach follows the
[TVM matmul reference](https://github.com/apache/tvm/blob/main/python/tvm/s_tir/dlight/gpu/matmul.py).
It does not identify WebLLM's compiled schedule.

## Protocol

Use the [reference machine and oracle](scaling.md#run-the-checks)
and [quiet protocol](epilogue.md#protocol-fixed-before-screening).
Require three consecutive outside-GPU samples of at most 150 ms
per two seconds before launch. Exclude overlapping benchmarks,
three consecutive busy intervals during measurement, thermal warnings,
fallbacks, invalid timestamps, mismatched IDs and incomplete runs.
Keep both backends serial. Use clean commits for each stage.

The [screen](../bench/tiles/wide-screen.js) uses an unpruned capture
graph only for replay. A separate last FFN norm destination preserves
the normalized QKV input. Replays use resident model weights and live
activations with fresh destinations. Each timestamp spans eight complete
operators, including the reduction for down. Compare all live outputs
against the original after warmup, check the grids and rotate each
variant through every position twice, reversing the second cycle.
The [shape list](../bench/tiles/refine.js) crosses projection arithmetic
with geometry, including a guarded 16-row control. Full FFN tiles use
depth 32 because just the 128-row input would consume 16 KiB at depth
64. The 256-lane 128 × 64 gate fits exactly at depth 32.

For matched generation, compare changes within each round against the
independent P minus A repeat. Use full-request TTFT, total time and
prefill GPU timestamps for 225 and 480 IDs. Review decode, setup, first
use, memory, both short budgets and cancellation drain and restart.
Keep the current defaults until fresh sessions agree beyond repeat
variation. Preserve the [comparison archive](benchmarks.md) until a
qualifying refresh.

## Diagnostic screen and grids

The first attempt at 8806320 found an omitted down-tail capacity.
The [Chrome](evidence/refine/probe-slabs-screen-3-chrome.json.gz) and
[Dawn](evidence/refine/probe-slabs-screen-3-dawn.json.gz) diagnostic
reruns at 53c6f7d passed output checks. Both are **excluded** by design.
The [monitor](evidence/refine/probe-activity.json.gz) shows sustained
outside activity. The screen exercised the 64- and 95-row cases at
position zero, full slabs at zero, 97 rows at 128 and 96 rows at 384.

The following observed grids compare the balanced full FFN tiles,
mixed prefixes and square FMA projections to production. Down also
dispatched 1 × live rows exactly once in each case. Bytes count logical
Q4 blocks including scales at 18 bytes per 32 weights. They say nothing
about physical bandwidth, occupancy or cache hits. Timings are medians
in ms per resident operator, for debugging only.

| Operator and rows | Original → trial grids | Weight bytes before → after | Chrome ms | Dawn ms |
| --- | --- | ---: | ---: | ---: |
| Gate 128 | 344×2 → 344×1 | 50,724,864 → 25,362,432 | 1.118 → 1.155 | 1.118 → 1.130 |
| Gate 97 | 344×3 + 344×1 → three 344×1 | 101,449,728 → 76,087,296 | 0.958 → 1.016 | 0.958 → 1.036 |
| Gate 96 | 344×3 → two 344×1 | 76,087,296 → 50,724,864 | 0.840 → 0.901 | 0.872 → 0.922 |
| Down 128 | 64×16 → 64×8 | 25,362,432 → 12,681,216 | 0.606 → 0.602 | 0.598 → 0.598 |
| Down 97 | 64×56 → 64×8 + 64×24 | 88,768,512 → 50,724,864 | 0.573 → 0.606 | 0.610 → 0.618 |
| Down 96 | 64×48 → 64×8 + 64×16 | 76,087,296 → 38,043,648 | 0.500 → 0.532 | 0.512 → 0.541 |
| QKV 128 | 160×8 → 80×4 | 23,592,960 → 11,796,480 | 0.303 → 0.168 | 0.303 → 0.172 |
| QKV 97 | 160×7 → 80×4 | 20,643,840 → 11,796,480 | 0.270 → 0.172 | 0.270 → 0.172 |
| QKV 96 | 160×6 → 80×3 | 17,694,720 → 8,847,360 | 0.217 → 0.131 | 0.283 → 0.164 |
| Output 128 | 128×8 → 64×4 | 18,874,368 → 9,437,184 | 0.229 → 0.147 | 0.229 → 0.147 |
| Output 97 | 128×7 → 64×4 | 16,515,072 → 9,437,184 | 0.221 → 0.147 | 0.221 → 0.147 |
| Output 96 | 128×6 → 64×3 | 14,155,776 → 7,077,888 | 0.188 → 0.106 | 0.184 → 0.106 |

For diagnostic generation, A and P each open the unforced baseline.
B tests only the closest full FFN candidate, down 128 × 32 × 32 with
128 lanes. The prefix and larger gate added time in the diagnostic.
C uses 32 × 32 × 64 with 128 lanes and FP32 FMA for both projections.
It performed consistently across partial and full lengths in the probe.
D combines B and C. The smaller models use A and P only.

## Correctness

The [oracle run](evidence/refine/refine-scaling-3.json.gz) at 7ca11c7
used Chrome 159.0.8154.113 and native Dawn on the Apple M4 Max.
All arms covered 1, 16, 31–33, 42, 63–65, 95–97, 127–129, 224–225,
255–257, 480 and 511 IDs followed by decode, 512 prefill only and
511 with custom chunks of 33, 64, 65, 95, 96 and 97. The mixed
criteria and high-margin decisions passed. All free continuations
agreed. The earlier [direct GGUF exceptions](scaling.md#correctness-criteria)
still apply. The maximum baseline FP32 error was 0.000332.

| Arm | Maximum boundary logit change vs A | Maximum vector RMS vs A | Worst final K / V row RMS vs llama.cpp |
| --- | ---: | ---: | ---: |
| P and prefix only | 0 | 0 | 0.00418 / 0.00751 |
| B | 0.03244 | 0.00719 | 0.00471 / 0.00844 |
| C | 0.07630 | 0.01403 | 0.00480 / 0.00754 |
| D and all | 0.07005 | 0.01385 | 0.00480 / 0.00754 |

Both backends agreed. The all arm adds both prefixes and a 256-lane
128 × 32 × 32 gate to D. Cache digests matched within each arithmetic
schedule. A first test at ed0f012 compared a 97-row chunk against a
128-row chunk after changing the suffix. The different split boundaries
shifted logits by 0.01347. Repeating with identical geometry restored
exact equality. All custom chunk comparisons retain their original
bounds. Cancellation, reset and masked capabilities passed. Injecting
a late failure at the final query binding destroyed all 86 optional
buffers before submission and restored A's plan, memory and logits.
The [entry checks](evidence/refine/slabs-entry.json.gz) at 53c6f7d
exercise the unforced CLI and built demo, including the same 225-ID
continuation. The inference source tree is f78d5fa6 on both revisions.

## Reproduction

Follow the [setup](scaling.md#run-the-checks) including the pinned
llama.cpp build 10566. Run the 3B reference once before sharing its
outputs. The [optional replay](../tests/expanded.js) checks a digest
over the expanded logits, final K/V and five extra prompt files.
Every suite still verifies the GGUF and recomputes direct CPU logits.
Omit the export to recompute the entire reference for each suite.
This run used digest
`61a1110cc15828abc8d4bf5166ee0054d3fb5cd4dc3f450971cbee76b8dc254f`.

```sh
npm ci --ignore-scripts
npm ci --ignore-scripts --prefix bench/compare
npm run models -- 3b q4_0 fp16 1.5b
mkdir -p artifacts
c++ -std=c++17 -O2 -I/opt/homebrew/include tests/reference.cpp -L/opt/homebrew/lib -lllama -o artifacts/reference
npm run build && npm test && npm run test:smoke
node tests/slabs.js
npm run test:gpu && npm run test:real && npm run test:prefill
npm run test:refine
export SOKU_3B_FP32=$(node tests/expanded.js)
for suite in down gate wide scaling mixed combined attention precision reuse subgroups epilogue slabs panels; do
  npm run "test:$suite" || exit 1
done
npm run test:head -- 16 192 1 3
npm run test:head -- 8 192 1 1.5
```

Use unique tags. For excluded diagnostics only, insert `--excluded`
immediately after the activity filename. Check the trace and
`pmset -g therm` after every run. Freeze the finalists after reviewing
a qualifying screen and before starting generation. On a change to
the diagnostic choices, rerun correctness and use a new commit.

```sh
python3 bench/tiles/quiet.py artifacts/resident-activity.json bench:refine -- --mode screen --tag resident
for tag in first second third; do
  python3 bench/tiles/quiet.py "artifacts/$tag-activity.json" bench:refine -- --mode final --tag "$tag"
done
python3 bench/tiles/quiet.py artifacts/edges-activity.json bench:refine -- --mode edges --tag edges
for size in 0.5 1.5; do
  python3 bench/tiles/quiet.py "artifacts/control-$size.json" bench:refine -- --mode final --model "$size" --tag control
done
node bench/tiles/head-report.js artifacts/*-slabs-*.json
python3 bench/tiles/quiet.py artifacts/compare-activity.json bench:compare -- --model all
```

Pass the three qualifying comparison files in ascending size order to
`npm run bench:report --` per [Series 3](scaling.md#run-the-comparison).
Regenerate the committed tables and check the timing records with

```sh
npm run bench:report -- docs/evidence/compare/2026-12-28T10-49-42.634Z.json
git diff --exit-code -- docs/benchmarks.md
node bench/tiles/head-report.js docs/evidence/refine/*-slabs-*.json.gz
```

## Resident selection

At 7ca11c7 screen6 qualified after five failed startup windows.
One 936.61 ms [outside interval](evidence/refine/screen6-activity.json.gz)
coincided with elevated Chrome times around the short cases.
[No thermal warning](evidence/refine/screen6-thermal.json.gz).
The [Chrome](evidence/refine/screen6-slabs-screen-3-chrome.json.gz)
and [Dawn](evidence/refine/screen6-slabs-screen-3-dawn.json.gz)
grids matched the diagnostic. Freeze B, C and D as specified above.

| Operator | Chrome original / trial ms | Dawn original / trial ms | Wins Chrome / Dawn |
| --- | ---: | ---: | ---: |
| Gate prefix 97 | 0.958 / 1.012 | 1.171 / 1.241 | 0 / 0 of 4 |
| Gate prefix 96 | 0.836 / 0.901 | 1.065 / 1.130 | 0 / 0 of 4 |
| Down prefix 97 | 0.578 / 0.606 | 0.721 / 0.741 | 0 / 0 of 4 |
| Down prefix 96 | 0.500 / 0.541 | 0.618 / 0.655 | 0 / 0 of 4 |
| Gate balanced 128 | 1.098 / 1.130 | 1.139 / 1.163 | 0 / 0 of 10 |
| Down balanced 128 | 0.737 / 0.737 | 0.684 / 0.672 | 3 / 7 of 10 |
| QKV square FMA 128 | 0.303 / 0.172 | 0.344 / 0.197 | 26 / 26 of 26 |
| QKV square FMA 97 | 0.270 / 0.172 | 0.315 / 0.197 | 26 / 26 of 26 |
| QKV square FMA 96 | 0.213 / 0.127 | 0.229 / 0.139 | 26 / 26 of 26 |
| Output square FMA 128 | 0.229 / 0.147 | 0.262 / 0.172 | 26 / 26 of 26 |
| Output square FMA 97 | 0.221 / 0.147 | 0.238 / 0.156 | 26 / 26 of 26 |
| Output square FMA 96 | 0.180 / 0.106 | 0.188 / 0.115 | 26 / 26 of 26 |

Reject the extra prefix dispatches and all 128-row gate variants
from generation. Carry down balanced to check its small, inconsistent
effect in context. Geometry accounts for much of the projection
difference. At 128 rows the square dot kernel took 0.180 and 0.213 ms
for QKV and 0.156 and 0.180 ms for output on Chrome and Dawn.
FMA improved those medians again. Taller variants tied square FMA
for QKV at 128 but lost at 96.

## Excluded generation

The first generation session at 7ca11c7 started quietly but had 268
overlapping triples of busy samples in its [281-sample trace](evidence/refine/first-activity.json.gz).
Exclude both [Chrome](evidence/refine/first-slabs-final-3-chrome.json.gz)
and [Dawn](evidence/refine/first-slabs-final-3-dawn.json.gz).
The following ten-round paired medians document the exclusion. Ratios
are A/arm. Times are arm minus A in ms. The first four columns of
measurements give 225 / 480 with 17 outputs. The last gives the drain
and immediate short restart differences.

| Arm | TTFT ratio | GPU prefill | Total | Decode | Drain / restart |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chrome P | 0.981 / 1.006 | 0.2 / 2.3 | 6.8 / 0.0 | 2.4 / 19.7 | 0.7 / 0.1 |
| Chrome B | 0.975 / 0.966 | -0.5 / 0.8 | -8.0 / 15.6 | -3.7 / 47.8 | 0.0 / 0.0 |
| Chrome C | 1.057 / 1.037 | -17.0 / -35.1 | -26.1 / 14.2 | -1.0 / 41.9 | -8.9 / -0.4 |
| Chrome D | 1.048 / 1.071 | -17.0 / -35.7 | -19.4 / -27.7 | -2.3 / 4.0 | -7.2 / -0.1 |
| Dawn P | 0.989 / 1.005 | -1.6 / 2.2 | 4.2 / 53.4 | 2.1 / 5.5 | 8.7 / 2.5 |
| Dawn B | 0.990 / 1.008 | -5.6 / -4.8 | 4.6 / -19.7 | 1.2 / -15.7 | -7.9 / 0.5 |
| Dawn C | 1.065 / 1.079 | -22.2 / -46.9 | -28.7 / -28.5 | -3.7 / -5.8 | -23.7 / -5.4 |
| Dawn D | 1.075 / 1.079 | -16.1 / -39.1 | -27.1 / -50.0 | -5.8 / 3.1 | -3.4 / -0.9 |

All arms requested 2,045,583,048 bytes after greedy setup.
Warmup traces show 35 QKV and one KV-only dispatch per slab.
KV-only grids went from 32×8 to 16×4 for a full slab, 32×7 to
16×4 at 97 and 32×6 to 16×3 at 96. The last query stayed narrow.
There were 628 / 1169 prefill dispatches across 2 / 4 submissions.
Chrome C took 2.83 s to ready, 20.9 ms for batch setup and 570.6 ms
to the first ID on first use versus 2.95 s, 17.9 ms and 173.5 ms
for P. Dawn C took 1.75 s, 94.1 ms and 165.6 ms versus 1.80 s,
47.7 ms and 176.9 ms for P. Chrome P minus A TTFT at 480 spanned
−374 to +474 ms. The short and extended requests use unchanged
kernels yet Chrome D's median TTFT was 102 / 70 ms compared with
142 / 66 ms for A. These measurements cannot establish practical
gains or acceptable regressions.

## Acceptance and retry

**Hold merge. Refs #69.** Keep production unchanged on every model.
A resident gain alone cannot justify selecting C. Neither B nor D
has demonstrated a repeatable full-inference gain above P variation.

- **AC1 passed locally.** See the [suite log](evidence/refine/checks.log),
  [oracle](#correctness), [resource and offset tests](../tests/refine.test.js),
  [gate](evidence/refine/gate-operators.json.gz),
  [down](evidence/refine/down-operators.json.gz) and
  [biased QKV and KV-only checks](../tests/combined.js).
  All 84 unit tests passed. The driver paused between combined and
  attention for timing, so the combined exit timestamp includes that wait.
- **AC2 incomplete.** The [screen](#resident-selection) qualified.
  [Generation](#excluded-generation) did not. The
  [second attempt](evidence/refine/second-activity.json.gz) saw
  205.73–421.12 ms in all 15 startup samples. The monitor records
  whether exclusion was forced at launch. Review the samples as well.
  Startup waits ending with exit −15 stopped before launching npm.
  Retry the three fresh sessions, edges and smaller controls on an
  uncontended reference Mac with the same frozen choices. Require
  three consecutive quiet intervals before each run and repeat any
  inconclusive comparison.
- **AC3 open.** The unforced [entry points](evidence/refine/slabs-entry.json.gz)
  passed. Reassess each candidate against the repeat and other arms
  after AC2. Verify any selected change again unforced on both backends.
- **AC4 incomplete.** The three comparison files at 7ca11c7 are
  excluded for 34 overlapping busy triples after launch in the
  [comparison monitor](evidence/refine/compare-activity.json.gz).
  The raw [0.5B](evidence/refine/comparison-2026-12-29T01-15-19.415Z.json.gz),
  [1.5B](evidence/refine/comparison-2026-12-29T01-16-05.736Z.json.gz)
  and [3B](evidence/refine/comparison-2026-12-29T01-17-22.480Z.json.gz)
  files passed rendering checks. The 3B ONNX graph still failed to
  load. Leave the [last valid table](benchmarks.md), N/A explanations
  and [archive](evidence/compare/2026-12-28T10-49-42.634Z.json)
  intact. Regeneration was byte-identical. Refresh on the idle Mac
  after selection. The local build, unit and smoke equivalents passed.
  The hosted `check` job and PR evidence links require a submitted head.

A [third generation startup](evidence/refine/third-activity.json.gz)
after the comparison measured 315.37–338.96 ms outside GPU time for
15 consecutive intervals. Wait for that external load to drop before
retrying. No thermal warnings were recorded. Local checks and raw
measurements through 7ca11c7 cover the current inference sources.
931aec1 adds paired decode-time verification to the report. Only
documentation and archived evidence follow it.

After complete merge and Issue closure, record the deployed Pages
revision, unforced 3B selection, a long request, cancellation and a
fresh request.
