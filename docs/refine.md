# Mixed FFN rows and wider projections for 3B

[Issue #69](https://github.com/takahirox/Soku/issues/69) starts at
b51dd9f. The [previous selection](wide.md) is the baseline.
[Three qualifying sessions](#repeated-generation) support adopting the
wider projections alone for 3B. All 3B arms use the same 128-ID
capacity, pruning, attention cutoff, FP32 K/V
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
Use the [maintainer's guidance](https://github.com/takahirox/Soku/issues/69#issuecomment-8172321911)
to retain contended measurements separately. A diagnostic launch
remains excluded from the idle series even when the GPU quiets down.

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

Reproduce the screen at 7ca11c7 and the five-arm trials at d0b5bef
(or ae7b91d). At 71ab18d the same five arms use explicit old plans
for A and P. Production mode compares independent loads of these
plans against unforced C. Use unique tags. For excluded diagnostics
only, insert `--excluded` immediately after the activity filename.
Check the trace and capture `pmset -g therm` before and after each run. Freeze the finalists after reviewing
a qualifying screen and before starting generation. On a change to
the diagnostic choices, rerun correctness and use a new commit.

```sh
python3 bench/tiles/quiet.py artifacts/resident-activity.json bench:refine -- --mode screen --tag resident
for tag in idle1 idle2 idle3; do
  python3 bench/tiles/quiet.py "artifacts/$tag-activity.json" bench:refine -- --mode final --tag "$tag"
done
python3 bench/tiles/quiet.py artifacts/edges-activity.json bench:refine -- --mode edges --tag edges
python3 bench/tiles/quiet.py artifacts/control05-activity.json bench:refine -- --mode final --model 0.5 --tag control05
python3 bench/tiles/quiet.py artifacts/control15-activity.json bench:refine -- --mode final --model 1.5 --tag control15
# After selection, on the production revision
python3 bench/tiles/quiet.py artifacts/prod-activity.json bench:refine -- --mode production --tag prod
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

## Repeated generation

**Select C for 3B.** Keep the 64-row FFN kernels and the smaller
models unchanged. The three qualifying sessions below used the
unforced pre-#69 plan twice (A and P), the full-slab down tile (B),
both 32 × 32 × 64 FMA projections (C) and the combination (D).
All runs through the smaller controls measured
`d0b5befbd7fc5d91ccbfc751c916a33cd548d44b`, identical in tree to
reviewed head `ae7b91dd1bb43917deb7e79338d85fe9acce20bd`. The
[previous screen](#resident-selection) used the same inference sources.

Each fresh process ran Chrome and then Dawn. For each fixture rotate
the five arms across all positions, then reverse each order. Retain
all ten rounds. Pair observations within rounds, workloads, sessions
and backends. The GPU column uses separate balanced timestamp replays.
Each cell shows 225 / 480 inputs with 17 outputs. Ratios are median
A/arm TTFT. Times are median arm minus A in ms. Wins count lower TTFT.

| Session | Arm | TTFT ratio | TTFT | GPU prefill | Total | Decode | Wins of 10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| idle1 Chrome | P | 1.004 / 1.000 | -0.6 / 0.0 | 0.2 / -1.0 | -1.5 / 1.3 | -0.2 / 0.3 | 7 / 5 |
| idle1 Chrome | B | 0.996 / 0.999 | 0.6 / 0.4 | 0.0 / -2.0 | -1.6 / 2.7 | 0.0 / 0.8 | 4 / 5 |
| idle1 Chrome | C | 1.091 / 1.091 | -14.4 / -28.5 | -14.0 / -28.4 | -14.0 / -27.4 | -0.3 / 2.7 | 10 / 10 |
| idle1 Chrome | D | 1.083 / 1.092 | -13.2 / -28.8 | -14.1 / -30.1 | -13.0 / -27.9 | 0.8 / 0.9 | 10 / 10 |
| idle1 Dawn | P | 1.000 / 1.003 | -0.1 / -0.9 | -0.6 / 0.3 | 1.0 / -1.5 | -0.2 / 0.4 | 5 / 6 |
| idle1 Dawn | B | 1.006 / 1.012 | -1.0 / -4.3 | -1.5 / -3.1 | 1.4 / -5.9 | 1.7 / -0.6 | 6 / 7 |
| idle1 Dawn | C | 1.075 / 1.106 | -12.2 / -34.2 | -16.2 / -34.2 | -12.9 / -40.6 | -2.0 / -1.4 | 8 / 10 |
| idle1 Dawn | D | 1.091 / 1.110 | -16.5 / -35.1 | -16.1 / -32.5 | -17.0 / -39.4 | -2.0 / -2.6 | 7 / 9 |
| idle2 Chrome | P | 1.004 / 0.992 | -0.8 / 2.9 | 0.1 / 2.5 | -5.4 / -0.1 | 0.8 / 1.8 | 7 / 3 |
| idle2 Chrome | B | 1.014 / 1.000 | -2.4 / 0.1 | 0.0 / -2.8 | -2.4 / -1.1 | -0.2 / -0.2 | 5 / 5 |
| idle2 Chrome | C | 1.100 / 1.089 | -16.0 / -28.9 | -15.7 / -32.2 | -12.7 / -21.3 | -0.4 / 1.9 | 8 / 10 |
| idle2 Chrome | D | 1.074 / 1.090 | -11.9 / -28.6 | -15.2 / -34.0 | -12.9 / -24.3 | 1.5 / -0.6 | 9 / 10 |
| idle2 Dawn | P | 0.996 / 1.000 | 0.8 / 0.1 | -0.5 / 1.5 | 5.9 / 2.8 | 0.9 / 1.1 | 5 / 5 |
| idle2 Dawn | B | 0.982 / 0.997 | 3.6 / 1.2 | -0.9 / -5.8 | 8.8 / 3.9 | 2.3 / 1.4 | 1 / 4 |
| idle2 Dawn | C | 1.082 / 1.096 | -13.2 / -32.3 | -17.8 / -27.1 | -12.4 / -33.7 | 1.2 / -3.0 | 9 / 10 |
| idle2 Dawn | D | 1.104 / 1.098 | -16.8 / -32.1 | -15.9 / -32.8 | -15.2 / -36.3 | -0.4 / -2.7 | 9 / 9 |
| idle3 Chrome | P | 0.995 / 0.999 | 0.8 / 0.3 | 1.0 / 1.7 | 4.2 / 1.3 | 2.3 / 1.3 | 4 / 4 |
| idle3 Chrome | B | 1.005 / 1.002 | -0.8 / -0.6 | -1.2 / -4.7 | -1.4 / -1.4 | -0.9 / 0.6 | 8 / 6 |
| idle3 Chrome | C | 1.086 / 1.092 | -13.8 / -29.6 | -14.4 / -31.9 | -14.4 / -28.5 | -1.0 / 0.2 | 10 / 10 |
| idle3 Chrome | D | 1.085 / 1.085 | -13.6 / -27.2 | -15.2 / -32.7 | -14.2 / -26.7 | -0.6 / 1.8 | 9 / 10 |
| idle3 Dawn | P | 0.996 / 0.994 | 0.8 / 2.1 | 1.3 / 0.5 | -0.1 / 3.0 | -0.8 / 0.6 | 4 / 4 |
| idle3 Dawn | B | 0.999 / 1.037 | 0.2 / -13.3 | -1.0 / -0.8 | 0.7 / -16.5 | -1.5 / -3.2 | 5 / 7 |
| idle3 Dawn | C | 1.088 / 1.136 | -15.5 / -43.7 | -15.5 / -26.1 | -19.0 / -46.8 | -4.7 / -1.8 | 9 / 10 |
| idle3 Dawn | D | 1.087 / 1.079 | -15.3 / -26.7 | -15.8 / -31.7 | -12.0 / -35.2 | -0.9 / -3.4 | 9 / 7 |

A's absolute medians and the typical size of a repeat difference
(median absolute P minus A within rounds) put the shifts in context.
Each cell is still 225 / 480 ms.

| Session | A TTFT | A GPU | A total | A decode | Repeat TTFT | Repeat GPU | Repeat total | Repeat decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| idle1 Chrome | 172.4 / 342.1 | 161.6 / 334.5 | 366.8 / 596.9 | 194.3 / 254.9 | 1.1 / 0.9 | 1.0 / 1.7 | 4.3 / 1.5 | 1.2 / 0.5 |
| idle1 Dawn | 184.9 / 366.1 | 186.1 / 386.6 | 389.1 / 632.0 | 204.2 / 265.9 | 4.3 / 3.1 | 1.4 / 2.6 | 3.4 / 2.4 | 3.0 / 1.2 |
| idle2 Chrome | 174.9 / 349.7 | 174.7 / 360.4 | 378.2 / 615.0 | 201.2 / 262.4 | 5.7 / 3.9 | 1.1 / 2.8 | 13.2 / 5.4 | 5.7 / 2.6 |
| idle2 Dawn | 179.6 / 373.0 | 189.7 / 384.0 | 384.5 / 640.6 | 204.9 / 267.6 | 6.5 / 5.7 | 3.8 / 7.6 | 24.4 / 6.7 | 3.5 / 2.1 |
| idle3 Chrome | 173.2 / 346.8 | 177.1 / 366.3 | 373.6 / 604.9 | 200.4 / 259.1 | 10.0 / 2.7 | 5.1 / 3.6 | 8.2 / 5.7 | 3.0 / 2.7 |
| idle3 Dawn | 198.0 / 387.7 | 183.7 / 377.9 | 412.7 / 669.7 | 215.5 / 276.2 | 7.6 / 9.3 | 6.6 / 5.8 | 9.8 / 16.5 | 1.6 / 6.2 |

C reduced median TTFT beyond typical repeat variation in all twelve
comparisons. The smallest reduction was 12.2 ms at 225 and 28.5 ms
at 480. Total fell in all twelve, exceeding typical variation in ten.
At 225 in idle2 the Chrome and Dawn total reductions of 12.7 and
12.4 ms were within 13.2 and 24.4 ms of repeat noise. Decode changed
by −4.7 to +2.7 ms with no consistent direction. The independent
prefill timestamps and the [resident measurements](#resident-selection)
support attributing the gain to projections.

B failed to improve TTFT consistently on either backend. Although
D improved over A, paired D minus C TTFT ranged from −0.9 to +1.4 ms
at 225 and −1.9 to +8.8 ms at 480. The 480 GPU replays favored D
by 0.8–5.7 ms, but total time changed by −1.7 to +8.5 ms. Keep B
experimental. The 128-row gate and mixed prefixes already lost
the resident screen.

### Costs and controls

Each load has one observation for ready time, setup, batch setup and
first-use TTFT at 225, all in ms. Setup is included in ready. Load
order is fixed, so compare C with the repeated load P as well as A.
Drain and immediate 42-ID restart are medians from balanced aborts.
All 3B arms requested 2,045,583,048 GPU buffer bytes after greedy setup.

| Session | Arm | Ready / setup / batch / first | Drain / restart | Paired change vs A | Bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| idle1 Chrome | P | 1941.4 / 138.2 / 10.6 / 173.4 | 93.3 / 38.6 | 0.2 / 0.1 | 2045583048 |
| idle1 Chrome | C | 2084.8 / 223.0 / 100.5 / 158.8 | 79.9 / 38.4 | -7.0 / -0.1 | 2045583048 |
| idle1 Dawn | P | 1807.7 / 45.9 / 42.7 / 163.9 | 100.6 / 44.4 | 1.3 / -0.1 | 2045583048 |
| idle1 Dawn | C | 1638.7 / 49.7 / 46.8 / 162.8 | 90.5 / 44.6 | -11.5 / -0.1 | 2045583048 |
| idle2 Chrome | P | 1991.0 / 132.6 / 10.8 / 171.7 | 98.0 / 40.9 | 0.3 / -0.3 | 2045583048 |
| idle2 Chrome | C | 1995.6 / 138.5 / 15.2 / 157.6 | 84.1 / 41.4 | -8.7 / -0.1 | 2045583048 |
| idle2 Dawn | P | 1776.6 / 44.5 / 41.2 / 176.4 | 102.8 / 45.7 | 0.6 / -0.2 | 2045583048 |
| idle2 Dawn | C | 1643.3 / 48.8 / 45.9 / 161.8 | 93.0 / 45.7 | -7.3 / -0.1 | 2045583048 |
| idle3 Chrome | P | 1982.0 / 135.9 / 10.8 / 171.2 | 98.0 / 40.9 | -0.1 / 0.4 | 2045583048 |
| idle3 Chrome | C | 2013.5 / 139.5 / 15.5 / 162.7 | 84.9 / 41.2 | -7.0 / 0.4 | 2045583048 |
| idle3 Dawn | P | 1775.8 / 45.0 / 41.8 / 178.7 | 109.1 / 45.6 | 2.1 / 0.3 | 2045583048 |
| idle3 Dawn | C | 1649.0 / 50.8 / 47.7 / 159.4 | 95.0 / 45.2 | -9.7 / 0.1 | 2045583048 |

Allow for extra pipeline creation. Chrome idle1 C took 100.5 ms for
batch setup versus P's 10.6 ms. The gap fell below 5 ms on Chrome
in both repetitions and stayed below 6 ms on Dawn. First-use TTFT
fell against P in all six. C saved 7.0–11.5 ms of drain time with
restart shifts within 0.4 ms. No allocation increase was observed.
The short kernels are unchanged. Paired C minus A total time for
42→17 ranged from −2.7 to +7.5 ms and for 42→49 from −7.3 to
+1.7 ms. Chrome idle2's +6.5 ms short TTFT reversed to −5.1 ms
at the longer output budget. No consistent short regression emerged.

The two smaller models ran eight rounds of independent default loads
each. P minus A first-token shifts stayed within 0.9 ms at 225 and
480 and 0.1 ms at both 42-ID budgets. Requested bytes were
438,845,376 (0.5B) and 1,094,913,984 (1.5B) for both arms.


### Diagnostic repeats

Before the qualifying series, repeat1–3 used the same ten-round
schedule under the revised guidance. C reduced paired median TTFT
by 10.4–37.8 ms at 225 and 28.1–49.6 ms at 480. On repeat1 Dawn,
the total reductions of 39.3 and 28.0 ms were within typical repeat
differences of 53.7 and 30.3 ms. Its 42→49 total rose by 45.5 ms.
This did not persist in the qualifying sessions. Keep these
diagnostics separate from the adoption results.

### Boundary repeats under contention

Five rotations per run covered 33, 63–65, 95–97, 127–129, 224,
255–257 and 511 IDs, plus 42, 225 and 480. Use one output at 33
and 511 and 17 elsewhere. All three runs encountered sustained
outside activity. Treat them as diagnostics. The following C minus A
TTFT medians in ms show the transition to guarded projections and
the variability around full slabs. Each cell is Chrome / Dawn.

| Inputs | boundary | edges | edges2 |
| ---: | ---: | ---: | ---: |
| 33 | -0.2 / -0.3 | 0.2 / 0.3 | 0.2 / -0.8 |
| 63 | -0.4 / -0.1 | 0.1 / -0.2 | 0.0 / -0.4 |
| 64 | -2.4 / -2.2 | -2.2 / -2.4 | -2.3 / -2.9 |
| 65 | -3.3 / -4.9 | -3.8 / -4.1 | -3.8 / -4.6 |
| 95 | -5.6 / -6.0 | -5.8 / -8.5 | -5.3 / -6.9 |
| 96 | -5.9 / -5.2 | -5.8 / -6.3 | -4.7 / -6.6 |
| 97 | -5.2 / -7.3 | -6.2 / -6.0 | -6.3 / -16.3 |
| 127 | -9.9 / -3.2 | -7.5 / -6.9 | -7.3 / 4.9 |
| 128 | -6.1 / -5.1 | -0.3 / -7.0 | -7.7 / -20.1 |
| 129 | -3.7 / -8.4 | -9.0 / -6.7 | -8.3 / 0.4 |
| 224 | -9.7 / -17.3 | -10.6 / -12.9 | -25.5 / -15.5 |
| 255 | -16.2 / -16.5 | -15.4 / -15.9 | -14.1 / -5.5 |
| 256 | -143.5 / -15.3 | -14.4 / -15.7 | -8.0 / -15.9 |
| 257 | -20.2 / -15.1 | -20.1 / -16.4 | -15.2 / -37.0 |
| 511 | -52.6 / -46.7 | -43.1 / -39.0 | -29.2 / -41.4 |

At 256 the first Chrome run's TTFT change of −143.5 ms accompanied
a total change of only −11.0 ms. At 127 and 129 Dawn even reversed
direction in edges2. Do not extrapolate individual boundary results.
All trials passed the plan, prompt and output checks. The 225 and
480 traces retained 628 and 1169 prefill dispatches across two and
four submissions. The [grids](#diagnostic-screen-and-grids) changed
within dispatches. The final query always ran once.

## Production verification

At `71ab18d97f94be9eb9f96a37799f73ee5b98bb1c` (inference tree
`a2543ac4495546db2764cf958563a036d0ceebe4`), [the default](../src/model.js)
selects C on capable 3B devices. A and P freeze the previous graph
and load independently. All three production sessions had sustained
outside activity. These 12-round **contended** results check selection
and behavior. Use the three qualifying sessions above for adoption.
Columns retain the same definitions and order of input lengths.

| Session | Arm | TTFT ratio | TTFT | GPU prefill | Total | Decode | Wins of 12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prod Chrome | P | 0.945 / 0.994 | 10.1 / 2.3 | 2.0 / 0.3 | 11.6 / 10.9 | 0.6 / 6.6 | 4 / 3 |
| prod Chrome | C | 1.091 / 1.105 | -14.7 / -33.7 | -13.3 / -30.6 | -12.8 / -32.4 | -0.1 / 1.6 | 11 / 9 |
| prod Dawn | P | 1.002 / 0.970 | 1.3 / 15.9 | -0.2 / 1.8 | -2.5 / -1.7 | -3.8 / -1.2 | 6 / 5 |
| prod Dawn | C | 1.162 / 1.026 | -32.7 / -10.9 | -17.4 / -38.8 | -36.1 / -3.1 | -4.1 / -0.2 | 9 / 7 |
| prod2 Chrome | P | 0.952 / 0.992 | 9.6 / 3.3 | -0.3 / -0.3 | 10.8 / 6.6 | 1.7 / 0.3 | 5 / 3 |
| prod2 Chrome | C | 1.179 / 1.075 | -27.2 / -27.2 | -16.1 / -33.7 | -29.7 / -21.9 | -0.7 / 1.0 | 10 / 11 |
| prod2 Dawn | P | 1.093 / 0.970 | -19.5 / 12.1 | 1.3 / 0.2 | -19.7 / 23.6 | -3.6 / 7.7 | 9 / 4 |
| prod2 Dawn | C | 1.133 / 1.086 | -27.1 / -35.0 | -13.8 / -35.0 | -29.3 / -20.3 | -1.8 / 0.1 | 9 / 10 |
| prod3 Chrome | P | 0.977 / 0.947 | 3.9 / 25.3 | -0.5 / -0.9 | 12.9 / 37.3 | -5.3 / 10.8 | 6 / 5 |
| prod3 Chrome | C | 1.122 / 1.055 | -30.1 / -25.1 | -21.2 / -44.1 | -37.0 / -18.8 | -2.7 / 6.3 | 10 / 7 |
| prod3 Dawn | P | 1.023 / 1.021 | -12.5 / -26.2 | -1.2 / -5.0 | 13.6 / -75.9 | -4.2 / -21.5 | 7 / 8 |
| prod3 Dawn | C | 1.112 / 1.092 | -29.8 / -79.1 | -21.0 / -40.7 | -31.5 / -31.5 | -0.8 / 10.0 | 8 / 9 |

The first Dawn 480 total shift was only −3.1 ms against a typical
47.0 ms absolute A/P difference. In prod3 the pinned comparison
assets finished downloading during the session. On Dawn the raw
480 TTFT medians were 993.6 ms (A) and 1311.1 ms (C) even though
C won nine paired rounds. Typical absolute A/P variation reached
169.3 ms for TTFT and 270.8 ms for total. Do not infer a reliable magnitude
under contention. The [CLI and built demo](evidence/refine/selected-entry.json.gz)
used the unforced 32 × 32 × 64 FMA pair with 128 lanes, 8192 bytes
of workgroup storage each, original attention and FFN, 128-ID chunks
and pruning. Both produced identical 17 IDs at 225. The browser also
checked 42, 64, 65, 127, 128, 129, 480 and 511.

The [new independent oracle run](evidence/refine/selected-oracle.json.gz)
used production C and explicit historical controls. The seven effective
plans, error records, boundary results and free continuations matched
the [original run](#correctness) on each backend. Both D and the
unforced plan released 86 of 86 optional buffers on late failure
and restored A's logits, memory and plan through decode. The
[limit check](../tests/scaling.test.js) also verifies that ten available
bindings retain the prior pruned 128-ID graph without the wider pair.

## Activity, thermal status and raw trials

Each link below contains the raw JSON compressed with gzip. Startup
counts include waiting intervals through launch. Remaining samples
report median / maximum outside GPU ms per approximately two seconds.
Triples count overlapping runs of three outside samples above 150 ms
after launch. The first six runs used `--excluded` by design, including
the quiet repeat3 and smaller controls. The two earlier aborted starts
([second](evidence/refine/second-activity.json.gz) and
[third](evidence/refine/third-activity.json.gz)) contain no generation
trials. Only idle1–3, control05 and control15 qualified among the
five-arm and control repeats. The isolated 429.92 ms interval late
in idle3 did not recur. No samples were removed. All completed runs
reported no thermal or performance warning before or after timing.

| Tag | Evidence | Startup | Remaining | Outside ms | Triples |
| --- | --- | ---: | ---: | ---: | ---: |
| repeat1 | [activity](evidence/refine/repeat1-activity.json.gz) · [thermal](evidence/refine/repeat1-thermal.json.gz) · [Chrome](evidence/refine/repeat1-slabs-final-3-chrome.json.gz) · [Dawn](evidence/refine/repeat1-slabs-final-3-dawn.json.gz) | 3 | 298 | 399.2 / 2188.9 | 221 |
| repeat2 | [activity](evidence/refine/repeat2-activity.json.gz) · [thermal](evidence/refine/repeat2-thermal.json.gz) · [Chrome](evidence/refine/repeat2-slabs-final-3-chrome.json.gz) · [Dawn](evidence/refine/repeat2-slabs-final-3-dawn.json.gz) | 3 | 155 | 10.6 / 2129.0 | 5 |
| repeat3 | [activity](evidence/refine/repeat3-activity.json.gz) · [thermal](evidence/refine/repeat3-thermal.json.gz) · [Chrome](evidence/refine/repeat3-slabs-final-3-chrome.json.gz) · [Dawn](evidence/refine/repeat3-slabs-final-3-dawn.json.gz) | 3 | 149 | 10.1 / 1036.0 | 0 |
| boundary | [activity](evidence/refine/boundary-activity.json.gz) · [thermal](evidence/refine/boundary-thermal.json.gz) · [Chrome](evidence/refine/boundary-slabs-edges-3-chrome.json.gz) · [Dawn](evidence/refine/boundary-slabs-edges-3-dawn.json.gz) | 3 | 220 | 19.0 / 2034.3 | 77 |
| small | [activity](evidence/refine/small-activity.json.gz) · [thermal](evidence/refine/small-thermal.json.gz) · [Chrome](evidence/refine/small-slabs-final-0.5-chrome.json.gz) · [Dawn](evidence/refine/small-slabs-final-0.5-dawn.json.gz) | 3 | 17 | 13.0 / 57.5 | 0 |
| medium | [activity](evidence/refine/medium-activity.json.gz) · [thermal](evidence/refine/medium-thermal.json.gz) · [Chrome](evidence/refine/medium-slabs-final-1.5-chrome.json.gz) · [Dawn](evidence/refine/medium-slabs-final-1.5-dawn.json.gz) | 3 | 33 | 14.9 / 68.2 | 0 |
| idle1 | [activity](evidence/refine/idle1-activity.json.gz) · [thermal](evidence/refine/idle1-thermal.json.gz) · [Chrome](evidence/refine/idle1-slabs-final-3-chrome.json.gz) · [Dawn](evidence/refine/idle1-slabs-final-3-dawn.json.gz) | 3 | 146 | 20.3 / 64.2 | 0 |
| idle2 | [activity](evidence/refine/idle2-activity.json.gz) · [thermal](evidence/refine/idle2-thermal.json.gz) · [Chrome](evidence/refine/idle2-slabs-final-3-chrome.json.gz) · [Dawn](evidence/refine/idle2-slabs-final-3-dawn.json.gz) | 3 | 148 | 18.4 / 67.6 | 0 |
| idle3 | [activity](evidence/refine/idle3-activity.json.gz) · [thermal](evidence/refine/idle3-thermal.json.gz) · [Chrome](evidence/refine/idle3-slabs-final-3-chrome.json.gz) · [Dawn](evidence/refine/idle3-slabs-final-3-dawn.json.gz) | 3 | 151 | 17.1 / 429.9 | 0 |
| edges | [activity](evidence/refine/edges-activity.json.gz) · [thermal](evidence/refine/edges-thermal.json.gz) · [Chrome](evidence/refine/edges-slabs-edges-3-chrome.json.gz) · [Dawn](evidence/refine/edges-slabs-edges-3-dawn.json.gz) | 3 | 199 | 11.3 / 1713.4 | 12 |
| control05 | [activity](evidence/refine/control05-activity.json.gz) · [thermal](evidence/refine/control05-thermal.json.gz) · [Chrome](evidence/refine/control05-slabs-final-0.5-chrome.json.gz) · [Dawn](evidence/refine/control05-slabs-final-0.5-dawn.json.gz) | 6 | 17 | 7.6 / 48.2 | 0 |
| control15 | [activity](evidence/refine/control15-activity.json.gz) · [thermal](evidence/refine/control15-thermal.json.gz) · [Chrome](evidence/refine/control15-slabs-final-1.5-chrome.json.gz) · [Dawn](evidence/refine/control15-slabs-final-1.5-dawn.json.gz) | 3 | 33 | 8.8 / 50.4 | 0 |
| edges2 | [activity](evidence/refine/edges2-activity.json.gz) · [thermal](evidence/refine/edges2-thermal.json.gz) · [Chrome](evidence/refine/edges2-slabs-edges-3-chrome.json.gz) · [Dawn](evidence/refine/edges2-slabs-edges-3-dawn.json.gz) | 3 | 217 | 65.3 / 2005.9 | 77 |
| prod | [activity](evidence/refine/prod-activity.json.gz) · [thermal](evidence/refine/prod-thermal.json.gz) · [Chrome](evidence/refine/prod-slabs-production-3-chrome.json.gz) · [Dawn](evidence/refine/prod-slabs-production-3-dawn.json.gz) | 3 | 147 | 689.1 / 1985.9 | 95 |
| prod2 | [activity](evidence/refine/prod2-activity.json.gz) · [thermal](evidence/refine/prod2-thermal.json.gz) · [Chrome](evidence/refine/prod2-slabs-production-3-chrome.json.gz) · [Dawn](evidence/refine/prod2-slabs-production-3-dawn.json.gz) | 3 | 131 | 195.8 / 1922.3 | 52 |
| prod3 | [activity](evidence/refine/prod3-activity.json.gz) · [thermal](evidence/refine/prod3-thermal.json.gz) · [Chrome](evidence/refine/prod3-slabs-production-3-chrome.json.gz) · [Dawn](evidence/refine/prod3-slabs-production-3-dawn.json.gz) | 4 | 218 | 431.9 / 2069.0 | 103 |
| compare-idle | [activity](evidence/refine/compare-idle-activity.json.gz) · [thermal](evidence/refine/compare-idle-thermal.json.gz) | 3 | 144 | 196.4 / 2222.5 | 65 |
| compare-retry | [activity](evidence/refine/compare-retry-activity.json.gz) · [thermal](evidence/refine/compare-retry-thermal.json.gz) | 15 | 0 | — | 0 |
| compare-last | [activity](evidence/refine/compare-last-activity.json.gz) · [thermal](evidence/refine/compare-last-thermal.json.gz) | 25 | 151 | 110.7 / 2414.6 | 36 |
| compare-final | [activity](evidence/refine/compare-final-activity.json.gz) · [thermal](evidence/refine/compare-final-thermal.json.gz) | 3 | 144 | 93.5 / 2391.8 | 34 |

## Browser comparison

At 71ab18d the [refreshed comparison under contention](benchmarks-refine.md)
used the [three raw Series 3 records](evidence/refine/contended.json.gz)
after all 136 pinned artifact checks passed. The name `compare-idle`
refers to the requested startup gate. The trace shows 65 overlapping
busy triples during the run. At 3B 225→17, Soku took 299.1 ms
[146.7–553.6] to first ID and WebLLM 474.6 ms [270.1–548.3].
These ranges overlap and the engines use different formats. Do not
use this run to rank engines or infer a change from the
[December 28 archive](evidence/compare/2026-12-28T10-49-42.634Z.json).
The earlier comparison at 7ca11c7 also remains excluded
([activity](evidence/refine/compare-activity.json.gz),
[0.5B](evidence/refine/comparison-2026-12-29T01-15-19.415Z.json.gz),
[1.5B](evidence/refine/comparison-2026-12-29T01-16-05.736Z.json.gz),
[3B](evidence/refine/comparison-2026-12-29T01-17-22.480Z.json.gz)).

wllama streams text without sampled-ID timestamps. Transformers.js
retried with q4f16 after the 1.5B q4 load failed. Invalid 1.5B
generations and the 3B ONNX float/float16 Add type error remain N/A.
Verify the contended table independently of the idle archive with

```sh
node --input-type=module <<'JS'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
import { render } from './bench/compare/report.js'
const data = JSON.parse(gunzipSync(readFileSync('docs/evidence/refine/contended.json.gz')))
const body = text => text.slice(text.indexOf('Measured Soku revision'))
assert.equal(body(render(data)), body(readFileSync('docs/benchmarks-refine.md', 'utf8')))
JS
```

The next startup timed out after 15 intervals. A
[second full comparison](evidence/refine/contended2.json.gz)
launched after 25 samples, then recorded 36 busy triples. The same
3B TTFT medians shifted to 148.2 and 229.2 ms respectively. This
illustrates why the runs stay separate. The
[third comparison](evidence/refine/contended3.json.gz) measured 146.7
and 226.1 ms with 34 busy triples. All three runs passed rendering.
Call `render` on each decompressed JSON as above. None qualified
for the idle series. The [last valid table](benchmarks.md) still
regenerates byte-for-byte. Refresh that series when a full comparison
passes the activity and thermal checks.

## Pre-merge evidence

Refs #69. The measured production revision is 71ab18d. Subsequent
changes only record evidence and update documentation.

- **AC1** — The [original suites](evidence/refine/checks.log) covered
  the candidate implementations, including [gate](evidence/refine/gate-operators.json.gz),
  [down](evidence/refine/down-operators.json.gz) and
  [biased QKV and KV-only checks](../tests/combined.js). The earlier
  combined exit timestamp includes a pause for timing. After selecting
  C, the [resource and offset tests](../tests/refine.test.js), build, all
  85 unit tests, smoke, CLI/demo, refine, wide and panels checks passed.
  The [oracle](evidence/refine/selected-oracle.json.gz) covers both
  backends including production rollback and decode.
- **AC2** — The [screen](#resident-selection) preceded
  [three qualifying matched sessions](#repeated-generation) and
  smaller controls. [Boundary repeats](#boundary-repeats-under-contention)
  ran under contention. See [all traces](#activity-thermal-status-and-raw-trials).
- **AC3** — Select only the 3B projection pair. The [unforced paths](#production-verification)
  reproduced C. Keep the FFN schedule, chunk policy, pruning, precision
  and smaller models unchanged.
- **AC4** — See the [reproduction commands](#reproduction) and
  [comparison](#browser-comparison). Recheck hosted CI on the published
  head. Earlier hosted checks cover the prior revision only.

After complete merge and Issue closure, record the deployed Pages
revision, unforced 3B selection, a long request, cancellation and a
fresh request.
