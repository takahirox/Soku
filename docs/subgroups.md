# WebGPU subgroups for 3B prefill

[Issue #55](https://github.com/takahirox/Soku/issues/55) uses the graph
after [#51](gate.md) as A. It includes combined FP32 attention, direct
half stores, adaptive fused gate/up with FP32 FMA, eight-way split-K down
with FP32 FMA, and the 64-ID slab boundary. Serial decode, Q6_K output,
quantization and the KV cache stay fixed.

## Design

The [device request](../src/gpu.js) checks the advertised feature. A
rejected optional request retries on a fresh adapter with the same f16
preference. The [batch builder](../src/qwen.js) checks the device and
retains the shape, binding and scratch checks for the control graph.
Subgroup shaders require the WGSL subgroup ID built-ins. A compilation,
allocation or binding failure rolls back the whole optional graph before
any submission and retries A. A lost device still raises an error.

The [WGSL subgroup rules](https://www.w3.org/TR/WGSL/#subgroups) permit
partially populated subgroups and leave their mapping to local indices
unspecified. All collectives here execute in uniform control flow.

* [RMSNorm](../src/subgroups.js) keeps the 64 local input stripes.
  One elected invocation per subgroup publishes the FP32 sum under its
  subgroup ID. All lanes read the live partials after a single barrier.
  Space for 64 partials covers even one invocation per subgroup.
* [Attention](../src/attention.js) uses one workgroup per live query
  and query head. The adapter minimum chooses a 16- or 32-invocation
  tile. Below 16 the graph falls back. Each invocation scores one key
  and owns two or one vec4 outputs respectively. Subgroup max updates
  the running peak. Rescale both previous total and output, add the
  subgroup sum of the live exponentials, and shuffle each live weight
  across output columns. A masked key contributes zero. The loop ends
  at the absolute causal position. For a split workgroup each invocation
  instead traverses one key at a time with identical scores and local
  output indexing. No shuffle runs in that case.
* [Projections](../src/q4.js) keep staged Q4 weights. For full subgroups
  the logical lane is subgroup ID times subgroup size plus subgroup
  invocation ID. Four or eight channel lanes share one token. Each owns
  one consecutive half vector at a time and shuffles it within that
  stripe in K order. Masks guard loads, arithmetic and stores separately
  from shuffles. Incomplete or too-small subgroups use local indexing
  and direct loads. Half conversion, FP32 dot or FMA, biases, add/write
  modes, gate nonlinearity and the split-down epilogue stay in place.

Static workgroup costs below exclude registers, cache effects and device
implementation overhead. They are source counts, not measured traffic.
A panel is 16 keys in combined attention, or one K tile in a projection.

| Operator | A scratch bytes | Candidate bytes | A barriers | Candidate barriers |
| --- | ---: | ---: | --- | --- |
| RMS per row | 256 | 256 | 7 | 1 |
| Attention, 128 components | 8704 | 0 | 4 per panel except 3 on the last | 0 |
| Gate 8/16/32 × 32 × 32 | 4608/5120/6144 | 4096 | 2 per panel | 2 per panel |
| Down 16 × 32 × 64 | 6144 | 4096 | 2 per panel | 2 per panel |
| QKV and output 16 × 16 × 64 | 4096 | 2048 | 2 per panel | 2 per panel |

The projection microtile has four channels and 1/2/4 rows for gate,
two for down and one for QKV or output. A second down geometry tests
four rows per invocation. Eight partitions collectively cover all 172
depth-64 panels. The 4 MiB FP32 down scratch allocation stays shared
across layers and slabs.

## Reproduction

Use the [reference Mac and pinned toolchain](scaling.md), installed
llama.cpp, hardware Chrome and native Dawn. Commit sources first. Run
serially with other GPU workloads idle. Each JSON includes the measured
revision. Use a distinct tag and activity log when repeating a trial.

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
npm run test:subgroups
python3 bench/tiles/quiet.py artifacts/screen-activity.json bench:subgroups -- --mode screen
python3 bench/tiles/quiet.py artifacts/isolate-activity.json bench:subgroups -- --mode isolate --model 3
python3 bench/tiles/quiet.py artifacts/final-activity.json bench:subgroups -- --mode final --model 3
python3 bench/tiles/quiet.py artifacts/production-activity.json bench:subgroups -- --mode production
node bench/tiles/reuse-report.js artifacts/*-subgroups-{isolate,final,production}-*.json
npm ci --ignore-scripts --prefix bench/compare
python3 bench/tiles/quiet.py artifacts/compare-activity.json bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
npm run bench:report -- "$(find docs/evidence/compare -name '*.json' | sort | tail -1)"
```

The [resident screen](../bench/tiles/subgroups.js) uses checkpoint
weights and activations retained after prefilling prefixes of the
480-ID fixture. Each timestamp pair covers 16 complete operators
(512 for RMS), with fresh destinations cleared outside the pass.
Results include warmup output checks, 12 rotated and reversed rounds,
individual GPU times in ms per operator and wins against A.
[Generation trials](../bench/tiles/workload.js) measure wall time
without timestamps, then replay the prefill passes for GPU timing.
Separate first use, warmup, cancellation after submission one and
immediate reset from steady state. The [paired report](../bench/tiles/reuse-report.js)
checks order, IDs and summaries. A win means a shorter time in the same
round. Inspect both runtimes and repeats before selecting any path.

## Local validation at 5469d8a

The [operator records](evidence/subgroups/subgroups-operators.json)
show hardware Metal on Apple M4 Max, Chrome 159.0.8154.113 and Dawn
(webgpu 0.6.2). Both advertised and enabled subgroups, with minimum and
maximum 32. A shader probe found 16 active invocations in the 16-lane
test, 32 in the 32-lane test, 32 + 15 in the 47-lane test and 32 + 32
in the 64-lane test. Other sizes and permuted mappings are covered by
[CPU tests](../tests/subgroups.test.js) only. The independent RMS
reference had maximum scaled error 0.000321 or less. The attention tests
check distinct heads, poisoned future slots, extreme scores, partial
panels and offsets through 511. Both original GGUF and split weights
passed the signed-scale, tail, coverage and store checks.

The [full-model record](evidence/subgroups/subgroups-scaling-3.json)
uses the [fixed mixed criteria](mixed.md#acceptance-fixed-before-screening).
Each runtime checked 16 counting decisions, 19 other oracle decisions and
seven boundaries with a cached step each, for 49 per arm. All greedy IDs
matched, as did the five free continuations. A and C produced identical
logits with worst RMS 0.005313 and absolute error 0.032836 or less.
B and D stayed below 0.007069 and 0.033191 respectively. These comparisons
use expanded llama.cpp for ordinary prompts and the FP32 panel graph for
boundaries. Prefix invariance, cancellation and reset passed. Masking
subgroups and injecting an optional pipeline failure each recovered A's
exact first prediction, plan and 2,038,536,456 bytes before greedy setup.
Masking both optional features restored FP32. See the
[regression summary](evidence/subgroups/validation.json) for the other
suites and [FP32 criteria](scaling.md#correctness-criteria).

## Resident GPU results

[Chrome](evidence/subgroups/run-subgroups-screen-3-chrome.json) and
[Dawn](evidence/subgroups/run-subgroups-screen-3-dawn.json) recorded
these medians in microseconds. The [activity log](evidence/subgroups/screen-activity.json)
includes the wait for quiet intervals. Each pair gives A then candidate
for the specified final slab.

| Operator | Chrome 225 (33 rows) | Dawn 225 | Chrome 480 (32 rows) | Dawn 480 |
| --- | ---: | ---: | ---: | ---: |
| RMS | 10.24 / 9.66 | 10.11 / 9.60 | 10.11 / 9.60 | 9.98 / 9.47 |
| Attention, 32 lanes | 92.16 / 57.34 | 90.11 / 57.34 | 192.51 / 114.69 | 192.51 / 114.69 |
| Gate/up | 430.08 / 643.07 | 438.27 / 643.07 | 319.49 / 483.33 | 321.54 / 483.33 |
| Down | 262.14 / 552.96 | 262.14 / 552.96 | 192.51 / 376.83 | 192.51 / 376.83 |
| QKV | 110.59 / 167.94 | 110.59 / 167.94 | 69.63 / 110.59 | 69.63 / 106.50 |
| Output | 108.54 / 184.32 | 122.88 / 219.14 | 67.58 / 102.40 | 65.54 / 102.40 |

Attention won 12/12 pairs at each length and runtime. It eliminates the
panel barriers and shared score traversal, at the cost of loading KV
separately for each query. The 16-lane option was slower than 32.
The projection variants still synchronize on staged weights and add
shuffles and live registers to the inner loop. Even doubling the down
microtile lost to A on all four slab sizes. These are plausible sources
of the differences. The timestamps cannot attribute cost to individual
instructions, occupancy or memory traffic.

## Paired generation

In the isolation rounds R changes RMS only, T attention only, and B
both. The factorial rounds use A (unforced production), B, C (all four
projection operators) and D (B + C). C is a diagnostic arm to quantify
the cost of panel exchange. None of its components passed the resident
screen. Each round rotates the starting arm and every other cycle
reverses order. Each cell below reports median TTFT in ms and paired
wins out of eight. A is the control in that same row.

| Isolation, 225 / 480 IDs | A | R | T | B |
| --- | --- | --- | --- | --- |
| [Chrome](evidence/subgroups/run-subgroups-isolate-3-chrome.json) | 219.20 / 496.99 | 227.40 (4) / 494.34 (4) | 218.18 (5) / 468.04 (6) | 215.27 (7) / 478.10 (7) |
| [Chrome repeat](evidence/subgroups/repeat-subgroups-isolate-3-chrome.json) | 236.46 / 498.25 | 239.09 (4) / 491.09 (3) | 241.75 (5) / 470.98 (6) | 236.00 (4) / 480.32 (5) |
| [Dawn](evidence/subgroups/run-subgroups-isolate-3-dawn.json) | 266.98 / 531.98 | 280.13 (3) / 526.47 (4) | 263.52 (5) / 556.20 (3) | 253.92 (5) / 522.50 (6) |
| [Dawn repeat](evidence/subgroups/repeat-subgroups-isolate-3-dawn.json) | 236.77 / 505.56 | 230.59 (6) / 505.74 (4) | 231.73 (4) / 481.87 (6) | 247.17 (5) / 481.68 (6) |

The [first](evidence/subgroups/run-isolate-activity.json) and
[second](evidence/subgroups/repeat-isolate-activity.json) isolation
runs stayed within the 150 ms background GPU time screen while active.
The repeat log includes a long wait for other GPU work to finish.
For the factorial comparison keep the [initial](evidence/subgroups/run-final-activity.json)
and [contended](evidence/subgroups/repeat-final-activity.json) attempts
in the [archive](evidence/subgroups/) but exclude them from selection.
The initial run had three runner-active samples over 150 ms and
the repeat reached 1935 ms. The [quiet rerun](evidence/subgroups/quiet-final-activity.json)
peaked at 115.83 ms during the run. Counters sampled about every two
seconds can miss short-lived clients.

| Quiet run | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| [Chrome](evidence/subgroups/quiet-subgroups-final-3-chrome.json) 225 | 223.61 | 224.92 (6) | 361.09 (0) | 357.83 (0) |
| Chrome 480 | 467.67 | 447.32 (7) | 750.62 (0) | 743.45 (0) |
| [Dawn](evidence/subgroups/quiet-subgroups-final-3-dawn.json) 225 | 224.42 | 233.51 (3) | 356.70 (0) | 367.89 (0) |
| Dawn 480 | 469.05 | 466.61 (5) | 750.40 (0) | 791.32 (0) |

The following A → B medians separate host prefill, timestamped GPU body,
decode rate and total generation. Each raw summary includes the individual
range, median paired difference and wins. Medians of differences can
disagree with differences of medians.

| Runtime and input | Prefill ms | GPU ms | Decode IDs/s | Total ms |
| --- | --- | --- | --- | --- |
| Chrome 225 | 222.63 → 224.16 | 216.66 → 211.88 | 63.49 → 63.64 | 476.43 → 475.07 |
| Chrome 480 | 466.31 → 446.22 | 458.62 → 448.92 | 51.05 → 50.98 | 781.46 → 763.26 |
| Dawn 225 | 223.77 → 233.09 | 212.89 → 211.19 | 61.87 → 62.34 | 480.53 → 491.90 |
| Dawn 480 | 467.89 → 465.74 | 457.38 → 439.62 | 48.91 → 48.68 | 796.30 → 793.62 |

The 225 and 480 prompts took 1360 and 2640 prefill dispatches in four
and eight submissions respectively. Greedy generation used 2,038,537,664
requested buffer bytes per arm. Chrome A → B lazy batch setup took
25.37 → 31.81 ms and first TTFT 230.97 → 232.53 ms. Dawn measured
26.65 → 24.48 and 232.50 → 223.73 ms. These are single observations.
Stop medians rose from 66.48 to 71.58 ms on Chrome and 62.37 to 66.51 ms
on Dawn, though the same direction did not hold in isolation. Restart
medians stayed within 1 ms of A. Short 42 → 17 and 42 → 49 median TTFT
changed by less than 2 ms on both runtimes. At 511 IDs B won five pairs
per backend. See the same files for the 33, 63, 64, 65 and 224 controls.

**Keep A as the default.** Shuffling activation panels increased latency
substantially. The RMS gain was small at operator scale and inconsistent
in generation. Attention has a real long-context benefit, especially in
Chrome, but the isolated 480-ID result reversed on Dawn between trials.
B reduced 480-ID median prefill across the quiet runs. At 225 IDs its
advantage did not repeat across backends, and the Dawn factorial run
lost five pairs with a 6.77 ms median paired TTFT increase and a higher
median total. The observed long-prompt gains do not justify enabling this
path for all 3B slabs. Leave the candidates opt-in for further evaluation.

## Default and fallback replay

The [production replay](evidence/subgroups/run-production-activity.json)
used the frozen #51 graph A, unforced P and, on 3B, a D request with
subgroups masked (F). The wrapper records the real adapter advertisement
before masking. All three selected the same non-subgroup graph. The
maximum observed background GPU time during active samples was 88.27 ms.
The table gives 225 / 480 median TTFT in ms. The 3B trials used 12
balanced rounds, smaller models eight. Differences between identical
graphs illustrate the run variation. All continuations matched.

| Runtime | A | P | F |
| --- | --- | --- | --- |
| [3B Chrome](evidence/subgroups/run-subgroups-production-3-chrome.json) | 233.26 / 472.04 | 235.19 / 469.26 | 234.23 / 471.88 |
| [3B Dawn](evidence/subgroups/run-subgroups-production-3-dawn.json) | 237.56 / 491.68 | 239.64 / 478.67 | 239.39 / 478.43 |
| [1.5B Chrome](evidence/subgroups/run-subgroups-production-1.5-chrome.json) | 137.98 / 307.73 | 138.18 / 311.17 | — |
| [1.5B Dawn](evidence/subgroups/run-subgroups-production-1.5-dawn.json) | 142.09 / 310.09 | 143.98 / 308.15 | — |
| [0.5B Chrome](evidence/subgroups/run-subgroups-production-0.5-chrome.json) | 48.08 / 108.12 | 47.95 / 108.40 | — |
| [0.5B Dawn](evidence/subgroups/run-subgroups-production-0.5-dawn.json) | 48.87 / 111.20 | 48.42 / 111.00 | — |

## Browser refresh and acceptance record

The [first comparison](evidence/compare/2026-12-25T16-25-05.297Z.json)
and [repeat](evidence/compare/2026-12-25T16-29-58.223Z.json) use the same
source tree and Series 3 settings. Both regenerated the exact table from
their archived bytes. The [latest report](benchmarks.md) displays the
repeat. Preserve the 1.5B Transformers.js session failure and invalid
fallback generation and the 3B type error as N/A. The
[first activity trace](evidence/subgroups/compare-activity.json) and
[repeat trace](evidence/subgroups/compare-repeat-activity.json) peaked
at 123.26 and 113.26 ms of other GPU time while active.

Compared with the [prior archive](evidence/compare/2026-12-25T10-06-03.787Z.json),
225-ID Soku TTFT went from 48.4 to 51.1 and 49.0 ms at 0.5B, from
132.6 to 158.6 and 152.0 ms at 1.5B, and from 197.7 to 197.5 and
243.8 ms at 3B. Short decode rates were also lower for the two
smaller sizes on both runs. The 3B repeat itself slowed considerably
without a source change. The cause of this variation is unresolved.
The matched default replays above did not reproduce a corresponding
penalty. No subgroup kernel ran in these browser comparisons.

| Criterion | Evidence and status |
| --- | --- |
| AC1 | [Commands and exit codes](evidence/subgroups/checks.txt), [validation](evidence/subgroups/validation.json) and [operator checks](evidence/subgroups/subgroups-operators.json) passed locally. |
| AC2 | All pinned checkpoints verified. The [oracle and recovery checks](evidence/subgroups/subgroups-scaling-3.json) and existing regression commands passed. |
| AC3 | [Raw trials and activity traces](evidence/subgroups/) include all attempts. Use the quiet factorial run and both isolation runs for the decision. |
| AC4 | Retain production A. The [Chrome](evidence/subgroups/run-subgroups-production-3-chrome.json) and [Dawn](evidence/subgroups/run-subgroups-production-3-dawn.json) trials include masked fallback. |
| AC5 | Archives, sources, commands, design notes and report regeneration complete locally. Required hosted CI remains pending until the final head has a workflow run. |

The measured revision is `5469d8a6c9e306aba1424598ae337b642c826cb5`.
The follow-up commit adds only documentation and evidence. Retry hosted
verification on the submitted head and hold merge until the required
check passes. Published demo checks follow merge and closure.
