# Shared FFN panels and final-layer prefill

## What changes

The [Q4 loader](../src/q4.js) assigns each cooperative loader a group of
four adjacent channels and one word within the K panel. It expands both
nibbles of four words using the original FP16 scales. It publishes eight
whole vec4h values at K offsets 0–3 and 16–19 within that block and word.
The consumer reads four oriented vectors per K step and widens each for
FP32 FMA in the original order. The serialized layout, global packing,
partition boundaries, number of vector stores and two barriers stay fixed.
More live terms per loader and fewer participating loaders (32 of 64 for
gate, 64 of 64 for down) may offset the saved register transposes.
The padded variant adds one vec4h per K and matrix to vary the stride.
This changes full-tile storage from 6144 to 6656 bytes in both operators.
Timings cannot identify bank conflicts, register occupancy or cache hits.

The [prefill graph](../src/qwen.js) uses the preceding fused reduction to
normalize **every** row entering the final layer. Offsetting the QKV grid
past the Q channels retains the same K/V projection, biases and cache
addresses. Separate [rotation kernels](../src/kernels.js) write the entire
live slab at its original absolute start. Nonfinal slabs end here. On the
last slab a dispatch copies just the last normalized input and residual
to row zero. A one-row projection computes Q. A second eight-byte uniform
supplies one live row at the absolute final position for Q rotation,
attention and the guarded suffix. Causal attention thus sees the complete
prefix, including the final K/V. The suffix reuses the selected output,
adaptive gate, split down and prediction kernels. These still round up
tiles, with only one live row. Prediction copies row zero. There is no
extra submission, readback or CPU fence.

This optimization is for last-logit batch prefill only. Serial execution
and cached decode use the full graph with the same cache. Unsupported
plans keep the original fallback ladder. A healthy optional setup failure
discards the entire pair of graphs and retries without the candidates at
the same capacity before trying smaller slabs. Device loss propagates.

## Evaluation protocol

Follow the [reference setup](scaling.md#run-the-checks), including the
oracle build, and [slab protocol](slabs.md#protocol-fixed-before-screening).
Use pinned models, a quiet GPU and AC power. Check thermal warnings and
repeat runs with three consecutive outside-GPU intervals above 150 ms.
Keep paired runs intact. Compare to P minus A within each session and
backend. Check TTFT and prefill GPU time together, total time, decode,
short inputs, setup, allocations and cancellation before selection.
The [browser comparison](benchmarks.md) only supplies context.

The [resident screen](../bench/tiles/slabs.js) uses the last FFN after
real 3B prefill at capacity 256. Twelve warmed paired rotations at each
length time eight repeats per timestamp, including reduction, residual
and next normalization in down. Check exact live gate and residual
agreement. Only unpadded down advances to generation. Gate varies across
lengths and backends and padding offers no consistent advantage.

| 128 rows, median GPU ms | Selected | K-major | Padded |
| --- | ---: | ---: | ---: |
| Chrome gate | 1.106 | 1.098 | 1.114 |
| Dawn gate | 1.110 | 1.114 | 1.106 |
| Chrome down | 0.664 | 0.647 | 0.664 |
| Dawn down | 0.664 | 0.655 | 0.664 |

A and P are independent unforced loads. B changes down only, C prunes
only and D combines them. All 3B trials use 128-token chunks, the same
precision and Q6_K head. Rotate and reverse for ten paired rounds per
fresh process after first use and warmups. Measure GPU prefill separately
without prediction. Cancel just after submitting slab one of 480, drain
and immediately restart with 42 IDs. The edge sweep uses one rotation
per arm. Smaller sizes use two independent default loads.

## Paired evidence

Each cell shows the median within-round change in ms at 225 / 480 IDs.
Negative favors the arm. The last column comes from timestamp replays
of C. The [raw records](evidence/panels) include distributions, schedules,
effective plans, dispatch grids, counters, first use and reset trials.

| Session | P TTFT | B TTFT | C TTFT | D TTFT | C GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chrome 1 | +2.46 / +0.36 | −1.51 / −0.82 | −3.82 / −7.98 | −2.27 / −10.46 | −3.18 / −8.75 |
| Chrome 2 | +0.07 / −0.08 | −0.66 / −1.45 | −2.00 / −8.43 | −2.22 / −10.45 | −5.67 / −18.74 |
| Chrome 3 | +0.80 / +0.62 | +1.93 / −2.15 | −2.51 / −7.21 | +2.14 / −10.60 | −1.67 / −13.21 |
| Dawn 1 | +0.86 / +4.53 | −0.30 / +4.33 | −10.44 / +2.41 | −4.43 / −7.59 | −4.65 / −13.83 |
| Dawn 2 | −0.02 / −7.79 | −1.73 / −19.58 | −5.41 / −7.96 | −8.03 / −14.73 | −6.36 / −11.50 |
| Dawn 3 | −1.56 / +5.53 | +3.09 / +0.81 | −2.35 / −6.11 | −4.01 / −11.33 | −1.02 / −13.40 |

C saves GPU time in all twelve comparisons. Its paired 480-ID total
time changes by −7.9, −8.5, −7.6 ms in Chrome and +8.6, −7.4, −6.5 ms
in Dawn. At 225 the total changes span −8.6 to +2.3 ms. The decode
graph is identical and the paired decode changes span −2.1 to +3.2 ms
on these workloads. Cancellation drains 1.9–5.0 ms faster and restart
TTFT falls by 0.08–0.76 ms. C requests 2,045,583,048 bytes after greedy
setup, eight more than A. B keeps the allocation unchanged. B's small
isolated win is unreliable in generation. D is promising at 480 but its
incremental GPU benefit over C varies in sign and its Chrome 225 result
reverses in session three. Keep both panel options experimental.

At 225 / 480 IDs the prefill dispatch count falls from 632 / 1184 to
628 / 1169 with two / four submissions unchanged. At 42 it rises from
338 to 340 in one submission. At 42 → 17 the C minus A paired TTFT
medians range from −1.48 to +0.93 ms. At 42 → 49 Chrome sessions two
and three show paired increases of 15.85 and 12.44 ms despite much
smaller differences of marginal medians. Keep those trials and repeat
with a different rotation and fewer resident models to check the risk.

Setup and first use have a fixed load order. A includes cold costs.
Across the three sessions C took 2.11–2.35 s to ready in Chrome and
1.62–1.76 s in Dawn, compared with 2.14–2.28 and 1.76–1.85 s for P.
Chrome setup for C reached 263 ms on first use against 134 for P,
then 137–142 ms against 137–139. First 225-ID TTFT for C was 174–179 ms
in Chrome and 179–185 ms in Dawn. The new pipelines can cost compilation
time. No steady loading or first-prediction penalty was apparent.

## Correctness

The [operator checks](../tests/gate.js) use signed dyadic inputs,
poisoned tails and independently decoded GGUF blocks. [Down](../tests/down.js)
fingerprints each K block and checks the reduction and residual.
[Rotation and epilogue](../tests/epilogue.js) check both split kernels
against joint rotation, an independent CPU RoPE/cache calculation and
causal attention through position 511.

The [selection suite](evidence/panels/selection-scaling-3.json.gz) at
638d921 compared A, B, C, D and a gate-only arm on both backends.
All 72 matched vocabulary vectors per arm were identical. All 19
live-prefix cache digests matched, covering every key and value in
all 36 layers, including one ID, 64/128 boundaries, 225, 480, 511 and
a prefill-only 512. The 511 case can still evaluate one cached step.
The [scaling test](../tests/scaling.js) also checks a changed suffix,
custom chunks, cancellation after submission, immediate restart and
rollback after a failed final binding. It compares counting and extra
prompts against llama.cpp and boundary cases against the FP32 graph.
Maximum mixed RMS and absolute differences were 0.0188 and 0.0916.
There were no greedy disagreements. The maximum FP32 difference against
expanded llama.cpp was 0.000332. Retain the [documented direct GGUF
exceptions](scaling.md#correctness-criteria).

### Independent final-layer cache check

Rebuild [the CPU oracle](scaling.md#run-the-checks) from d732250 and run
`npm run test:panels`. The [recorded run](evidence/panels/cache-scaling-3.json.gz)
uses the same inference sources as aa878ca. With the expanded FP32
weights, llama.cpp bb4caa754 evaluates the 512 boundary IDs in one causal
batch. Its final-layer keys after RoPE and values after bias supply the
reference for every prefix. Before decode, compare all 256 components
of each live key and value, including preceding slabs. Apply the
[mixed bounds](mixed.md#acceptance-fixed-before-screening) separately
to each row (RMS ≤ 0.1, maximum absolute error ≤ 0.5).

Chrome WebGPU and native Dawn both passed 110 comparisons each across
five arms, 19 lengths and three additional 511-ID runs with chunks of
33, 64 and 65. Worst row RMS and absolute errors were 0.00418 and
0.01139 for keys, 0.00610 and 0.01986 for values on both backends.
All 22 full-cache digests matched across arms on each backend. The 19
original cases also matched the [production archive](evidence/panels/production-scaling-3.json.gz)
in every arm.

## Decision and verification

**Adopt C alone for optimized 3B last-logit prefill**. Keep the existing
128-token policy. The strongest evidence is the repeatable saving on
long prompts, including 480-ID total time, with unchanged precision and
essentially constant allocation. The smaller 225-ID effect is easy to
obscure with host timing noise. Neither smaller model changes.

At c40b081 the [built entry points](evidence/panels/slabs-entry.json.gz)
used the unforced pruned path. In the production comparison A and P are
independent frozen unpruned 128-row controls, C is unforced. Use twelve
paired rounds. Exclude the initial verify session due to three consecutive
outside-GPU samples of 175.91, 183.95 and 150.64 ms. Keep its raw records.
The [Chrome repeat](evidence/panels/repeat-slabs-production-3-chrome.json.gz)
and [Dawn repeat](evidence/panels/repeat-slabs-production-3-dawn.json.gz)
qualified. No thermal warning was recorded. Report paired median changes
in ms, computed before taking medians across rounds.

| Backend | IDs | C median TTFT | P−A TTFT | C−A TTFT | Wins | C−A GPU | C−A total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | 225 | 166.80 | −6.20 | −4.12 | 10/12 | −3.64 | −5.1 |
| Chrome | 480 | 351.12 | −0.37 | −9.09 | 8/12 | −8.72 | −10.1 |
| Dawn | 225 | 166.82 | −6.54 | −4.24 | 10/12 | −2.56 | −5.9 |
| Dawn | 480 | 355.84 | −5.86 | −10.07 | 9/12 | −12.39 | −20.1 |

P itself was faster at 225 in this repeat, with GPU changes of +0.29
and +0.07 ms. Avoid attributing the large differences between marginal
medians to pruning. At 42 → 17 and 42 → 49, C minus A paired TTFT was
−0.79 and −0.82 ms in Chrome, −0.47 and −0.37 in Dawn. Extended total
time changed by −1.24 and +1.52 ms. Drain improved in every pair, with
median savings of 2.17 and 2.70 ms. Restart improved by 0.60 and 0.47 ms.

The [boundary trials](evidence/panels/boundary-slabs-edges-3-chrome.json.gz)
include 33, 63–65, 127–129, 224, 255–257 and 511 IDs, with matching
[Dawn outputs](evidence/panels/boundary-slabs-edges-3-dawn.json.gz).
Expect variation at tile transitions. At 129 the five Chrome pairs gave
+2.87 ms for C. The 511-ID case saved 16.26 ms. The two unforced 0.5B
loads differed by at most 0.2 ms in marginal median TTFT on either
backend. At 1.5B the maximum difference was 0.36 ms. All keep 64 rows.

## Reproduction

Start with the [reference build and models](scaling.md#run-the-checks).
Use clean checkouts. For the exact experiments use 1de58c2 for the screen,
2d0ff10 for s1, 638d921 for s2, s3, boundary, small, medium and selection
correctness. The latter two revisions share identical inference sources.
Use c40b081 for production. Later checkouts explicitly freeze the earlier
128-row controls. Timings use the [quiet runner](../bench/tiles/quiet.py).
Record thermal status before and after each run. The screen and s1
overlapped comparison asset downloads. Neither overlapped GPU benchmarks.
During timed work s3, boundary and repeat saw isolated outside activity
up to 258, 230 and 279 ms respectively. No three consecutive intervals
exceeded the limit. Keep all observations.

```sh
run_trial() {
  tag=$1
  shift
  python3 bench/tiles/quiet.py "artifacts/$tag-activity.json" bench:slabs -- --panels --tag "$tag" "$@"
  pmset -g therm
}
run_trial panel --mode screen
for tag in s1 s2 s3; do run_trial "$tag" --mode final; done
run_trial boundary --mode edges
run_trial small --mode final --model 0.5
run_trial medium --mode final --model 1.5
run_trial verify --mode production
run_trial repeat --mode production
node bench/tiles/head-report.js docs/evidence/panels/*-slabs-*.json.gz
```

The raw JSON is compressed with gzip -nc. The report prints ranges,
medians, paired changes and wins. In an explicit prefill plan set
`down.panel` or `gate.panel` to `major` or `padded` with FMA enabled.
Omit both for the selected register transpose. Set `prune: false` on
the 3B default plan to restore all final rows. See the [trial builder](../bench/tiles/slabs.js).

## Validation on c40b081

The following checks passed locally on the production sources, including
the [unforced C suite](evidence/panels/production-scaling-3.json.gz),
[gate](evidence/panels/gate-operators.json.gz), [down](evidence/panels/down-operators.json.gz)
and [epilogue](evidence/panels/epilogue-operators.json.gz). Use the pinned
Node and npm versions, build the oracle and verify all four checkpoints
first. The [check log](evidence/panels/checks.log) records exit codes and
UTC times. Hosted CI still requires a pushed head.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run test:smoke
node tests/epilogue-gpu.js
node tests/slabs.js
for suite in panels gpu real prefill scaling mixed combined attention precision reuse down gate subgroups epilogue slabs; do
  npm run "test:$suite" || exit 1
done
npm run test:head -- 16 192 1 3
npm run test:head -- 8 192 1 1.5
```

## Browser comparison

The [Series 3 report](benchmarks.md) on c40b081 passed the established
[validation workflow](comparing.md). At 225 → 17 the 3B medians were
166.6 ms TTFT and 371.1 ms total for Soku, 178.6 and 434.8 for WebLLM.
The [previous archive](evidence/compare/2026-12-27T07-43-00.402Z.json)
remains available. Checkpoints and quantization differ across engines.
Transformers.js 1.5B failed q4 allocation and produced invalid q4f16
generations. The 3B graph failed type checking. Retain N/A in both cases.

Treat this cross-engine result as context only. The
[activity trace](evidence/panels/compare-activity.json.gz) shows three
outside-GPU intervals above 150 ms around 02:00:04–08 UTC during the
3B run. This would exclude it from the stricter matched study. The
[additional repeat](evidence/panels/cross-activity.json.gz) never
started. Only seven of 301 startup intervals were quiet and no three
were consecutive. Retry on an idle reference Mac after three consecutive
two-second samples at or below 150 ms and with no thermal warning.
Neither comparison supplied evidence for adoption.

```sh
npm ci --ignore-scripts --prefix bench/compare
python3 bench/tiles/quiet.py artifacts/compare-activity.json bench:compare -- --model all
npm run bench:report -- artifacts/comparison-2026-12-28T01-57-49.283Z.json artifacts/comparison-2026-12-28T01-58-36.400Z.json artifacts/comparison-2026-12-28T01-59-52.546Z.json
npm run bench:report -- docs/evidence/compare/2026-12-28T01-59-52.546Z.json
```

For a new run pass its three printed filenames. For #65, AC1 is
covered by [validation](#validation-on-c40b081) and [correctness](#correctness),
AC2 by the [paired trials](#paired-evidence), AC3 by the
[production decision](#decision-and-verification) and AC4 by the
[reproduction commands](#reproduction), archives and comparison.
Keep the issue open until hosted CI passes and evidence is linked for
the reviewed head. After merge and issue closure, record the deployed
Pages revision, unforced 3B long prompt, cancellation and fresh request.
