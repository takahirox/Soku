# Long prefill trials for #73

The control is the tree of `d04bc23` (#72). The GitWeave input
`a71d9a8` had the same tree. The runner reconstructs the unchanged
control with `panelPlan` for both larger models and `widePlan` for
3B. Each trial uses the same tokenizer, GGUF pins, RoPE, FP32 KV
allocations and total-token capacity as the control. The comparison
does not pool timings with #70.

## Attention operators

[Eight interleaved GPU samples per layout](groups.json) at
`f5f6d56` on M4 Max, native Dawn and Chrome 159.0.8154.113.
The [monitor](group-trace.json) excluded this entire session.
All 114 intervals exceeded 150 ms of outside GPU activity.
Thermal and performance checks were clear at both endpoints.

The table shows median milliseconds per dispatch, two dispatches per
timestamp interval, for the last 64 rows of each incident prompt.
Percentages are changes in median time relative to combined.
These synthetic Q/K/V operator timings cannot establish model speed.

| Backend | Shape | End | Combined | Pair32 | Pair64 | Group8 | Group16 | Group8 Δ | Group16 Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dawn | 7B | 3840 | 5.538 | 3.162 | 3.178 | 3.146 | 3.260 | -43.2% | -41.1% |
| Dawn | 7B | 7936 | 8.634 | 6.488 | 6.472 | 6.128 | 6.996 | -29.0% | -19.0% |
| Dawn | 14B | 3840 | 6.472 | 5.669 | 5.505 | 4.391 | 4.506 | -32.2% | -30.4% |
| Dawn | 14B | 7936 | 13.844 | 12.452 | 12.698 | 9.830 | 10.961 | -29.0% | -20.8% |
| Chrome | 7B | 3840 | 5.063 | 3.228 | 3.293 | 3.375 | 3.441 | -33.3% | -32.0% |
| Chrome | 7B | 7936 | 9.634 | 6.898 | 6.980 | 7.012 | 7.389 | -27.2% | -23.3% |
| Chrome | 14B | 3840 | 5.292 | 4.424 | 4.456 | 2.916 | 3.441 | -44.9% | -35.0% |
| Chrome | 14B | 7936 | 12.485 | 12.222 | 11.338 | 8.307 | 9.339 | -33.5% | -25.2% |

[TVM's tiled prefill](https://github.com/apache/tvm/blob/cfe3d98b48ac710d593b4dc2198a4a6fb9ce69da/python/tvm/relax/frontend/nn/llm/_prefill_kernels.py#L285-L354)
flattens prompt rows and heads within a KV group. Soku uses one
workgroup per KV head and two prompt rows. Each stripe independently
tracks its absolute causal limit and online softmax. All lanes stage
the same panel, recycling the space for V after scoring K. Odd final
rows still participate in barriers. The 8-key version stages all Q
vectors in workgroup memory and uses 112 lanes at 7B or 80 at 14B.
The 16-key version reads Q directly and doubles the lane count.
Staging all 14 queries alongside the larger panel and score arrays
would require 17,152 bytes, exceeding the 16 KiB target. Pair32/64
reuse register loads across tokens in a single head. The isolated
results motivate testing Group8 first. Group16 trailed Group8 on
all eight rows, while Pair32 remained competitive on 7B.

The largest observed absolute difference from the FP64 reference
was below 1.75e-7. Checks include extreme scores, poisoned suffixes,
inactive output rows, odd row counts and absolute positions through
8191, across all heads of both real geometries.

### Quiet operator repeat

At `45ebbd0` the [repeat](quiet-operators.json) passed all
[46 activity intervals](quiet-groups.json). The same 64-row test
gave these medians in milliseconds per dispatch.

| Backend | Shape | End | Combined | Pair32 | Pair64 | Group8 | Group16 |
|---|---|---:|---:|---:|---:|---:|---:|
| Dawn | 7B | 3840 | 3.817 | 2.130 | 2.195 | 2.195 | 2.097 |
| Dawn | 7B | 7936 | 8.847 | 5.194 | 5.226 | 4.751 | 4.391 |
| Dawn | 14B | 3840 | 4.817 | 2.884 | 2.933 | 2.621 | 2.818 |
| Dawn | 14B | 7936 | 10.469 | 5.931 | 6.062 | 5.538 | 5.833 |
| Chrome | 7B | 3840 | 3.801 | 2.130 | 2.163 | 2.212 | 2.114 |
| Chrome | 7B | 7936 | 8.552 | 4.915 | 4.981 | 4.653 | 4.375 |
| Chrome | 14B | 3840 | 4.588 | 2.867 | 2.916 | 2.589 | 2.818 |
| Chrome | 14B | 7936 | 10.486 | 5.980 | 6.111 | 5.554 | 5.833 |

Group8 led on 14B. Group16 led on 7B, prompting a full-model
repeat at both capacities with the same projections and FFN.
The [quiet 3B control](3-retry.md) at the same revision measured
the same schedule twice. Median paired variation stayed below
0.05% on both engines.

## Full-model results

The initial measured source was `4603e54`. Commit `c2a9b19` added a
continuation replay and limited-adapter tests. Commit `45ebbd0`
changed the default selector to the measured `shared8` plan.
The kernels, shapes and workload inputs are identical across
these revisions. No adapter vendor test controls the new schedule.
The follow-up [7B 4K](layout-4096.md) and [7B 8K](layout-8192.md)
measurements at `45ebbd0` used six arms. With the tuned graph held
fixed, Group16 beat Group8 and Pair32 in all twelve pairs against
each. At 7936 IDs, Group16 took 9.7–10.0% less GPU time than Group8
and 5.5–6.0% less than Pair32. The final selector uses Group16 for
seven queries and Group8 for five, both with 128-element heads.
Commit `2837ece` selects the measured `shared16` arm for seven
queries. The eight-query geometry keeps Pair32. The default for
smaller shapes remains unchanged.

The [7B](7-screen.md) and [14B](14-screen.md) 512-ID screens use
the actual layer counts, vocabularies and projections. Each arm
runs three times on each backend. Compare these rows within the
screen for the individual choices.

| Arms | Difference | Decision |
|---|---|---|
| main, chunk128, chunk256 | Same panels and combined attention, different chunk lengths | Larger chunks alone saved about 5–10% but a 256-row cancellation took up to 1.22 s at 14B. |
| main, half | Half normalized and gated intermediates | About 9–10% less GPU time with FP32 accumulation and cache. |
| half, unsplit, split | Wider down panel, then eight partitions | Both steps helped on both models. |
| split, dot, fma | Adaptive gate tails, then gate and down FMA | FMA improved both backends. Adaptive tails have little effect on exact multiples. |
| fma, fused, last | Direct half attention output and fused down/RMSNorm, then final-layer pruning | Both steps reduced time. Every final-layer K/V is still published. |
| last, ffn | Full 64-row gate and down tiles | Small improvement on the full slabs. Partial rows keep the narrow kernels. |
| ffn, square, tall, wide | QKV/output tiles with 32-row dot, 64-row FMA or 32-row FMA | 32-row FMA had the lowest median on each backend, close to tall at 14B. |
| wide, tuned, tuned256 | Same optimized kernels at 64, 128 or 256 rows | 128 captures most of the benefit. 256 doubles cancellation time and scratch space versus 128. |
| tuned, split4 | Eight versus four down partitions | Keep eight. Four was slightly slower on both backends. |

[7B short controls](7-controls.md) and [14B short controls](14-controls.md)
used 512, 1024 and 2048 input IDs plus 128 generated IDs. The
combined arm improved GPU time in every pair. Median reductions
ranged from 37.3% to 47.3%. The [7B Group16 controls](layout-controls.md)
reduced time by 46.9–48.4% against main. The initial quiet long comparisons are
[7B 4K](7-retry.md), [7B 8K](7-8192.md), [14B 4K](14-retry.md)
and [14B 8K](14-retry8.md). Across all four workloads, both
engines and all arms, all 128 output IDs matched for each model
and input. The four arms are the baseline, tuned graph alone,
Group8 alone and both together. Compare the latter two attention
schedules at the same chunk length. For example, in the
[7B 8K Chrome results](7-8192.md), final-slab attention fell from
254 to 137 ms at 64 rows. Adjacent pass boundaries limit attribution
and the estimates need not sum to the single-pass GPU time.

The first [7B 4K](7-4096.md), [14B 4K](14-4096.md) and
[14B 8K](14-8192.md) sessions are excluded due to contention.
The [initial 3B control](3.md) used two identical schedules and
still showed up to 14.5% paired variation on Chrome. No timing
from those sessions or from #70 entered selection.

## Correctness

The checks below used the initial four schedules on both backends
and the two additional Group16 schedules for 7B. All 400 decisions
matched across the short and long oracle tests.
Each schedule matched all eight short and both long teacher-forced
decisions. The table gives worst observed errors over schedules and
backends. Limits remain max absolute 3, RMS 0.5, cached and reset
RMS 0.1 and agreement for reference margins above 1. Check records
include final-position IDs and cancellation/restart results. These
sessions are correctness evidence only, including the busy 14B 8K
check.

| Model | Capacity | Short max / RMS | Long max / RMS | Cached RMS | Reset RMS |
|---|---:|---:|---:|---:|---:|
| 7B | 4096 | 0.587 / 0.121 | 0.661 / 0.104 | 0.00322 | 0.01706 |
| 7B | 8192 | 0.587 / 0.121 | 0.627 / 0.149 | 0.00322 | 0.01706 |
| 14B | 4096 | 0.615 / 0.126 | 0.716 / 0.131 | 0.00370 | 0.02205 |
| 14B | 8192 | 0.615 / 0.126 | 0.629 / 0.132 | 0.00370 | 0.02205 |

The 14B 512-ID control first diverged at generated ID 47. The
separate prefix replay re-evaluated all 558 prior IDs on CPU and
teacher-forced the 46 common generated IDs through Soku's cache.
Group8 with tuned kernels selected the oracle winner 60601. The
other arms selected 279. The oracle margin was 0.02936, and all
arms had maximum absolute error below 0.566 and RMS below 0.121.
Both backends reproduced those results. Free-running answers can
differ after a near tie.

## WebLLM

Three warm Chrome observations per capacity used the same 7B input
hashes and 128-ID budgets. The [pinned MLC files](../../../../bench/long/mlc.json)
use q4f16_1 and a different runtime. These separate sessions give
context for the Soku measurements. Weight formats and schedules differ.
The 14B comparison remains N/A because WebLLM 0.2.89 has no matching
registered Qwen2.5 library. WebLLM exposes no comparable per-slab
GPU prefill timestamps.

| Capacity | TTFT ms | Decode IDs/s | Total ms |
|---:|---:|---:|---:|
| 4096 | 8518 | 11.30 | 19758 |
| 8192 | 20455 | 6.05 | 41446 |

## Measurement method

Use [the pinned setup](../../../long-context.md#reproduction).
Run on AC with one engine and model at a time. The bounded monitor
waits up to 30 intervals for three consecutive quiet samples and
marks a busy start permanently excluded. Apply the existing thermal,
trace coverage and consecutive spike gates to each run. Inspect
isolated spikes before considering adoption.

[Plans](../../../../bench/long/plans.js) separate chunk length from
operator changes. The wide graph uses selective FP16 normalization
and SwiGLU outputs, FP32 accumulation, split-K down reduction with
the next normalization, direct half attention output, final-layer
pruning and guarded QKV/output tiles. The 7B matrices contract over
3584 and 18944 elements, the 14B matrices over 5120 and 13824.
The reduction requires whole four-element vectors per lane and
the last-row copy requires whole 256-element groups. The narrow
graph remains available on setup or resource failure.

The [runner](../../../../bench/long/tune.js) verifies the files
once per backend. Each block uses fresh uploads, a new device
and a warmed graph for every arm. The second block reverses the
order and the third rotates it. Prompt hashes come from the #70
tokenizer oracle. The screen times GPU prefill alone at 512 IDs.
The matrix uses the complete 3840 or 7936 IDs and 128 greedy
outputs. It timestamps the slab bodies in the measured request,
excluding the vocabulary pass. Separate passes replay the final
slab after restoring the prompt uniform. These stage times include
pass overhead and only describe that slab. Compare equal row counts.
GPU bytes are the model buffer requests after warmup, excluding
timer resources and driver overhead. Cancellation starts after
issuing the first slab and restart measures the 42-ID prefill to
a CPU greedy decision. Tables give medians of three trials and
the median and range of the three within-block GPU time changes.

```sh
python3 bench/tiles/quiet.py artifacts/group-trace.json --bounded bench:groups
screen=main,chunk128,chunk256,half,unsplit,split,dot,fma,fused,last,ffn,square,tall,wide,tuned,tuned256,split4
matrix=main,tuned,group8,shared8
for size in 7 14; do
  python3 bench/tiles/quiet.py artifacts/$size-screen.json --bounded bench:long -- "$size" 4096 dawn,chrome screen "$screen"
  python3 bench/tiles/quiet.py artifacts/$size-controls.json --bounded bench:long -- "$size" 4096 dawn,chrome controls "$matrix"
  for cap in 4096 8192; do
    python3 bench/tiles/quiet.py artifacts/$size-$cap-trace.json --bounded bench:long -- "$size" "$cap" dawn,chrome matrix "$matrix"
    npm run bench:long -- "$size" "$cap" dawn,chrome check "$matrix"
  done
done
python3 bench/tiles/quiet.py artifacts/3-control.json --bounded bench:long -- 3 4096 dawn,chrome screen main,current
npm run bench:long -- 14 4096 dawn,chrome prefix "$matrix" \
  docs/evidence/long/tuning/long-14-4096-dawn-2026-12-29T19-48-41.156Z.json
python3 bench/tiles/quiet.py artifacts/layout-controls-trace.json --bounded bench:long -- 7 4096 dawn,chrome controls main,shared16
for cap in 4096 8192; do
  npm run bench:long -- 7 "$cap" dawn,chrome check group16,shared16
  python3 bench/tiles/quiet.py artifacts/layout-$cap-trace.json --bounded bench:long -- 7 "$cap" dawn,chrome matrix main,tuned,group16,shared16,shared8,paired
  python3 bench/tiles/quiet.py artifacts/mlc-$cap.json --bounded bench:long -- 7 "$cap" webllm
done
```

Pass each trace and its matching timestamped Soku timing files to
`node bench/long/tuning-report.js`. The independent correctness
mode checks eight teacher-forced steps on the short prompt and
two on the long prompt against llama.cpp bb4caa754. It repeats
full-prefix CPU decoding with FP32 KV, applies the existing logit
and margin thresholds and exercises overflow, cache poisoning,
31-row tails, cancellation and restart.

## Regression checks

At `2837ece`, `npm run build`, `npm test` (109 tests),
`npm run test:smoke`, `npm run test:gpu` and `node tests/large.js`
passed. Bundled local Chrome and CLI requests agreed on all 16
generated IDs, including browser cancellation and restart.
The [3B](entry-3b-local.json), [7B](entry-7b-local.json) and
[14B](entry-14b-local.json) records show the selected plans and
allocations. Unit tests also check shared FP32 cache bindings
and fallback on insufficient workgroup storage or missing FP16.

At `45ebbd0`, `npm run test:real`, `npm run test:prefill`,
`npm run test:scaling` and `npm run test:wide` passed on the smaller
models. The subsequent selector change only affects seven-query
groups. The documentation and evidence commit adds no runtime changes.

## Raw records

Each row links to the activity trace and the records from the same
session. Select the matching files when regenerating a timing table.
The 3B main/current pair is an identical-plan control. Both operator
sessions are linked above. Check and prefix rows verify correctness
only. The MLC rows use Chrome.

| Session | Monitor | Records |
|---|---|---|
| 14-4096 | [trace](14-4096-trace.json) | [chrome](long-14-4096-chrome-2026-12-29T15-41-24.397Z.json) · [dawn](long-14-4096-dawn-2026-12-29T15-29-22.408Z.json) |
| 14-8192 | [trace](14-8192-trace.json) | [chrome](long-14-8192-chrome-2026-12-29T16-30-59.788Z.json) · [dawn](long-14-8192-dawn-2026-12-29T16-12-18.300Z.json) |
| 14-check4 | [trace](14-check4-trace.json) | [chrome](long-14-4096-chrome-2026-12-29T20-20-11.880Z.json) · [dawn](long-14-4096-dawn-2026-12-29T20-16-00.253Z.json) |
| 14-check8 | [trace](14-check8-trace.json) | [chrome](long-14-8192-chrome-2026-12-29T18-47-02.284Z.json) · [dawn](long-14-8192-dawn-2026-12-29T18-37-51.825Z.json) |
| 14-controls | [trace](14-controls-trace.json) | [chrome](long-14-4096-chrome-2026-12-29T19-57-46.164Z.json) · [dawn](long-14-4096-dawn-2026-12-29T19-48-41.156Z.json) |
| 14-retry | [trace](14-retry-trace.json) | [chrome](long-14-4096-chrome-2026-12-29T17-07-51.582Z.json) · [dawn](long-14-4096-dawn-2026-12-29T16-59-21.916Z.json) |
| 14-retry8 | [trace](14-retry8-trace.json) | [chrome](long-14-8192-chrome-2026-12-29T17-35-17.425Z.json) · [dawn](long-14-8192-dawn-2026-12-29T17-18-11.198Z.json) |
| 14-screen | [trace](14-screen-trace.json) | [chrome](long-14-4096-chrome-2026-12-29T19-38-18.596Z.json) · [dawn](long-14-4096-dawn-2026-12-29T19-29-29.752Z.json) |
| 3-control | [trace](3-control.json) | [chrome](long-3-4096-chrome-2026-12-29T15-05-41.359Z.json) · [dawn](long-3-4096-dawn-2026-12-29T15-05-08.910Z.json) |
| 3-retry | [trace](3-retry-trace.json) | [chrome](long-3-4096-chrome-2026-12-29T20-32-19.625Z.json) · [dawn](long-3-4096-dawn-2026-12-29T20-32-04.727Z.json) |
| 7-4096 | [trace](7-4096-trace.json) | [chrome](long-7-4096-chrome-2026-12-29T15-19-37.528Z.json) · [dawn](long-7-4096-dawn-2026-12-29T15-12-04.253Z.json) |
| 7-8192 | [trace](7-8192-trace.json) | [chrome](long-7-8192-chrome-2026-12-29T16-02-13.888Z.json) · [dawn](long-7-8192-dawn-2026-12-29T15-52-38.043Z.json) |
| 7-check4 | [trace](7-check4-trace.json) | [chrome](long-7-4096-chrome-2026-12-29T19-26-28.817Z.json) · [dawn](long-7-4096-dawn-2026-12-29T19-24-29.154Z.json) |
| 7-check8 | [trace](7-check8-trace.json) | [chrome](long-7-8192-chrome-2026-12-29T18-08-11.177Z.json) · [dawn](long-7-8192-dawn-2026-12-29T18-03-54.588Z.json) |
| 7-controls | [trace](7-controls-trace.json) | [chrome](long-7-4096-chrome-2026-12-29T19-15-39.063Z.json) · [dawn](long-7-4096-dawn-2026-12-29T19-11-00.524Z.json) |
| 7-retry | [trace](7-retry-trace.json) | [chrome](long-7-4096-chrome-2026-12-29T16-54-01.898Z.json) · [dawn](long-7-4096-dawn-2026-12-29T16-49-48.483Z.json) |
| 7-screen | [trace](7-screen-trace.json) | [chrome](long-7-4096-chrome-2026-12-29T19-05-44.666Z.json) · [dawn](long-7-4096-dawn-2026-12-29T19-01-23.830Z.json) |
| layout-4096 | [trace](layout-4096-trace.json) | [chrome](long-7-4096-chrome-2026-12-29T20-48-20.582Z.json) · [dawn](long-7-4096-dawn-2026-12-29T20-42-21.407Z.json) |
| layout-8192 | [trace](layout-8192-trace.json) | [chrome](long-7-8192-chrome-2026-12-29T21-07-09.061Z.json) · [dawn](long-7-8192-dawn-2026-12-29T20-55-19.607Z.json) |
| layout-check-4096 | [trace](layout-check-4096-trace.json) | [chrome](long-7-4096-chrome-2026-12-29T21-24-11.941Z.json) · [dawn](long-7-4096-dawn-2026-12-29T21-23-12.981Z.json) |
| layout-check-8192 | [trace](layout-check-8192-trace.json) | [chrome](long-7-8192-chrome-2026-12-29T21-37-49.483Z.json) · [dawn](long-7-8192-dawn-2026-12-29T21-35-56.509Z.json) |
| layout-controls | [trace](layout-controls-trace.json) | [chrome](long-7-4096-chrome-2026-12-29T21-43-02.703Z.json) · [dawn](long-7-4096-dawn-2026-12-29T21-40-43.572Z.json) |
| mlc-4096 | [trace](mlc-4096-trace.json) | [webllm](long-7-4096-webllm-2026-12-29T18-57-32.934Z.json) |
| mlc-8192 | [trace](mlc-8192-trace.json) | [webllm](long-7-8192-webllm-2026-12-29T18-58-56.692Z.json) |
| prefix | [trace](prefix-trace.json) | [chrome](long-14-4096-chrome-2026-12-29T20-27-25.791Z.json) · [dawn](long-14-4096-dawn-2026-12-29T20-26-36.360Z.json) |
