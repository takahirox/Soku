# Split-K epilogue and attention storage evaluation

## Protocol fixed before screening

Use the [reference Mac](scaling.md) with pinned weights. Run hardware
Chrome and Dawn serially, with no other benchmarks. Use the
[GPU monitor](../bench/tiles/quiet.py) before and during timing. Require
three quiet two-second startup intervals. Flag and repeat sessions with
three consecutive intervals above 150 ms of outside GPU time, overlapping
GPU benchmarks or thermal warnings. Inspect isolated spikes. Keep raw
runs including repetitions. Reject fallback, invalid clocks, incomplete
runs and mismatched benchmark IDs. No trimming. Use the existing
[FP32](scaling.md#correctness-criteria) and [mixed](mixed.md#acceptance-fixed-before-screening)
quality gates, including cached decode and review of free generations.

Replay the selected eight-way reduction plus the next RMSNorm against
64, 128 and 256 lanes. Prefer the lowest typical GPU time across both
backends and live counts. Replay RoPE, cache writes, tiled attention and
output projection together with B1 (half output), B2 (half cache) and
Both. Compare storage arms in generation before freezing C. Prefer
repeatable gains on both 225 and 480 without short or decode regressions.
If storage is inconclusive, carry the strongest plausible policy forward
for independent testing, preferring B1 on a tie to avoid new rounding.
Use A and P as independent unforced loads, B as fusion, C as storage,
D as their combination. Use ten balanced rotations per session after
warmup, three independent processes per finalist. Compare within rounds
and across sessions against A/P variation. Repeat ambiguous results.
Require practical end-to-end gains without material regressions, including
loading, stop and fresh request. Keep existing defaults if unresolved.

## Implementation

The [down epilogue](../src/down.js) dispatches one workgroup per live
row. It preserves the partial sum expression and FP32 residual. Each lane
retains eight, four or two FP32 vectors across the barrier tree. Dot
products and the tree regroup square additions compared with scalar RMS.
The shader writes the next layer's normalized FP16 input with saturation.
Layer zero still normalizes its input. Layer 35 only reduces. For 225 IDs
this removes 140 dispatches and one logical residual read per fused row
and layer. Reduced parallelism and extra live registers may offset this.

B1 writes saturated half vectors from the [tiled attention shader](../src/attention.js).
Its panel consumer predicates tail loads and stores and widens before
products. B2 clamps both rotated K and V to ±65504 before conversion.
Serial attention widens scalar loads and tiled attention widens panel
loads. Q, scores, softmax, accumulators and serial output stay FP32.
The 64-row output allocation saves 256 KiB and the full cache saves
18 MiB independently. These figures describe requested buffer sizes. We did not measure memory traffic.

Only the selected 3B schedule with tiled attention is eligible. The
[graph builder](../src/qwen.js) prepares serial and batch together at
load time, including the shared cache. A healthy failure releases the
transaction and recreates the original FP32 cache before submission.
Other attention schedules retain FP32 cache storage. The previous default
builds batch lazily. Compare load plus first use as well as the individual times.

[Resident replay](../bench/tiles/epilogue.js) snapshots penultimate-layer
inputs during an untimed real prefill. The pass timestamps exclude
snapshot and destination initialization. For each repeat use a separate
copy of the original residual and unrotated query. The current slab
overwrites its cache segment. B2 starts from the same prefix rounded
once to half. Use 32 full epilogues or 16 attention sequences per pass.

## Screening and finalist selection

On beebfb5 the 128-lane kernel tied or beat 256 at all but the 480
Chrome tail and beat 64 on both 225 tails. Freeze **128 lanes**.
Each fused geometry won 8/8 paired timings at each length and backend.
The maximum absolute difference in the updated residual was 0.0000611
or less. The FP32 sum expression is unchanged, but separate compiled
kernels do not promise identical rounding.

Median GPU microseconds per complete sequence, including the projection
in the last four columns. Length denotes the absolute end of the last slab.

| Backend | Length | Reduce + RMS | 64 | 128 | 256 | Attention A | B1 | B2 | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | 42 | 12.29 | 6.14 | 4.10 | 6.14 | 106.50 | 98.30 | 104.45 | 98.30 |
| Chrome | 64 | 14.34 | 6.14 | 6.14 | 6.14 | 147.46 | 137.22 | 147.46 | 137.22 |
| Chrome | 225 | 13.31 | 6.14 | 5.12 | 5.12 | 184.32 | 172.03 | 186.37 | 172.03 |
| Chrome | 480 | 14.34 | 6.14 | 5.12 | 4.10 | 264.19 | 262.14 | 262.14 | 258.05 |
| Dawn | 42 | 14.34 | 7.17 | 6.14 | 6.14 | 106.50 | 100.35 | 106.50 | 98.30 |
| Dawn | 64 | 14.34 | 8.19 | 6.14 | 6.14 | 151.55 | 139.26 | 147.46 | 139.26 |
| Dawn | 225 | 13.31 | 6.14 | 4.10 | 4.10 | 186.37 | 176.13 | 184.32 | 172.03 |
| Dawn | 480 | 12.29 | 6.14 | 4.10 | 4.10 | 264.19 | 262.14 | 258.05 | 258.05 |

B1 reproduced the projection residual exactly. B2 changed it by up to
0.00753. The [Chrome](evidence/epilogue/factors-epilogue-storage-3-chrome.json.gz)
and [Dawn](evidence/epilogue/factors-epilogue-storage-3-dawn.json.gz)
generation screens used ten rotations including the independent P control.
Paired median TTFT changes in ms, with wins out of ten in parentheses.

| Backend | IDs | B1 | B2 | Both | P |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chrome | 225 | −1.80 (6) | −0.41 (5) | −2.82 (8) | −2.82 (8) |
| Chrome | 480 | −3.43 (9) | −2.42 (9) | −6.26 (10) | −2.02 (6) |
| Dawn | 225 | −1.40 (5) | −0.04 (5) | −0.18 (5) | +2.61 (1) |
| Dawn | 480 | −1.97 (6) | +1.32 (3) | −2.54 (6) | +3.97 (2) |

B2 saved 3.67 and 1.77 ms of 480 decode time in Chrome and Dawn, but
cost 6.22 and 11.20 ms total at 42 → 49. Both cost 2.37 ms total on
Dawn at 225. With control swings this large there is insufficient
evidence for the extra rounding. Freeze **C = B1**, with independent
confirmation needed even for the sign of its benefit.

## Correctness

The [operator log](evidence/epilogue/epilogue-operators.json.gz) covers
21 cases per backend. Exactly representable dyadic partials check every
residual lane with an independent sum. Independent double-precision
normalization followed by finite half rounding checks the outputs at
64, 33 and one live row with shared scratch and retained inactive tails.
An initial non-dyadic fixture using sine values failed exact equality
on Dawn. The replacement makes indexing failures distinguishable from
FP32 reassociation. The real-data residual deltas above quantify the latter.
The attention checks use distinct heads, a poisoned suffix, absolute
starts 0, 17 and 507, positive and negative saturation, the cache after
rotation and independent causal softmax for both reader types.
The [graph tests](../tests/scaling.test.js) check next-layer bindings,
scratch identity, the final reduction, limits, rollback and device loss.

[Full-logit results](evidence/epilogue/epilogue-scaling-3.json.gz)
on Chrome and Dawn agree. Each of 16 arms passed 35 steps against
expanded llama.cpp FP32 (16 counting, 19 across five additional prompts).
There were no greedy disagreements on those prefixes or differences
in the five free generations. Worst per-step RMS and maximum absolute
errors follow. B1 alone matched A exactly on all 51 compared vectors.

| Arm | RMS | Max |
| --- | ---: | ---: |
| A or B1 | 0.005089 | 0.032836 |
| B2 or Both | 0.013941 | 0.073584 |
| 64 lanes with or without B1 | 0.019058 | 0.090255 |
| 128 lanes with or without B1 | 0.018793 | 0.091590 |
| 256 lanes with or without B1 | 0.005308 | 0.026289 |
| Worst fusion with half KV | 0.010830 | 0.053991 |

The half-cache arms also passed 16 serial steps (RMS ≤ 0.00809 and
maximum ≤ 0.03386). The eight boundary prefixes from 33 to 511 and
one cached step each stayed within 0.01244 RMS and 0.06695 maximum
against FP32 WebGPU. The FP32 control itself stayed within 0.000332
of expanded llama.cpp. The altered suffix, slab cancellation and fresh
prefill checks were exact. Masking shader-f16 selected FP32. Rejecting
the 35th fused binding before submission restored the control allocation,
batch plan, first prediction and next decode exactly.

After selection, the first storage repeat on f3e0b82 exceeded the
activity rule (240.69, 218.81 and 208.68 ms in consecutive intervals).
Preserve [storage2](evidence/epilogue/storage2-activity.json.gz) for
diagnosis only. [Storage3](evidence/epilogue/storage3-activity.json.gz)
waited through 43 startup samples before launch. Outside GPU activity
then peaked at 44.11 ms. Against the frozen control, B2 changed 225
and 480 TTFT by −0.71 and −0.82 ms in Chrome, +0.58 and +0.86 ms
in Dawn. The 480 decode savings repeated (1.23 and 2.26 ms), but at
42 → 49 total time rose by 0.68 and 2.35 ms. Both changed 225 total by
−2.30 and +9.88 ms respectively. Retain FP32 KV.

## Matched results

The [raw runs](evidence/epilogue/) include warmups, loads, setup,
first generation, full timing ranges, IDs, slab paths, buffer requests,
dispatch counts, stop and restart observations and timestamp replays.
Sessions s1–s3 used beebfb5 with unforced A and duplicate P. Their peak
outside GPU time per interval was 62, 57 and 140 ms rounded. No session
crossed the exclusion rule. Each table entry is the median of ten
within-round TTFT differences in ms with wins in parentheses. The last
column compares D to B to isolate the extra effect of direct output.

| Backend | Session | IDs | B − A | C − A | D − A | P − A | D − B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | s1 | 225 | −2.46 (7) | −2.22 (7) | −2.14 (7) | +1.06 (3) | −1.69 (6) |
| Chrome | s2 | 225 | −1.24 (7) | −4.17 (8) | −8.76 (9) | −2.88 (7) | −10.43 (9) |
| Chrome | s3 | 225 | −2.22 (8) | −1.18 (6) | −1.96 (8) | +2.04 (3) | −1.31 (6) |
| Dawn | s1 | 225 | −2.05 (6) | +2.34 (3) | −5.79 (7) | +0.82 (3) | −3.28 (6) |
| Dawn | s2 | 225 | −1.73 (6) | +0.05 (5) | −3.46 (8) | +0.93 (4) | −3.24 (8) |
| Dawn | s3 | 225 | −2.92 (9) | −0.62 (5) | −3.70 (9) | +1.33 (4) | −1.87 (6) |
| Chrome | s1 | 480 | −6.94 (10) | −3.82 (8) | −7.73 (10) | −0.90 (8) | −1.59 (8) |
| Chrome | s2 | 480 | −7.36 (8) | −5.35 (10) | −12.21 (10) | −2.23 (6) | −5.00 (9) |
| Chrome | s3 | 480 | −5.29 (10) | −3.15 (7) | −6.00 (10) | +0.44 (4) | −2.07 (7) |
| Dawn | s1 | 480 | −5.51 (8) | −5.83 (7) | −5.78 (8) | +4.33 (2) | −7.51 (8) |
| Dawn | s2 | 480 | −4.59 (8) | −1.60 (8) | −6.17 (8) | +1.13 (4) | −2.83 (8) |
| Dawn | s3 | 480 | −6.36 (9) | −2.16 (7) | −7.63 (10) | +0.24 (5) | −1.18 (7) |

The 225 C-only signal fluctuated around the control spread in Dawn.
With fusion, the incremental B1 benefit repeated in all six backend
sessions at both lengths. D also beat C in every session at both lengths.
Paired median body GPU time fell 1.87–4.52 ms at 225 and 5.64–13.21 ms
at 480 for D against A. D reduced total time in five of six 225 comparisons
and all six 480 comparisons. At 225 the actual prefill dispatch count fell
from 1360 to 1220, keeping four submissions. GPU requests after greedy
setup fell from 2,038,537,664 to 2,038,275,520 bytes.

At 42 → 17 the paired D total changes ranged from −2.39 to +2.75 ms.
At 42 → 49 Chrome changed by −4.33, −12.82 and −0.24 ms and Dawn by
+13.41, +12.68 and −1.65 ms. Dawn's first two results deserve a repeat
with a freshly loaded production graph. All decode shaders and the cache
are identical between D and A. The startup measurements are sensitive
to load order. In s2 Chrome D took 4019 ms to load and P 3267 ms versus
2501 ms for A, but in s1 and s3 D loaded in 2170 and 2207 ms. A is
always the first cold load. D's first generation took 193–199 ms on
both backends. Batch setup is already included in D's load time.

## Decision and production verification

Select **128-lane fusion and direct FP16 attention output** for the
3B mixed graph. Keep FP32 KV everywhere by default. Do not add a vendor
restriction. At 33, 63, 64, 65, 224 and 511 the [Chrome](evidence/epilogue/boundary-epilogue-edges-3-chrome.json.gz)
paired D TTFT changes were −0.74, −0.96, −1.06, −2.68, −4.86 and −9.62 ms.
[Dawn](evidence/epilogue/boundary-epilogue-edges-3-dawn.json.gz) gave
−0.80, −0.94, −0.93, −2.01, −4.52 and −6.11 ms. These are five rotations
per boundary. At 224 only three pairs favored D on either backend.

Production measurements used f3e0b82 (source tree
`d82095aa0223deac036500fdc7bbfba50b3f35e7`). A freezes the previous
default. P loads without a plan. Three independent sessions of eight
paired rounds loaded only two models apiece. Do not pool absolute times across these protocols.
Each row reports the paired change in ms. First-token wins are in
parentheses and the last column is total time including 48 decode steps.

| Session | Backend | 225 TTFT | 480 TTFT | 225 GPU body | 480 GPU body | 42 → 17 TTFT | 42 → 49 total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| production | Chrome | −4.32 (8) | −8.75 (8) | −3.87 | −8.36 | −0.75 | −3.26 |
| repeat | Chrome | −4.25 (8) | −7.90 (8) | −4.19 | −8.09 | −0.83 | −0.68 |
| confirm | Chrome | −5.00 (8) | −8.43 (8) | −3.87 | −8.81 | −0.89 | +1.63 |
| production | Dawn | −4.53 (7) | −7.50 (8) | −3.70 | −7.18 | −0.72 | +1.16 |
| repeat | Dawn | −3.63 (8) | −7.69 (8) | −3.51 | −6.85 | −0.83 | +3.42 |
| confirm | Dawn | −3.82 (8) | −7.34 (8) | −3.87 | −6.19 | −0.77 | +0.26 |

The GPU body won every production pair at both long lengths. Across
sessions and backends, paired median total savings ranged from 2.294 to
7.365 ms at 225 IDs and 5.794 to 8.844 ms at 480 IDs.
The larger Dawn short-decode losses did not recur. The remaining
small slowdown at 42 → 49 in Dawn is a limitation. Its paired decode
changes were +1.87, +4.18 and −0.01 ms, within the earlier identical-path
variation. There is no evidence here for a decode speedup. First-slab
stop medians were 45.0–46.1 ms on P versus 46.0–47.0 ms on A. Fresh
request TTFT medians were 38.9–39.2 versus 39.7–41.3 ms.

Dawn moved batch compilation into load, adding about 20 ms of setup but
saving 26–32 ms on first generation. Ready times ranged from 1751 to
1873 ms on P and 1827 to 1929 on A. Chrome always loaded A first and
showed higher startup variance (2419–3062 ms A, 2118–2215 ms P).
Treat these as order-sensitive diagnostics. Small-model 225 and 480
TTFT medians moved by less than 0.4 ms in the all-size production run.
None of these runs met the background exclusion rule.

## Reproduction

Use the reference environment in [scaling](scaling.md#run-the-checks)
and the following commands. Run one benchmark at a time. The screen,
storage, factorial and edges runs used beebfb5. After selection the
harness explicitly freezes those old controls. Only production P requests
the new default. Keep separate evidence files for each revision.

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
npm run test:epilogue
for suite in real prefill scaling mixed combined attention precision reuse down gate subgroups; do
  npm run "test:$suite" || exit 1
done
npm run test:head -- 16 192 1 3
npm run test:head -- 8 192 1 1.5

run_epilogue() {
  tag=$1
  mode=$2
  shift 2
  python3 bench/tiles/quiet.py "artifacts/$tag-activity.json" bench:epilogue -- --tag "$tag" --mode "$mode" "$@"
}
run_epilogue small production --model 0.5
run_epilogue medium production --model 1.5
run_epilogue screen screen
run_epilogue factors storage
for tag in s1 s2 s3; do run_epilogue "$tag" final --lanes 128 --policy B1; done
run_epilogue boundary edges --lanes 128 --policy B1
run_epilogue production production --model all
run_epilogue repeat production
run_epilogue confirm production
run_epilogue storage2 storage
run_epilogue storage3 storage
node bench/tiles/head-report.js docs/evidence/epilogue/*-epilogue-*.json.gz
npm ci --ignore-scripts --prefix bench/compare
python3 bench/tiles/quiet.py artifacts/comparison-activity.json bench:compare -- --model all
npm run bench:report -- artifacts/comparison-20*.json
```

## Browser comparison and validation

The [Series 3 table](benchmarks.md#qwen25-3b-instruct) was regenerated
from the [combined archive](evidence/compare/2026-12-26T09-18-05.853Z.json)
and verified byte for byte. The [activity log](evidence/epilogue/comparison-activity.json.gz)
peaked below 79 ms of external GPU time per interval. At 225 → 17
Soku took 181.7 ms to first ID (180.5–182.2) and 386.3 ms total.
WebLLM took 178.2 ms to first ID and 433.2 ms total. The comparison
retains different model formats and engine protocols. It does not
isolate the kernel changes. Transformers.js on 1.5B failed Q4 allocation
and the fallback generated invalid output. The 3B ONNX graph had
incompatible Add operand types. Keep the report's exclusions and prior
archives. Compared with the prior Series 3 table the 0.5B and 1.5B
225-ID first-token medians changed by 0.0 and +0.2 ms. Most ranges
overlap, including 1.5B extended total (337.1 versus 333.5 ms).

The following evidence applies to f3e0b82. Later changes are documentation
and evidence only. The [validation log](evidence/epilogue/validation.json)
records the local command results and per-backend summaries.

| Criterion | Result and evidence |
| --- | --- |
| AC1 | Clean install, build, 73 unit tests, smoke and GPU passed. See the [production operator log](evidence/epilogue/production-operators.json.gz) and [graph tests](../tests/scaling.test.js). |
| AC2 | All four hashes verified. All listed regression commands passed, including both head widths. The [production numerical run](evidence/epilogue/production-scaling-3.json.gz) adds unforced P, identical to L128B1 on all 51 vectors, plus production rollback. |
| AC3 | [Resident screen](#screening-and-finalist-selection), [paired trials](#matched-results) and [raw records](evidence/epilogue/) include separate process activity logs and timestamp replays. |
| AC4 | [Production repeats](#decision-and-production-verification) support fusion and B1. KV stays FP32. Short-decode variation remains visible in the table. |
| AC5 | [Report](benchmarks.md), [execution](prefill.md) and [design](inference.md) updated. Local workflow checks passed. Hosted CI is outstanding. |

Use **Refs #59** until the required GitHub Actions check passes on the
published PR head. This local checkpoint has no PR or hosted run.
After complete merge and issue closure, check the published default
model, hardware generation and benchmark links on GitHub Pages.
