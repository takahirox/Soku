# Prefill slab size and Q4 workgroup ordering (#61)

## Protocol fixed before screening

Use the [reference Mac and pinned oracle](scaling.md#run-the-checks).
Keep the [FP32](scaling.md#correctness-criteria) and
[mixed](mixed.md#acceptance-fixed-before-screening) gates. Compare against
the unforced post-#59 graph. Reject software adapters, unexpected plans,
invalid clocks, different prompt or generated IDs, and incomplete trials.
Use the [#59 activity protocol](epilogue.md#protocol-fixed-before-screening)
including three quiet startup samples, inspection of spikes and repeats
after three consecutive outside-GPU samples above 150 ms or a thermal
warning. Keep all samples and report exclusions.

Screen isolated operators with eight warmed paired rotations per live
length and eight repeats per timestamp interval. Use the last FFN's
resident activations and weights after a real prefill at capacity 256.
Replay gate/up/SwiGLU and split down with the 128-lane fused epilogue
(using the preceding fusion's norm weight). Clear destinations outside
the pass. Down adds eight times to a zero residual. Check the live gate
and residual vectors against original ordering. These are resident
throughput probes. Evaluate numerical quality on full generations.

Screen capacity independently with the original order. Compare full
64/128/256 chunks, 256 capacity capped at 64, and a length-aware cap of
64 through 128 IDs, 128 through 256, then 256. Compare TTFT, total and
stop cost before choosing a larger finalist. Prefer 128 if gains are
ambiguous due to smaller allocation and shorter in-flight work. Choose
the most promising alternative order on both backends across 64 and
larger slabs. Freeze before three fresh processes. Use A and P as
independent default loads, B capacity only, C order only, D both.
Rotate and reverse for ten paired rounds. Compare within-round changes
and wins to P minus A and check consistency across sessions, shorter
prompts, decode, setup, memory, cancellation and restart. Retain defaults
unless practical gains are repeatable and outweigh regressions.

## Graph and mapping

The [graph builder](../src/qwen.js) checks activation and grid limits
and computes split scratch for each capacity. The 3B eight-way allocation
is 65,536 bytes per row, or 4/8/16 MiB. One buffer serves every layer.
The optional transaction shares uploaded weights, constructs serial and
batch with a common FP32 cache, and retries at 64 on a healthy failure.
The step uniform holds live length and absolute start. Only the last live
residual enters prediction. The [gate](../src/gate.js) builds the guarded
8/16-row tails at every possible 32-row prefix. Larger remainders use
the original guarded 32-row kernel. The down grid rounds up to whole
16-row tiles. Reduction reads only live rows.

[Ordering](../src/ordering.js) leaves dispatch dimensions unchanged.
For X channel tiles, T token tiles and K partitions the grid is X by TK.
Original y is token times K plus partition. The alternatives enumerate
one partition at a time. Within each band of 2, 4 or all T tokens, visit
tokens before channels in x-fastest linear ID order. Divide the local
index by the actual band height for the channel, taking the remainder
for the token. This includes the short last band without padding. The
logical y restores the original partition and token convention before
any loads or stores. Only independent workgroups move. The same ordered
reduction dispatch consumes all partials. Neither execution order nor
cache residency is guaranteed. No cache or traffic counters are inferred.

## Reproduction

Build the [reference executable](scaling.md#run-the-checks) and verify
the pinned files first. Run the checks from the issue, including the
[head](head.md) and [epilogue](epilogue.md) suites. Use a clean source
commit and a quiet machine. Each timing command runs Chrome then Dawn.

```sh
npm run test:slabs
python3 bench/tiles/quiet.py artifacts/screen-activity.json bench:slabs -- --mode screen --tag screen
python3 bench/tiles/quiet.py artifacts/capacity-activity.json bench:slabs -- --mode capacity --tag capacity
```

Each generation file includes the schedules, actual plans, first use,
warmup grid counts by pipeline and x/y/z, all samples and paired
summaries. Separate timestamp replays time the prefill bodies without
prediction. Stop times start just after submitting the first slab of
480 IDs. Each reset record measures the very next short generation.

## Selection before independent sessions

Screen revision 2163585. Freeze **128 capacity and chunk** and **transpose
gate only, original down**. In eight-way down, remaps tied or slowed
both backends at 128 and 256 rows. Transposed gate occasionally improved
the 64-row case and tied or improved 128 and 256. Carry this plausible
candidate through generation even though the isolated differences
are small. At 480 IDs 256 saved more time but its median stop cost
reached 184–194 ms. The adaptive cap shared that long stop. At 128 the
median was 101–111 ms and scratch doubled instead of quadrupling.
Measure whether even this smaller tradeoff is worthwhile. The screens
overlapped comparison asset downloads. Outside GPU activity stayed
low but host timing varied, especially between identical Chrome loads.

```sh
for tag in s1 s2 s3; do
  python3 bench/tiles/quiet.py artifacts/$tag-activity.json bench:slabs -- --tag "$tag" --mode final --chunk 128 --policy transpose,original
done
python3 bench/tiles/quiet.py artifacts/edges-activity.json bench:slabs -- --tag edges --mode edges --chunk 128 --policy transpose,original
python3 bench/tiles/quiet.py artifacts/production-activity.json bench:slabs -- --tag production --mode production
python3 bench/tiles/quiet.py artifacts/small-activity.json bench:slabs -- --tag small --mode production --model 0.5
python3 bench/tiles/quiet.py artifacts/medium-activity.json bench:slabs -- --tag medium --mode production --model 1.5
```

## Screen measurements

Median GPU microseconds per replay, rounded to whole microseconds.
The raw screen contains all ten lengths, rotations, samples and wins.
G2 and G4 are token bands. Transpose uses a full-height band.

| Runtime | Operator | Rows | Original | Transpose | G2 | G4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chrome | gate | 33 | 442 | 434 | 434 | 438 |
| Chrome | down | 33 | 262 | 270 | 270 | 270 |
| Chrome | gate | 64 | 598 | 590 | 598 | 598 |
| Chrome | down | 64 | 344 | 352 | 344 | 344 |
| Chrome | gate | 128 | 1106 | 1106 | 1114 | 1114 |
| Chrome | down | 128 | 664 | 672 | 672 | 664 |
| Chrome | gate | 225 | 1991 | 1991 | 2007 | 2007 |
| Chrome | down | 225 | 1204 | 1229 | 1229 | 1229 |
| Chrome | gate | 256 | 2122 | 2114 | 2130 | 2138 |
| Chrome | down | 256 | 1294 | 1311 | 1311 | 1303 |
| Dawn | gate | 33 | 434 | 434 | 434 | 434 |
| Dawn | down | 33 | 266 | 270 | 270 | 270 |
| Dawn | gate | 64 | 598 | 598 | 598 | 598 |
| Dawn | down | 64 | 344 | 348 | 352 | 348 |
| Dawn | gate | 128 | 1114 | 1106 | 1114 | 1114 |
| Dawn | down | 128 | 664 | 672 | 672 | 672 |
| Dawn | gate | 225 | 1999 | 1991 | 2015 | 2007 |
| Dawn | down | 225 | 1217 | 1237 | 1233 | 1237 |
| Dawn | gate | 256 | 2130 | 2122 | 2138 | 2138 |
| Dawn | down | 256 | 1303 | 1311 | 1311 | 1311 |

Six rotated full-generation rounds per backend, median ms. Each row
is a separate model load. Fixed uses a 64-row chunk. Adaptive uses 128
at 225 and 256 at 480. At 42 all policies process one slab.

| Backend | Capacity / policy | TTFT 225 | TTFT 480 | GPU 225 | GPU 480 | Stop | Restart TTFT |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | 64 (A) | 213.89 | 414.84 | 181.08 | 390.07 | 67.38 | 38.89 |
| Chrome | 128 | 196.13 | 394.24 | 174.33 | 370.41 | 110.87 | 38.79 |
| Chrome | 256 | 186.08 | 370.02 | 165.25 | 352.29 | 193.51 | 40.12 |
| Chrome | 256 fixed | 205.92 | 414.19 | 182.12 | 391.41 | 65.99 | 38.92 |
| Chrome | 256 adaptive | 190.32 | 367.89 | 172.92 | 353.04 | 184.88 | 40.18 |
| Chrome | 64 (P) | 201.23 | 411.28 | 181.63 | 391.09 | 62.10 | 38.75 |
| Dawn | 64 (A) | 198.20 | 400.68 | 180.32 | 387.06 | 59.70 | 38.91 |
| Dawn | 128 | 184.30 | 373.19 | 171.93 | 367.76 | 101.08 | 38.99 |
| Dawn | 256 | 173.96 | 350.97 | 164.10 | 349.08 | 183.86 | 39.10 |
| Dawn | 256 fixed | 195.84 | 401.02 | 180.58 | 387.15 | 59.87 | 39.00 |
| Dawn | 256 adaptive | 186.51 | 352.05 | 172.06 | 349.11 | 171.96 | 39.18 |
| Dawn | 64 (P) | 198.48 | 403.66 | 181.14 | 386.53 | 62.21 | 38.94 |

Physical traces include the prediction pass. At 225 IDs all three
full-chunk arms dispatched 785,639 workgroups. At 480 all dispatched
1,548,695. Larger slabs remove command and dispatch overhead but keep
the same number of workgroups on these shapes. For example, the 225
gate computes all 225 rows and down issues tiles for 240 rows, even
with one slab. Down reduces only 225. Requested bytes are per model
after greedy setup, excluding host memory and opaque driver overhead.

| Capacity | Requested bytes | 225 slabs | 225 dispatches | 480 slabs | 480 dispatches |
| ---: | ---: | --- | ---: | --- | ---: |
| 64 | 2,038,275,520 | 64 × 3 + 33 | 1220 | 64 × 7 + 32 | 2360 |
| 128 | 2,045,583,040 | 128 + 97 | 632 | 128 × 3 + 96 | 1184 |
| 256 | 2,060,198,080 | 225 | 338 | 256 + 224 | 596 |

## Numerical checks

At b57edca the [slab suite](../tests/scaling.js) ran 15 plans per
backend. These include unforced A, larger original graphs, gate-only
transpose and each remap applied to both operators at 64/128/256.
All 69 matched full vectors per plan were identical across arms on each
backend, including cached decode. Each backend passed 525 comparisons
with the independent llama.cpp FP32 expansion (16 counting steps plus
19 steps across five other prompts per plan). Worst RMS was 0.018794
or less, maximum absolute error below 0.09160. All 525 had margin over
one and exact greedy IDs. Free continuations matched. The original
direct-vs-expanded distinction for the two counting outliers in
[scaling](scaling.md#correctness-criteria) still applies. Maximum FP32
error against the expansion was below 0.000332.

Each backend also passed 600 full-vector boundary comparisons against
FP32 batching, including smaller live chunks on 511 IDs and a cached
step. Worst RMS was below 0.01066, maximum absolute error below 0.05022
and all greedy IDs agreed. Future suffix replacement preserved the
prefix prediction. First-submission abort and fresh prefill passed.
Masking shader-f16 recovered the ordinary graph. Rejecting the 35th
fused binding on 256 recovered the 64-row fused graph before submission,
with matching bytes, logits and cached decode. CPU tests cover a
scratch limit, injected allocation failure and fatal device loss.

## Independent validation

The first three sessions meeting the activity rule were s1, s3 and s6.
Their paired TTFT changes in ms follow. Parentheses count wins out of
ten. Negative means faster than A. B uses 128, C transposes gate, D
combines them and P repeats A. All five arms ran on each backend.

| Session | IDs | A median | B − A | C − A | D − A | P − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| s1 chrome | 225 | 195.4 | -11.1 (9) | +1.6 (4) | -11.1 (9) | -0.4 (5) |
| s1 chrome | 480 | 402.2 | -21.9 (10) | +0.1 (5) | -23.8 (10) | +0.1 (5) |
| s1 dawn | 225 | 195.4 | -12.7 (9) | -0.3 (6) | -10.1 (9) | +1.7 (3) |
| s1 dawn | 480 | 401.3 | -24.7 (10) | -0.3 (7) | -24.6 (10) | +0.5 (5) |
| s3 chrome | 225 | 195.7 | -10.6 (8) | +0.2 (5) | -11.6 (8) | +2.3 (1) |
| s3 chrome | 480 | 402.5 | -28.0 (10) | -0.3 (6) | -27.0 (10) | +1.8 (4) |
| s3 dawn | 225 | 196.0 | -11.0 (9) | -1.4 (6) | -12.2 (9) | +0.0 (5) |
| s3 dawn | 480 | 400.7 | -25.7 (10) | -0.3 (6) | -25.9 (10) | +2.1 (3) |
| s6 chrome | 225 | 230.4 | -14.7 (9) | -1.5 (6) | -31.6 (9) | -11.6 (9) |
| s6 chrome | 480 | 459.1 | -23.0 (10) | +9.2 (2) | -20.6 (8) | +1.4 (5) |
| s6 dawn | 225 | 268.4 | -13.9 (9) | -1.5 (5) | -33.6 (8) | -1.4 (5) |
| s6 dawn | 480 | 484.0 | -38.9 (10) | -17.4 (6) | -22.6 (8) | +1.6 (5) |

Across these six backend sessions, B reduced paired median total by
10.49–13.77 ms at 225 and 21.16–38.91 ms at 480. The separate GPU body
replays saved 2.29–10.22 and 20.15–24.38 ms respectively. C's GPU
changes ranged from −0.52 to +6.52 and −2.52 to +5.64 ms. D saved
7.29–33.58 and 18.63–33.19 ms total. There was no consistent additional
benefit from transposition relative to B.

| Session | Stop A | Stop B | Stop C | Stop D | Stop P |
| --- | ---: | ---: | ---: | ---: | ---: |
| s1 Chrome | 53.3 | 101.0 | 52.5 | 93.9 | 46.4 |
| s1 Dawn | 51.7 | 100.8 | 51.5 | 93.8 | 52.6 |
| s3 Chrome | 52.8 | 101.7 | 52.4 | 94.5 | 60.1 |
| s3 Dawn | 59.2 | 101.1 | 52.2 | 94.1 | 52.3 |
| s6 Chrome | 109.6 | 159.8 | 121.8 | 156.8 | 103.7 |
| s6 Dawn | 67.7 | 128.5 | 63.3 | 119.3 | 83.1 |

In s1 and s3 the next short request took about 39 ms to first ID
after the drain. At 42 → 17 the paired total change for B ranged from
−2.54 to +1.60 ms across all six sessions. At 42 → 49 it ranged from
−3.50 to +17.93 ms. The larger slowdown at s3 Dawn did not repeat.
Decode was unchanged in code. At 225 the paired decode change for B
ranged from −1.20 to +6.91 ms and at 480 from −0.28 to +1.44 ms.
Load order was fixed. A always paid first startup. Ready times for A
ranged from 1850 to 3888 ms, B from 1782 to 3214 ms. Setup ranged from
35 to 349 ms for A and 37 to 148 ms for B. First-use 225 TTFT ranged
from 195 to 218 ms for A and 181 to 190 ms for B. Treat these as
order-sensitive diagnostics.

The separate boundary run used five rotations. At 33/63/64 IDs the
A and B medians differed by less than 0.4 ms. At 65, B saved about
6 ms on both backends. At 127/128 it saved about 5–6 ms. At 129 B
was 5.18 ms slower on Chrome and 1.18 ms faster on Dawn. A/P differed
by 8.33 ms on Dawn there. At 224/255/256/257 B saved about 10–15 ms
and at 511 about 25–27 ms. The 0.5B and 1.5B runs used identical
unforced loads. At 480 the 1.5B Dawn medians differed by 11 ms,
compared to less than 0.1 ms on Chrome. Both produced identical IDs.
FP16 stayed on its serial path.

### Variation and exclusions

All GPU activity logs retain the startup wait. Reject s2, s4 and s5
in full. Each exceeded 150 ms outside GPU activity for at least three
consecutive two-second samples during the benchmark. For example,
s2 recorded 455/380/374 ms and s5 recorded 171/176/168 ms. In s1
four isolated exceedances peaked at 172 ms in two pairs. In s3 the
peak was 78 ms. In s6 one interval reached 202 ms. These passed the
rule. No samples were removed within a session.

Timing drift remained visible in s6. On Chrome even P beat A by
11.62 ms at 225 in paired medians. The later GPU replay for A took
257 ms, longer than the earlier median whole prefill. These intervals
came from different requests. On Dawn the identical loads differed by
20 ms in unpaired TTFT medians at 225. This variation remains unexplained.

An additional confirmation s7 peaked at 108 ms outside GPU time.
It again showed a B benefit, while C varied even with quiet GPU counters.
In s7 B increased median stop from 63.75 to 109.79 ms on Chrome and
from 60.00 to 110.56 ms on Dawn. The same paired format follows.

| Session | IDs | A median | B − A | C − A | D − A | P − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| s7 chrome | 225 | 232.1 | -16.2 (9) | +3.4 (5) | -13.7 (7) | -3.9 (6) |
| s7 chrome | 480 | 451.5 | -20.7 (9) | -0.1 (5) | -18.0 (8) | -0.8 (6) |
| s7 dawn | 225 | 233.7 | -9.7 (9) | +1.9 (5) | -19.1 (9) | +4.3 (5) |
| s7 dawn | 480 | 432.1 | -27.6 (8) | +15.7 (4) | -23.7 (7) | +9.6 (3) |

### Decision

Retain the unforced 64-row graph and original ordering. The 128-row
speedup at 480 is repeatable. It costs another 7,307,520 requested bytes
per model and delays a stop just after submission by roughly 42–61 ms
in the first three qualifying sessions. That penalty exceeds even the
typical whole-request savings at 480 and is several times the benefit
at 225. The length-aware screen still exposed the longest drain on
the longest requests. Given interactive cancellation and no short-input
gain, keep larger graphs opt-in for experiments. Gate-only ordering
did not reliably improve both primary lengths beyond identical-load
variation. There is no evidence here for a change in cache hit rate.

### Raw evidence

The [archive](evidence/slabs/) includes the [command results](evidence/slabs/validation.json),
[model checks](evidence/slabs/slabs-scaling-3.json.gz),
[down and coordinate tests](evidence/slabs/down-operators.json.gz),
[gate tests](evidence/slabs/gate-operators.json.gz) and timestamped
activity logs. Use tags s4 through s7 with the same final command for
the additional sessions. For s6 the runner also waited for ten samples
under 50 ms before starting the regular activity monitor. The screen,
capacity and smaller-model controls used 2163585. The independent
sessions used b57edca, which added gate-only validation cases and
documentation. Both have source tree b608cab262a23861a4022864844347e6a714498a.
Evidence and report commits leave that tree unchanged.

To recompute paired medians, ranges and wins from compressed full runs,
including the excluded sessions, run the following in Bash.

```sh
node bench/tiles/head-report.js docs/evidence/slabs/*-slabs-{capacity,final,edges,production}-*.json.gz
```

## Default retest and browser report

The final unforced A/P retest on b57edca kept 64-row chunks, eight-way
FMA down, adaptive FMA gate, 128-lane normalization, direct half
attention output, FP32 cache and 16-lane Q6_K. In eight paired rounds
at 225 and 480 respectively, median P minus A TTFT was −0.53/+3.16 ms
on [Chrome](evidence/slabs/production-slabs-production-3-chrome.json.gz)
and −5.13/+0.11 ms on [Dawn](evidence/slabs/production-slabs-production-3-dawn.json.gz).
No fallback or ID mismatch occurred. Median stop was 56.55/57.77 ms
for Chrome A/P and 48.44/48.42 ms for Dawn. The prefill replays again
ran slower than some whole generations. Outside activity peaked at
82 ms. Absolute latency remains sensitive to the run.

The [refreshed comparison](benchmarks.md) used b57edca and the same
reference system. Its [activity log](evidence/slabs/comparison-activity.json.gz)
peaked at 107 ms outside GPU time. The [archived run](evidence/compare/2026-12-26T15-26-38.980Z.json)
reproduces the table byte for byte. Against the [previous archive](evidence/compare/2026-12-26T09-18-05.853Z.json),
Soku 225 → 17 first ID moved from 48.0 to 48.6 ms at 0.5B, 123.3 to
122.6 at 1.5B, and 181.7 to 181.0 at 3B. WebLLM measured 178.8 ms
on 3B using another encoding. These unmatched runs cannot isolate
kernel effects. The 1.5B Transformers.js allocation failure and invalid
fallback generation and the 3B ONNX Add type error remain N/A.

```sh
npm ci --ignore-scripts --prefix bench/compare
python3 bench/tiles/quiet.py artifacts/comparison-activity.json bench:compare -- --model all
# Supply the three paths printed by this run in ascending model size.
npm run bench:report -- artifacts/comparison-2026-12-26T15-{24-31.646,25-21.673,26-38.980}Z.json
npm run bench:report -- docs/evidence/compare/2026-12-26T15-26-38.980Z.json
```

Local CI commands passed with Node 26.12.1 and npm 11.20.0, including
a clean install, build, 75 tests and the Chrome smoke suite. The GPU
suite and all model suites in the command record passed. Hosted CI
requires a pushed revision. Publication checks follow merge and closure.
