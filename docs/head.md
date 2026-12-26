# Q6_K and adaptive prefill evaluation

## Protocol fixed before timing

Use hardware Chrome and Dawn on the reference Mac serially. A was unforced
production after #56 during selection. After adoption the harness freezes
that same graph with a scalar override for comparison. Keep all runs.
Use the existing two-second GPU activity
monitor and its three quiet startup intervals. Flag a session for repetition
if background GPU time exceeds 150 ms for three consecutive intervals during
the run, a thermal warning occurs, or another GPU benchmark overlaps it.
Inspect isolated spikes and ranges too. Reject fallback, mismatched IDs,
invalid clocks or incomplete trials as evidence. No post-hoc trimming.

Screen the unchanged GGUF head with 8, 16 and 32 lanes on both widths.
Prefer the lowest typical GPU time across backends on 3B. Compare tiled
and subgroup attention on real final slabs. Check short tails separately.
Screen absolute end thresholds 128 through 384 in steps of 64 against
always tiled and always subgroup. Favor broad wins on both backends at
225 and 480 without short-prompt losses. Freeze one candidate before
testing neighboring lengths and three fresh primary sessions.

B changes only the head, C only attention, D both. P repeats unforced A
on another load. Use within-round differences, direction across sessions,
A/P variation, actual first ID, prefill, decode rate and total time. Require
repeatable practical improvements distinguishable from that variation,
including repeat trials for ambiguous outcomes. Keep A when unresolved.
Apply the existing FP32 and mixed quality gates throughout.

## Design

[Q6_K](../src/q6.js) keeps 210-byte GGUF blocks, including odd blocks
starting in the high half of a word. A lane extracts sixteen weights.
Two low words pair planes 0/2 and 1/3, one high word serves all four
planes, and two scale words supply the four signed bytes per stripe. The trailing
half is unpacked from its original bits. Four FP32 vector products
accumulate locally. A 64-thread group uses 256 bytes of shared storage
and a tree reduction within each row. The three geometries produce 8,
4 or 2 rows per group. No repack, second upload, or persistent scratch
is required. All five shard bindings must succeed before use. The
existing scalar path can use the same bytes on setup failure. The
logit buffer, greedy reduction and seeded CPU sampler are unchanged.

[Attention](../src/attention.js) chooses between existing combined
(16 × ceil(rows/4) groups, 8704 workgroup bytes) and subgroup
(16 × rows groups, zero workgroup bytes) shaders. The policy tests the
exclusive absolute end and live count once per slab. Both bindings
share Q, K, V, output and uniform. On 3B that adds one compute pipeline
and 36 bind groups. There are no new GPU buffers, readbacks, passes or
submissions. Only the optional graph requests subgroups. The existing
minimum-width check chooses 32 or 16 lanes, otherwise tiled. Healthy
setup failure discards the whole optional batch graph before retry.
Device loss propagates. Decode and every non-attention layer use the
control graph.

## Resident screening

Replay the last layer's real Q and KV or the normalized final activation
and five output shards. Replace destinations and compare every output
against A on warmup (maximum absolute error divided by one plus the
reference magnitude at most 0.002). GPU timestamps bracket the compute
pass. Use eight rotations after warmup. Head passes contain three full
projections, with one on first use. Chrome's initial one-dispatch
attention warmup returned a zero interval and aborted before saving a
trial file. The repeat uses 64 dispatches per attention pass including
warmup. Times below are milliseconds per operator.

| Model and backend | Scalar | 8 lanes | 16 lanes | 32 lanes |
| --- | ---: | ---: | ---: | ---: |
| 1.5B Chrome | 2.119 | 0.470 | 0.481 | 0.524 |
| 1.5B Dawn | 2.119 | 0.459 | 0.470 | 0.524 |
| 3B Chrome | 2.840 | 0.623 | 0.623 | 0.677 |
| 3B Dawn | 2.862 | 0.634 | 0.612 | 0.677 |

Select 8 lanes for 1.5B and 16 for 3B. On both backends subgroup
attention won all eight pairs at each of 12 lengths including one live
row at 385. Keep the minimum live count at one. At 480 the final slab
saved a paired median 81 µs in Chrome and 78 µs in Dawn.

## Freeze after the crossover screen

Use **192 positions, one or more live rows** for independent validation.
T192 was the earliest threshold with lower paired median 480-ID TTFT
on both backends (Chrome −11.055 ms, Dawn −9.377 ms, 5/7 wins each).
At 225 it saved 4.665 ms in Chrome and cost 0.583 ms in Dawn.
T128 cost 33.224 ms at 480 in Dawn. T384 won all seven Chrome 480
pairs but just four in Dawn. At 225 even T384 appeared to improve
TTFT despite executing only tiled attention. Seven rounds, extreme
ranges and this control variation preclude a decision from the screen.
Use fresh loads and the following independent trials for adoption.

## Discarded generation attempt

The first generation harness requested packed Q6_K but the tensor's
explicit null layout suppressed the override. This left B on A and D
on C. The zero differences in the oracle log prompted the source audit.
Keep the [discarded runs](evidence/head/discarded/) for provenance.
Do not use them as Q6_K measurements. The isolated screen built its own
five dispatches directly and the crossover used only scalar heads. Neither
depended on that override. The correction gives the explicit layout
priority and requires the compiled WGSL to exist in the pipeline map.
The frozen candidate and acceptance gates did not change.

## Numerical checks

The [operator results](evidence/head/production-q6-operators.json.gz),
[3B](evidence/head/production-scaling-3.json.gz) and
[1.5B](evidence/head/production-scaling-1.5.json.gz) numerical logs
include the unforced defaults. The [fixture](../tests/q6.js) encodes logical columns
into independently indexed GGUF bytes. The [CPU test](../tests/head.test.js) checks exact
coverage and signed extraction. Chrome and Dawn decoded 98,304 and
131,072 synthetic weights exactly per width and compared all 151,936
logits for each geometry and a forced fifth-shard failure (lane count
zero in the log). Maximum absolute error was below 0.00019. Both ran
89 CPU/GPU greedy cases including ties across shards and invalid values.

The [scaling harness](../tests/scaling.js) compares all logits with
llama.cpp's independent FP32 expansion on 35 steps per arm, plus an
FP32 WebGPU control at 23 lengths and their next cached steps. For
3B the maximum per-step RMS and absolute errors against the independent
oracle were 0.005215 and 0.032836 (rounded up). The 1.5B bounds were
0.010822 and 0.040708. All high-margin decisions and free continuations
matched. The packed head differed from A on all 81 vector comparisons
on each backend, consistent with a different FP32 reduction order.
The checks include seeded sampling, CPU versus GPU greedy selection,
future-token changes, cancellation, fresh requests, feature masking
and injected optional shader setup failure. The existing subgroup
operator test checks both lane widths, distinct heads and queries,
extreme scores, poisoned future tokens and writes past live rows.

## Adoption

**Use the packed head on hardware and retain tiled prefill.** The
[raw evidence](evidence/head/) is gzip-compressed JSON. Session s1
had three consecutive background GPU samples above 150 ms after
launch (327, 379 and 173 ms rounded). Keep it for diagnosis and
replace it with s4. Active background peaks in s2/s3/s4 were 170.56,
199.00 and 77.53 ms with at most one consecutive high sample. The
1.5B sessions smaller/small2/small3 peaked below 67 ms. Runs were
on AC power without reported thermal warnings.

After fresh loading, first use and warmups, each 3B session used ten
rounds rotating A/B/C/D/P and then reversing the rotations. P repeated
unforced A. Values below are medians of within-round changes from A.
Positive decode and negative times favor the candidate. Decode and
B total use 42 → 49, C and D times use 17 outputs.

| Session | B IDs/s (wins) | B total ms | C 225 TTFT ms | C 480 prefill ms (wins) | D 480 TTFT ms | P 480 TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| s2 Chrome | +18.04 (10) | −116.83 | +0.15 | −6.90 (10) | −11.98 | −3.92 |
| s3 Chrome | +16.71 (10) | −103.38 | −2.04 | −7.91 (8) | −13.40 | −1.06 |
| s4 Chrome | +18.15 (10) | −115.75 | +2.28 | −8.15 (10) | −13.83 | −0.58 |
| s2 Dawn | +18.94 (9) | −117.86 | −0.83 | −4.52 (9) | −12.85 | +2.19 |
| s3 Dawn | +18.43 (10) | −111.20 | +0.90 | −9.41 (6) | −9.71 | −4.23 |
| s4 Dawn | +17.37 (8) | −105.19 | +0.28 | −8.94 (10) | −10.13 | −2.92 |

B also saved 32.9–52.1 ms of total latency across the 17-output
workloads. On 1.5B, B won all 54 long-decode pairs over three nine-round
A/B/P sessions on both backends, adding 31.3–34.1 IDs/s and saving
76.5–85.8 ms. First-ID changes alone are much harder to distinguish
from the duplicate control. No head repacking is warranted.

C helps at 480, but the frozen rule starts at 192. At 225 the paired
change reversed across trials and was comparable to P. The independent
boundary sweep uses four rotations of A/S/C/D and one output for added
lengths. At 193, 321 and 384 the C TTFT deltas in Chrome were −0.6,
−3.6 and −5.9 ms, versus +3.0, +1.9 and −11.0 in Dawn. The earlier
Dawn +73.7 ms at 193 did not repeat. At 383/385 Dawn still cost
10.1/2.0 ms, while 511 saved 15.4 ms. A different long-prompt gate
would need separate validation. D's 480 results do not establish
a benefit across the enabled range either. Keep C experimental.

The measured 3B graph requests 2,038,537,664 GPU buffer bytes across
arms including lazy allocations, with 37,748,736 bytes of CPU packing
scratch. At 1.5B these are 1,094,913,984 and 28,311,552. Buffer counts
exclude driver memory and timestamp instrumentation. In s2 Chrome
A/B/C/D/P had batch setup times 23.47/5.51/19.34/5.48/6.10 ms.
Fixed load order includes pipeline cache effects. The pipeline count
rose from 28 to 29 for C/D. B's paired median abort drain change
ranged from −0.8 to +3.3 ms. The interrupted first slab runs no output
head. Each stop took one submission, then the harness checked a fresh
request immediately. All trials retain first-use, upload, scratch, stop,
restart, IDs and dispatch/submission counts. GPU timestamp replays are
separate from wall timings.

## Unforced production replay

At [d7d2a12](evidence/head/default-head-production-3-chrome.json.gz)
A explicitly freezes the old scalar head. P uses the actual defaults.
Eight rounds per workload on each engine had a peak background sample
of 54.58 ms. All IDs matched. Paired median latency changes in ms
follow, with the decode rate change in IDs/s.

| 3B input → output | Chrome first ID | Dawn first ID | Chrome total | Dawn total |
| --- | ---: | ---: | ---: | ---: |
| 42 → 17 | −2.03 | −2.22 | −38.41 | −35.19 |
| 225 → 17 | −2.20 | −3.17 | −36.58 | −37.57 |
| 480 → 17 | −3.24 | −2.96 | −39.35 | −35.56 |
| 42 → 49 | −2.58 | −2.43 | −111.48 | −105.70 |

For 42 → 49 the paired rate increased by 17.97/17.60 on 3B and
31.90/35.18 on 1.5B (Chrome/Dawn), winning all eight pairs in each
case. The identical 0.5B Q8 paths moved +2.63/−4.16. The unchanged
FP16 path is checked by the real-model integration suite. For 3B
the median abort drain changed from 47.00 to 46.82 ms in Chrome and
46.17 to 45.99 ms in Dawn. First-use 225 TTFT changed from 220.71
to 200.40 ms and 227.02 to 218.53 ms respectively. The shader
specialization adds no upload or CPU conversion. See the per-load
fields for setup and packing variation.

## Reproduction

Use the [pinned toolchain and reference Mac](scaling.md). Run serially.
Use a clean committed source tree, a fresh tag for each invocation and
the [activity monitor](../bench/tiles/quiet.py). For the exact original
unforced A and A/A controls use revision 503c473 before adoption.
The current factorial runner instead freezes that scalar configuration
for A and its repeat. The production command compares it with unforced P.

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
for suite in real prefill scaling mixed combined attention precision reuse down gate subgroups; do
  npm run "test:$suite" || exit 1
done
npm run test:head -- 16 192 1 3
npm run test:head -- 8 192 1 1.5
python3 bench/tiles/quiet.py artifacts/small-activity.json bench:head -- --mode screen --model 1.5 --tag small
python3 bench/tiles/quiet.py artifacts/replay-activity.json bench:head -- --mode screen --tag replay
python3 bench/tiles/quiet.py artifacts/cross-activity.json bench:head -- --mode cross --tag cross --lanes 16 --minRows 1
for tag in s2 s3 s4; do
  python3 bench/tiles/quiet.py "artifacts/$tag-activity.json" bench:head -- --mode final --tag "$tag" --model 3 --lanes 16 --threshold 192 --minRows 1
done
for tag in smaller small2 small3; do
  python3 bench/tiles/quiet.py "artifacts/$tag-activity.json" bench:head -- --mode final --tag "$tag" --model 1.5 --lanes 8 --threshold 192 --minRows 1
done
python3 bench/tiles/quiet.py artifacts/boundary-activity.json bench:head -- --mode edges --tag boundary --model 3 --lanes 16 --threshold 192 --minRows 1
python3 bench/tiles/quiet.py artifacts/default-activity.json bench:head -- --mode production --model all --tag default
node bench/tiles/head-report.js artifacts/*-head-*.json
node bench/tiles/head-report.js docs/evidence/head/*-head-*.json.gz
npm ci --ignore-scripts --prefix bench/compare
python3 bench/tiles/quiet.py artifacts/compare-activity.json bench:compare -- --model all
npm run bench:report -- artifacts/comparison-20*.json
```

The [report reader](../bench/tiles/head-report.js) checks the schedule,
continuations and stored summaries. For each workload it prints
min/median/max, then paired min/median/max and wins/count. Keep the
three comparison files together per run and move them to a separate
directory before repeating the comparison. The report generator
also accepts a single archived JSON array.

## Browser comparison

Both the [first comparison](evidence/compare/2026-12-26T04-36-16.750Z.json)
and [repeat](evidence/compare/2026-12-26T04-39-56.606Z.json)
used d7d2a12 on the reference Mac. The 3B 225 → 17 first-ID medians
were 184.6 and 185.1 ms. The 42 → 49 rates were 98.3 and 97.3 IDs/s.
Peak other GPU time during active samples was 74.39 and 76.96 ms.
The earlier 197.5 versus 243.8 ms discrepancy remains unexplained.
Do not use unmatched medians for adoption. The [latest report](benchmarks.md)
preserves the Transformers.js exclusions for invalid 1.5B generation
after the q4 allocation failure and the unsupported mixed-type Add
on 3B. Regenerating the report from the latest archive produced
byte-identical Markdown.

## Validation record for #57

The source revision for the production replay, both comparisons and
final local checks is d7d2a12d6002617ad696357813d0c34d58682e56.
The subsequent evidence commit changes documentation and archives only.
The Mac was Mac16,5 with 64 GiB, M4 Max, macOS 27.2.1 build 26B131,
Node 26.12.1, npm 11.20.0, Chrome 159.0.8154.113 and webgpu 0.6.2.
Both devices exposed 32-lane subgroups.

| Criterion | Local result |
| --- | --- |
| AC1 | Clean install, build, 72 unit tests, smoke and GPU checks passed. See the [Q6_K](evidence/head/production-q6-operators.json.gz) and [subgroup](evidence/head/subgroups-operators.json.gz) operators. |
| AC2 | All four SHA-256 checks and real, prefill, scaling, mixed, combined, attention, precision, reuse, down, gate, subgroups and both head suites passed. See [numerical checks](#numerical-checks). |
| AC3 | [Resident screening](#resident-screening), [crossover](#freeze-after-the-crossover-screen), three accepted sessions per width and [raw trials](evidence/head/) including failed controls and monitored repeats. |
| AC4 | [Adopt B](#adoption). [Unforced replay](#unforced-production-replay) passed with identical continuations and no fallback. Recovery tests separately exercise the fallback paths. |
| AC5 | Both browser reports validated, the latest regenerated byte-for-byte and the local workflow checks passed. Hosted CI still requires a pushed head and a successful check job. |

Use Refs #57 pending hosted CI. After the complete merge and closure,
verify the deployed revision, default 3B loading and generation on
hardware WebGPU and the published benchmark and evidence links.
