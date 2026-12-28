# Larger FFN and attention tiles for 3B prefill

[Issue #67](https://github.com/takahirox/Soku/issues/67) starts at
9c7d42d. The [unforced plan](../src/model.js) still submits at most 128
tokens, writes every final-layer K/V row and evaluates only the last
query in that layer. Production selects both larger operators. They use the selected mixed stores,
FP32 accumulation, original split Q4 layout and order, eight down
partitions, fused residual and next normalization, and packed Q6_K head.
Smaller models retain their own defaults.

## Operator choices

Set `prefillPlan.tiles` on the pruned 3B plan. Omit any of `gate`,
`down` and `attention` to leave that operator unchanged. The
[trial configurations](../bench/tiles/wide.js) list the full FFN search
and the A/P/B/C/D arms. In selection A and P were independent unforced loads, B
changes FFN, C changes attention and D combines them. The
[resource checks](../src/tiles.js) require complete K panels and an
integral number of four-channel accumulators per lane. A large tile is
used only for whole multiples of its row count. Other lengths retain the
[adaptive gate](gate.md) and [16-row down](down.md), including the
one-row final suffix. Partial sums still cover the half-open range from
floor(p × panels / 8) to floor((p + 1) × panels / 8). Recompute the
panel count when changing K depth. All eight partitions feed the same
ordered epilogue. Setup failure on a healthy device retries the pruned
graph without large tiles at the same capacity before the existing
[fallback ladder](panels.md).

At 128 rows the previous gate grid is 344 × 4. A 64 × 32 gate uses
344 × 2. Down goes from 64 × 64 to 64 × 32 or 64 × 16 at 32 channels
and 32 or 64 rows. Its 1 × 128 fused reduction is unchanged. One logical
pass over a 2048 × 11008 Q4_0 matrix is 12,681,216 bytes at 18 bytes
per block. Thus the gate pair goes from eight passes to four and down
from eight to four or two. These counts describe complete GGUF blocks,
without estimating physical transactions, scale-word reloads, cache
hits, occupancy or bank conflicts.

[Attention](../src/attention.js) keeps four queries per head. Stage16
adds a single cooperative Q load to the 16-key kernel. A full 32-key
FP32 panel alone consumes 16 KiB, before Q or score storage. The 32-
and 64-key variants instead stream vec4f K/V directly into registers.
Direct uses 32 lanes per query, stage adds shared Q, pair reuses each
key and value across two queries and shared also calculates softmax
state once per row. Every lane reaches the same barriers. Each live
row uses only keys through its absolute position, including across
slab boundaries. All variants retain the FP32 cache and direct clamped
FP16 output. Production keeps the original combined kernel below 64
live queries. At 42 rows pair32 lost 18/20 Chrome and 19/20 Dawn
rotations. The final single-query suffix always takes the short path.

For N panels a group executes 4N − 1 barriers in the original and
stage16 kernels, 2N − 1 in direct, 2N in stage and pair, and 3N in
shared. The [screen](../bench/tiles/wide-screen.js) sums these over
the actual grid and counts source-level Q/K/V reads and output writes.
Staging Q and pairing rows trade fewer redundant reads against the
original four-row sharing of each K/V panel. Timing includes the full
operator. Down includes the fused epilogue.

## Reproduction

Follow [reference setup](scaling.md#run-the-checks) and the
[quiet and thermal protocol](epilogue.md#protocol-fixed-before-screening).
Use the four verified model files, pinned oracle and a clean source
revision. Run Chrome and native Dawn serially. Reject software,
fallback, ID mismatch, invalid clocks and incomplete samples. Require
three consecutive two-second samples at or below 150 ms of outside GPU
time before starting. Retain excluded runs and repeat after three
consecutive over-limit intervals or a thermal warning.

The resident screen captures full last-layer buffers using an unpruned
128-row graph only for replay. Each length has a warmup and two full
rotations, reversing the second. Each timestamp covers eight FFNs or
64 attention dispatches. Compare gate, down and attention separately
on both backends. Check which grids actually changed. Freeze finalists
before fresh generation sessions. Use paired TTFT, GPU prefill and
total changes against P minus A, checking decode, startup, memory,
short requests and drain/restart before adoption. All generation arms
retain pruning. Warmup traces include actual grids. GPU prefill
replays exclude prediction.

```sh
npm ci --ignore-scripts
npm run models -- q4_0 fp16 1.5b 3b
mkdir -p artifacts
c++ -std=c++17 -O2 -I/opt/homebrew/include tests/reference.cpp -L/opt/homebrew/lib -lllama -o artifacts/reference
npm run build && npm test && npm run test:smoke
node tests/slabs.js
for suite in gpu real prefill scaling mixed combined attention precision reuse down gate subgroups epilogue slabs panels wide; do
  npm run "test:$suite" || exit 1
done
npm run test:head -- 16 192 1 3
npm run test:head -- 8 192 1 1.5
python3 bench/tiles/quiet.py artifacts/screen-activity.json bench:wide -- --mode screen --tag screen
for tag in first second third; do
  python3 bench/tiles/quiet.py "artifacts/$tag-activity.json" bench:wide -- --mode final --tag "$tag"
done
python3 bench/tiles/quiet.py artifacts/edges-activity.json bench:wide -- --mode edges --tag edges
for size in 0.5 1.5; do
  python3 bench/tiles/quiet.py "artifacts/control-$size.json" bench:wide -- --mode final --model "$size" --tag control
done
for tag in prod1 prod2; do
  python3 bench/tiles/quiet.py "artifacts/$tag-activity.json" bench:wide -- --mode production --tag "$tag"
done
node bench/tiles/head-report.js artifacts/*-slabs-*.json
npm ci --ignore-scripts --prefix bench/compare
python3 bench/tiles/quiet.py artifacts/compare-activity.json bench:compare -- --model all
```

For the comparison use [Series 3](scaling.md#run-the-comparison) and
pass the three qualifying files to `npm run bench:report --` in size
order. Preserve all earlier archives and unsupported-engine reasons.

## Resident results

The [raw runs](evidence/wide) are JSON compressed with `gzip -nc`.
The initial startup wait failed. A diagnostic at 027bdb3 exercised
all operators and the whole generation harness during heavy outside
activity. All files labelled `excluded` are excluded, including the
diagnostic boundary sweep. To exercise the harness under contention
use `--excluded` immediately after the activity filename. This labels
the trace and skips the quiet startup requirement. It cannot qualify
a session. The original diagnostic used the same three-sample delay
before that flag was added. Some original barrier counts serialized
as null for unstaged variants. The report recalculates them.
The corrected screen and fresh sessions use the same inference sources.

Screen2 at df00b5e qualified. One 201.85 ms outside interval during
startup after launch was isolated, with only 9.38 ms attributed to
the runner. No thermal warning. Freeze balanced gate (64 × 32 × 32)
and tall down (64 × 32 × 64), both 128 lanes. The gate retains the
original depth and improves slightly across both backends. Shallow
down was a little faster on Chrome at 128 and slower on Dawn. Tall
preserves the selected K boundaries. Pair32 uses 64 lanes and 2,560
bytes. It won all 20 rotations at both main prefixes on both backends.
Stage16 alone and sharing the softmax state did not beat pairing.
The 225 and 480 rows below measure only their last 97 and 96 queries.

| Operator and prompt | Chrome A ms | Candidate ms | Paired A/candidate | Dawn A ms | Candidate ms | Paired A/candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate 128 | 1.106 | 1.098 | 1.007× | 1.282 | 1.241 | 1.017× |
| Down 128 | 0.688 | 0.631 | 1.093× | 0.795 | 0.721 | 1.108× |
| Attention 225 | 0.178 | 0.111 | 1.603× | 0.156 | 0.097 | 1.600× |
| Attention 480 | 0.457 | 0.264 | 1.728× | 0.394 | 0.225 | 1.750× |

At 128 rows both attention kernels dispatch 16 × 32 groups once.
Pair32 takes 2,560 group barriers versus 8,704. Logical query bytes
fall from 67,633,152 to 1,048,576, while each of K and V increases
from 17,301,504 to 34,078,720. Logical weight bytes fall from
101,449,728 to 50,724,864 for gate and to 25,362,432 for down.
Neither FFN changes the activation byte estimate at 32 channels.

## Matched generation

Use df00b5e for first and second, and b9caa4d for fifth, edges2 and
the two smaller controls. Both revisions have source tree 05672b49.
Only the fault-injection tests changed. After selection, the harness
freezes A and P to their original plans and production mode loads D
without overrides. The following values are medians of **within-round**
TTFT ratios A/arm over ten balanced rounds. Each pair is 225 / 480
input IDs with 17 outputs. The final columns give D minus A in ms.
Negative deltas favor D. Keep the [raw records and monitors](evidence/wide)
together when reviewing the results.

| Session | P | B | C | D | D TTFT | D GPU prefill | D total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome first | 0.992 / 1.003 | 0.992 / 1.019 | 1.011 / 1.030 | 1.006 / 1.051 | −1.0 / −18.0 | −9.1 / −33.9 | +1.8 / −16.6 |
| Chrome second | 1.001 / 0.993 | 1.031 / 1.018 | 1.029 / 1.043 | 1.048 / 1.078 | −9.9 / −29.4 | −10.0 / −30.8 | −11.5 / −31.3 |
| Chrome fifth | 1.002 / 0.998 | 0.986 / 1.039 | 1.014 / 1.049 | 1.028 / 1.077 | −5.5 / −31.2 | −8.3 / −42.6 | −5.6 / −32.1 |
| Dawn first | 1.014 / 1.038 | 1.056 / 1.027 | 1.048 / 1.043 | 1.042 / 1.087 | −10.0 / −31.7 | −7.4 / −50.8 | −8.1 / −31.8 |
| Dawn second | 1.007 / 1.003 | 1.007 / 1.044 | 1.003 / 1.063 | 1.010 / 1.055 | −2.5 / −24.4 | −7.8 / −37.2 | −9.3 / −22.2 |
| Dawn fifth | 1.037 / 1.010 | 1.057 / 1.037 | 1.049 / 1.021 | 1.047 / 1.062 | −10.0 / −25.0 | −8.0 / −28.7 | −9.8 / −22.9 |

First had five spikes during initial Chrome setup, at most two in a row.
Second had two at the end. Fifth stayed below 150 ms throughout. No
thermal warnings. Third and edges never qualified to start. Exclude
fourth at df00b5e for 54 consecutive busy samples. The repeat edges2
and both smaller controls qualified, with one isolated spike on 1.5B.
The smaller controls each compare two independent defaults at capacity 64.

**Select D together.** At 480 both isolated arms improve TTFT but D
beats both on five of six sessions. D's 18–32 ms savings exceed the
paired repeat changes in every session. All six total and GPU changes
agree. At 225 the isolated results are less consistent. D saves GPU
time in all six and total time in five. First Chrome's TTFT saving
is within repeat variation. Main-workload D decode changes range
from −3.5 to +2.4 ms. There are still 628 / 1169 prefill dispatches
and 2 / 4 submissions. Requested bytes after greedy setup remain
2,045,583,048. The same 8 MiB scratch serves all layers.

Short TTFT changes for D span −1.3 to +6.5 ms at 42 → 17 and
−1.6 to +3.4 ms at 42 → 49. The latter's total increases by up to
12 ms. Cancellation drain fell in five sessions, but rose 13.8 ms in
second Dawn. D took 4.87 s to ready and 133 ms for batch setup in that
session versus 3.61 s and 51 ms for P. First 225-ID TTFT was 197 vs
194 ms. Other sessions had D ready in 1.66–2.27 s and first TTFT
171–175 ms. Restart TTFT changes stayed within 0.4 ms. The short
attention cutoff and fresh production loads check these risks separately.

## Production verification

At b4a1029 the [production plan](../src/model.js) chooses D on the
optimized 3B graph with the short attention cutoff. Both 225 and
480 use exactly the selection kernels. At 42 neither large tile runs.
Two new processes ran twelve rotations each with A and P frozen
and D unforced. Prod1 had two isolated activity spikes, prod2 none.
Both passed thermal checks. Values are median paired changes in ms
for 225 / 480. The report also retains the distributions of individual
arms. Marginal medians can differ in sign from paired changes, as in
prod1 Dawn 225 where D's marginal TTFT was 205.1 vs 200.9 ms for A.

| Run | P TTFT | D TTFT | D prefill GPU | D total | D drain | D restart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome prod1 | −5.5 / −1.2 | −8.9 / −25.3 | −8.4 / −27.7 | −6.6 / −28.0 | −4.3 | −0.3 |
| Chrome prod2 | −11.4 / −1.7 | −19.3 / −36.3 | −8.2 / −31.6 | −19.9 / −41.7 | −4.9 | −0.3 |
| Dawn prod1 | −8.8 / +5.7 | −16.7 / −31.9 | −7.5 / −27.5 | −19.5 / −36.9 | −5.8 | −0.4 |
| Dawn prod2 | +2.0 / −0.9 | −18.0 / −35.6 | −8.5 / −29.8 | −21.4 / −41.1 | −6.7 | −0.2 |

D's paired TTFT speedups range from 1.050× to 1.109× at 225 and
1.070× to 1.094× at 480. Main decode changes span −2.5 to +1.0 ms.
Both 42-ID TTFT changes are within 0.4 ms, with total changes from
−6.1 to +7.0 ms. D took 2.22–2.34 s to ready in Chrome and 1.83–1.86 s
in Dawn, with first TTFT 174–177 ms. Batch setup was 15 ms in Chrome
and 44–46 ms in Dawn versus 10–11 and 42–43 ms for P. Startup order
is fixed. These observations do not bound cold compilation time on
other devices.

## Correctness and review

The [operator tests](../tests/wide.test.js) exercise every length
through 128 and reject insufficient limits. [Gate](../tests/gate.js)
and [down](../tests/down.js) use independent block decoding and check
guarded tails and partition coverage. [Epilogue](../tests/epilogue.js)
checks the fused RMSNorm and causal attention, split final rotation,
poisoned inactive queries, cache positions through 511 and clamping.

The [scaling suite](../tests/scaling.js) exercises 1, 16, 32, 33, 42,
63–65, 127–129, 224, 225, 255–257, 480 and 511 with subsequent
decode, 512 prefill only and three custom chunks. It compares cache
digests across all layers within each attention schedule. Changing the
online softmax panel changes FP32 rounding. Each schedule also checks
all live final K/V rows against the expanded llama.cpp reference.
On [production](evidence/wide/wide-scaling-3.json.gz) the maximum
row RMS was 0.00418 for keys and 0.00751 for values. D's largest
logit change against A was 0.04479 and maximum vector RMS 0.00974
on both backends. B was exact. The existing mixed limits, high-margin
decisions and free-generation comparisons passed. Direct GGUF
exceptions remain as described in [scaling](scaling.md#correctness-criteria).

Two initial test failures involved the injection harness. Repeated
injection also rejected the pruned recovery, then a stripped control
still requested pruning without its epilogue. The reruns restore the
binding hook on first failure and remove pruning from that separate
control. Both backends discarded all 86 optional allocations before
submission and recovered identical prefill and decode logits. Tests
also cover suffix changes, cancellation and immediate reset.
The [built entry checks](evidence/wide/slabs-entry.json.gz) verify
unforced CLI and demo selection and the same 225-ID continuation.

## Comparison and acceptance

The initial comparison at b4a1029 had three consecutive outside GPU
samples of 194, 216 and 174 ms. Exclude the three 10:43–10:45 UTC
files in the study directory. The [repeat trace](evidence/wide/compare2-activity.json.gz)
has 104 samples with a maximum of 83.01 ms. The [thermal record](evidence/wide/thermal.json)
shows no warnings. The [refreshed comparison](benchmarks.md) reports
160.8 ms Soku vs 179.0 ms WebLLM median TTFT on 3B at 225 IDs.
Checkpoints and quantization differ, so the comparison supplies context
only. Transformers.js 1.5B failed q4 allocation and generated invalid
q4f16 outputs. The 3B graph still failed type checking. Keep N/A and
the [prior archive](evidence/compare/2026-12-28T01-59-52.546Z.json).

Regenerating from the new archive reproduced the Markdown byte for byte.

```sh
npm run bench:report -- artifacts/comparison-2026-12-28T10-47-34.953Z.json artifacts/comparison-2026-12-28T10-48-24.080Z.json artifacts/comparison-2026-12-28T10-49-42.634Z.json
npm run bench:report -- docs/evidence/compare/2026-12-28T10-49-42.634Z.json
node bench/tiles/head-report.js docs/evidence/wide/*-slabs-*.json.gz
```

| Criterion | Evidence |
| --- | --- |
| AC1 | [Correctness](#correctness-and-review), [gate](evidence/wide/gate-operators.json.gz), [down](evidence/wide/down-operators.json.gz), [epilogue](evidence/wide/epilogue-operators.json.gz) and [suite exits](evidence/wide/checks.log) |
| AC2 | [Resident screen](#resident-results), [matched runs](#matched-generation) and [raw schedules, grids and traces](evidence/wide) |
| AC3 | [Decision](#matched-generation), [production verification](#production-verification) and [unforced entry points](evidence/wide/slabs-entry.json.gz) |
| AC4 | [Reproduction](#reproduction), [benchmark archive](evidence/compare/2026-12-28T10-49-42.634Z.json) and [report](benchmarks.md). Hosted CI pending. |

All listed local checks passed on b4a1029, including 81 unit tests.
The log also retains earlier attempts. A paused suite driver recorded
some exit times after the child had finished. Production validation
starts with the build at 10:39 UTC. Only documentation and evidence
changed after this revision. Hold merge until required CI passes on
the submitted head and the PR links the evidence. After complete
merge and Issue closure, check the deployed Pages revision, unforced
3B selection, long prompt, cancellation and a fresh request.
