# Shared RoPE coefficients for #39

## What changes

A uses the [mixed schedule](mixed.md) with 64-ID chunks, [fused QKV
and FFN](combined.md) and the [selected attention path](attention.md)
(tiled shared attention on 3B, original attention on the two smaller
models). On 3B it also uses [direct FP16 stores](precision.md) for the
normalized activations and fused SwiGLU output. B adds only a GPU-generated
table. P passes no plan to the loader.
All paths use the production tokenizer, pinned GGUF, selection, cache,
attention and decode. Neither the FP16 checkpoint nor single-row execution
uses a table. There is no adapter vendor check for the experiment.

The [shader](../src/kernels.js) computes the same FP32 angle in both
paths. A lane owns one NeoX pair. At position p and lane i the angle is
`p * pow(1000000, -i / (headSize / 2))`. B stores one adjacent cosine/sine pair per lane
in a position-major array of vec2f. Neighbouring lanes read contiguous
pairs. This is a single strategy. GPU generation keeps the shader's
pow and trigonometric rounding, avoids a CPU upload and postpones all
work until batching is needed. Reusing each pair for Q and K within the
lane needs no workgroup scratch or barriers.

The [graph](../src/qwen.js) binds one extra read-only storage buffer
across every layer. It checks for six storage bindings, seven total
bindings, full buffer and binding size, and the existing compute limits.
Construction uses 512 groups of 32 or 64 lanes. The table occupies
131072 bytes on 0.5B and 262144 bytes on 1.5B and 3B. Neither load nor
the first request uploads any coefficient bytes. Lazy graph setup
allocates the table and compiles the kernels. One extra dispatch in the
first prefill submission builds it before any lookup. No later request
regenerates it. Insufficient limits skip the table. A healthy-device
setup failure rolls back allocations and retries the same projection
plan with trig. Device loss and submitted-work errors propagate.

At 3B, 225 rows × 36 layers × 16 heads × 64 pairs gives 8294400
logical evaluations of each of pow, cos and sin in A. B replaces these
with the same number of eight-byte reads and generates 32768 pairs
once. These are source-level counts. Cache traffic, instruction lowering
and physical bandwidth were not measured.

## Reproduction

Use the [reference Mac and oracle build](scaling.md#run-the-checks),
including compilation of tests/reference.cpp. Start from a committed
source tree and use the pinned Node, npm and Chrome versions.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run test:smoke
npm run test:gpu
npm run models
npm run models -- 1.5b 3b
npm run test:real
npm run test:prefill
npm run test:scaling
npm run test:mixed
npm run test:rope
npm run bench:rope -- --mode screen
npm run bench:rope -- --mode final
npm run bench:rope -- --mode final --tag repeat
npm run bench:rope -- --mode production
npm run bench:rope -- --mode final --tag check --model 3
node bench/tiles/report.js --rope artifacts/*-rope-*.json
npm ci --ignore-scripts --prefix bench/compare
npm run bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
```

Use a fresh artifacts directory for the report commands or pass the
individual new files. For the recorded RoPE runs, invoke each all-model command
separately with `--model 3`, `--model 1.5` and `--model 0.5` in that order
so an interrupted measurement can be repeated by size. The extra
`check` run covers 3B only. Use
`npm run test:rope -- 3` for one model after the operator checks.
The [Series 3 protocol](scaling.md#series-3-protocol) is unchanged.

## Verification and measurement

The [operator test](../tests/rope-operator.js) checks every position
against an independent CPU implementation using double-precision
frequencies. It compares all coefficients and rotated Q and K using
the existing operator tolerance of 0.0002 × (1 + |expected|), V exactly,
and all outputs exactly against trig, including untouched cache slots
after partial chunks. It runs on Chrome and Dawn for all three geometries.

The [real-model check](../tests/scaling.js) retains the [FP32
criteria](scaling.md#correctness-criteria) including the two documented
3B exceptions and the [mixed criteria](mixed.md#acceptance-fixed-before-screening).
F exercises the lookup with FP32 projections. D is unforced production.
B must additionally equal D on every finite logit for counting, five
diverse prompts and both prefill and cached decode at 33, 63, 64, 65,
225, 480 and 511 prompt IDs. The test checks free generation, changes
later rows to detect prefix leaks, cancels and restarts, and injects a
lookup setup failure alongside the existing projection recovery tests.

The [runner](../bench/tiles/workload.js) uses the [#35 timing
boundaries](mixed.md#measurement-boundaries). It checks prompt IDs,
budgets, continuations, dispatch labels, setup count, selected geometry
and fallback on both backends. Each arm gets a separate verified load,
a first 225-ID request and one warmup per workload. Two screening rounds
precede separate eight-round measurements with balanced order. All
requests start at position zero. Stop time spans abort after the first
480-ID submission through queue drain. Each run alternates arm order
for 24 stop pairs. A fresh short request follows.
Requested bytes exclude timing diagnostics. Setup includes compilation
through queue drain. First-use TTFT includes lazy setup and construction.
Load order can affect cache warmth, so individual startup observations
are descriptive.

After generation, time a resident layer's rotation at starts 0, 192
and 448 with 42, 33 and 64 rows respectively. Also time table construction
alone. Each sample divides a pass of 512 dispatches by 512. Discard
one warmup and keep seven samples. Use GPU pass timestamps if available,
otherwise time encoding through queue completion on a drained queue.
These measurements include repeated in-place rotation on scratch data.
They do not include any request readback or represent end-to-end savings.

## Correctness results

Measured source `fb24b186ec25c587b2eec0c205a776ad0152b896` starts from
main `cb48510`. The reference Mac ran Chrome 159.0.8154.113 and Dawn
via webgpu 0.6.2 with llama.cpp bb4caa754. Both backends returned
identical [operator errors](evidence/rope/rope-operator.json). Maximum
absolute error against the independent implementation was below 0.000028
for coefficients and 0.000032 for rotations. All Q and KV output
differences against the original shader were zero.

B matched D on every checked logit and generated the same continuations.
After setup recovery the first counting logits also matched. For each
backend, sum B's 16 counting errors, the comparisons across its five
quality prompts and the 14 boundary vectors (prefill and decode at seven
lengths). The arithmetic answer ends after three tokens on both larger
models, so they have 19 additional steps and 49 decisions. The 0.5B
model has 20 additional steps and 50 decisions. The boundary reference
is Soku FP32. The test prints these counts for each backend.

| Model and raw checks | Worst mixed RMS | Worst mixed absolute | Greedy matches | High-margin matches | Worst counting FP32 absolute vs expanded oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0.5B](evidence/rope/rope-scaling-0.5.json) | 0.00465 | 0.02581 | 50/50 | 46/46 | 0.0000865 |
| [1.5B](evidence/rope/rope-scaling-1.5.json) | 0.01089 | 0.04101 | 49/49 | 48/48 | 0.000132 |
| [3B](evidence/rope/rope-scaling-3.json) | 0.00808 | 0.04235 | 49/49 | 45/45 | 0.000332 |

The documented 3B direct-oracle exceptions still apply. The lookup
does not correct existing model mistakes. For example, both 0.5B paths
answered green on the list ending in purple. Both larger models answered
purple. The independent bounds and free-generation checks passed without
changing any tolerance.

## Timing results and decision

**Keep direct trig in production.** The lookup stays opt-in through
`prefillPlan.ropeTable`. At 225 IDs, lookup won half the Chrome pairs.
At 480 IDs, its modest Chrome gain came with slower Dawn requests in
all three sets of paired medians. There is no demonstrated benefit
across both backends that justifies switching the shared path.

The [full tables](rope-results.md) link every individual record, including
screening, first use, stops and unforced production. Each final run
has eight balanced pairs per workload. We repeated every size and ran
an extra 3B check because the long-prompt results differed by backend.
We waited for other GPU jobs to finish and checked for concurrent test
and benchmark processes every five seconds. No overlap was detected in
the retained runs. The [earlier diagnostic runs](evidence/rope/initial/)
predate the current baseline and are excluded. Reproduce the tables with

```sh
node bench/tiles/report.js --rope docs/evidence/rope/*-rope-*.json > docs/rope-results.md
```

### 3B paired results

These are median differences in milliseconds **within pairs**, B minus A.
Negative values favor lookup. Each row pools the 24 final pairs from
`run`, `repeat` and `check`. The full tables also give each arm's medians
and ranges separately. Screening and production controls are excluded.

| Backend | IDs | First ID difference | B wins | Total difference | B wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Chrome | 225 → 17 | −0.39 | 12/24 | −2.49 | 13/24 |
| Chrome | 480 → 17 | −4.33 | 16/24 | −5.10 | 17/24 |
| Dawn | 225 → 17 | −5.24 | 15/24 | −6.32 | 14/24 |
| Dawn | 480 → 17 | +2.15 | 9/24 | +11.37 | 7/24 |

At 480 IDs the three paired Chrome TTFT medians were −0.59, −5.17
and −6.76 ms. On Dawn they were +0.76, +8.19 and +11.56 ms. The
corresponding Dawn total differences were +16.81, +7.64 and +6.97 ms.
Decode still uses the original shader. Its variation explains part of
the total spread, including a +10.18 ms paired decode difference in
the first Dawn run. The two short prompts and smaller sizes showed
little consistent improvement. For example, on Chrome at 480 IDs B
won 6/16 on 0.5B and 5/16 on 1.5B.

### Operator, startup and stop costs

GPU timestamps on Chrome for the last 64 positions gave A/B medians
of 3.584/3.200, 3.456/3.328 and 3.328/3.200 µs per layer. Construction
alone took 1.664 µs by median in all three runs. The first 225-ID
request used 1,181 prefill dispatches in B and 1,180 in A. Both used
four submissions and 1,180 dispatches thereafter. Requested GPU bytes
rose from 2,034,343,360 to 2,034,605,504. RoPE uses no workgroup
scratch. The largest projection uses 6,144 bytes and 3B attention
uses 8,704 bytes on both paths.

First-use Chrome TTFT at 225 IDs was 252.9/245.1, 254.0/245.3 and
251.6/243.2 ms for A/B, including lazy setup. Load through drain
ranged from 2,361 to 2,669 ms for A and 2,207 to 2,420 ms for B.
A loaded first, and neither path builds the table at load. Unforced
production also had a lower first-use TTFT than A (245.9 vs 251.9 ms)
with identical trig code. These samples show no clear startup penalty
and cannot establish a startup gain. Median stop latency differed by
less than 0.35 ms between A and B in each 3B Chrome final run.

### Production and validation

Unforced P selected fused mixed projections and trig at all sizes,
with tiled attention and direct FP16 stores on 3B only. No fallback
occurred in timing trials. At 225 and 480 IDs, P won 4/8 Chrome
first-ID pairs each on 3B. All arms and backends matched continuations
across the 688 timed pairs, including screening and production. The
26 records also contain 624 paired aborts and successful fresh requests.

Both clean installs, both model verification commands, the build,
53 unit tests, smoke, GPU, real-model, prefill, scaling, mixed and RoPE
checks passed locally on the measured source. The [Series 3 refresh](benchmarks.md)
reproduced byte for byte from the [new archive](evidence/compare/2026-12-23T10-27-33.357Z.json).
Soku and wllama matched on every fixture. Transformers.js retained N/A
for invalid 1.5B fallback output after a q4 allocation failure and for
a 3B type mismatch. Compared with the [previous archive](evidence/compare/2026-12-23T09-28-32.073Z.json),
Soku's 225-ID median first-ID latency moved from 49.0 to 47.8 ms on 0.5B,
141.8 to 146.8 ms on 1.5B and 288.9 to 234.2 ms on 3B. Both revisions
use direct trig. These separate runs do not measure the lookup effect.
