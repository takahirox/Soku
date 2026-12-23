# Shared RoPE coefficients for #39

## What changes

A uses the [#35 schedule](mixed.md) at the model's width with 64-ID
chunks. B adds only a GPU-generated table. P passes no plan to the loader.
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
node bench/tiles/report.js --rope artifacts/*-rope-*.json
npm ci --ignore-scripts --prefix bench/compare
npm run bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
```

Use a fresh artifacts directory for the report commands or pass the
individual new files. Add `--model 3` to restrict a benchmark or use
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
480-ID submission through queue drain. A fresh short request follows.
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

Measured source `5b958c851f0c2a2abcba3b6d5a2126c70c56cc6f` starts from
main `b5bd67f`. The reference Mac ran Chrome 159.0.8154.113 and Dawn
via webgpu 0.6.2 with llama.cpp bb4caa754. Both backends returned
identical [operator errors](evidence/rope/rope-operator.json). Maximum
absolute error against the independent implementation was below 0.000028
for coefficients and 0.000032 for rotations. All Q and KV output
differences against the original shader were zero.

B matched D on every checked logit and generated the same continuations.
After setup recovery the first counting logits also matched. The following
maxima cover 16 counting steps, 20 additional oracle steps and 14
boundary vectors per size and backend. The boundary reference uses
Soku FP32. High-margin counts are per backend. All 50 greedy decisions
matched the corresponding reference at each size.

| Model and raw checks | Worst mixed RMS | Worst mixed absolute | High-margin matches | Worst counting FP32 absolute vs expanded oracle |
| --- | ---: | ---: | ---: | ---: |
| [0.5B](evidence/rope/rope-scaling-0.5.json) | 0.00465 | 0.02581 | 46/46 | 0.0000865 |
| [1.5B](evidence/rope/rope-scaling-1.5.json) | 0.01089 | 0.04101 | 48/48 | 0.000132 |
| [3B](evidence/rope/rope-scaling-3.json) | 0.00565 | 0.03423 | 45/45 | 0.000332 |

The documented 3B direct-oracle exceptions still apply. The lookup
does not correct existing model mistakes. For example, both 0.5B paths
answered green on the list ending in purple. Both larger models answered
purple. The independent bounds and free-generation checks passed without
changing any tolerance.

## Timing results and decision

**Keep direct trig in production.** The table remains opt-in through
`prefillPlan.ropeTable` for experiments. The measurements are incomplete
and do not establish a practical benefit. [Timing tables and individual
records](rope-results.md) include every completed run. Recreate the
tables from this checkout with the following command.

```sh
node bench/tiles/report.js --rope docs/evidence/rope/*-rope-*.json > docs/rope-results.md
```

Treat these as diagnostic data. Other test or benchmark processes were
active during this session. A further 1.5B run (tag `check`) started
after waiting for idle but another process overlapped it. The short
3B screen also encountered competing work. In particular, the following
3B Chrome figures have **only two paired rounds**.

| IDs | A median TTFT ms | B median TTFT ms | B wins | A total ms | B total ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 225 → 17 | 871.7 | 534.4 | 2/2 | 1359.6 | 1119.3 |
| 480 → 17 | 1216.7 | 1639.3 | 0/2 | 1806.9 | 2366.9 |

The isolated Chrome medians tied at all three sampled ranges, including
3.328 µs for the last 64 positions. The amortized construction median
was 1.792 µs. First-use TTFT went from 388.2 to 701.9 ms, load through
drain from 6169.1 to 8922.3 ms, and median stop latency from 80.7 to
79.1 ms. The differences in load, which performs no table work, and
in unchanged decode illustrate the noise. These data cannot separate
startup effects from interference. For 225 IDs the first B prefill
used 1757 dispatches versus 1756 in A, then both used 1756 with four
submissions. Requested bytes rose from 2038832576 to 2039094720.

On Chrome at 225 IDs, the 0.5B median moved from 87.3 to 80.4 ms in
the first eight-round run and from 76.3 to 93.5 ms on repeat. At
1.5B it moved from 205.1 to 235.7 ms and from 230.9 to 267.1 ms,
then reversed on the additional check. Unforced production used
mixed projections and trig in every completed P trial. All measured
continuations matched across arms and backends. No comparison with
historical timings enters the paired results.

## Blocked checks and retry

Refs #39. Hold merge. The final sources, tests, package and harness
match measured revision `5b958c8`. A temporary native-only diagnostic
at `d370e82` could not compile even the original RMS shader. It produced
no trials and was removed to keep the measured two-backend protocol.

- AC1 and AC2 passed locally at the measured revision. This includes
  both model commands, the build and 47 unit tests, smoke, GPU, real,
  prefill, scaling and mixed suites, and the RoPE checks run per size.
  Later smoke and GPU attempts failed before exercising the change.
- AC3 and AC4 remain open. After screening, the reference Mac stopped
  launching hardware Chrome (SIGABRT, also with a fresh temporary
  directory). Dawn identified Metal but reported that MTLCompilerService
  was unreachable, lookup error 141. The 3B final, repeat and unforced
  production trials are missing. No isolated or startup advantage has
  been established under quiet conditions.
- AC5 remains open. The all-model comparison failed at Chrome launch.
  Regenerating the [previous Series 3 report](benchmarks.md) from
  [its archive](evidence/compare/2026-12-23T02-51-01.523Z.json) reproduced
  it unchanged. Hosted CI and current PR evidence require a published
  head and are pending.

Retry when the pinned Chrome launches and the native GPU suite can
compile shaders on the reference Mac with other GPU work idle. Confirm
the main revision, incorporate any intervening prefill changes, and
rerun the commands above on the committed sources. Repeat the smaller
model comparisons under quiet conditions as well. Check first use,
stop latency, all paths and matched outputs before reconsidering
adoption. Refresh and reproduce Series 3 only after a valid complete
run. Check the Pages demo and benchmark links after merge and closure.
