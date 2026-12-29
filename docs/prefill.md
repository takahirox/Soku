# Q4 prompt prefill on WebGPU

The [3B tile study](wide.md) selects 64-row FFN tiles for full multiples
of 64, and paired 32-key attention for slabs with at least 64 live rows.
Shorter slabs retain 16-key attention. The last-layer suffix still
computes one query.

The [projection study](refine.md#repeated-generation) selects 32-row ×
32-channel × 64-depth FP32 FMA tiles for combined QKV, final-layer
KV and attention output on 3B slabs with at least 64 live rows.
The final single query and shorter slabs use the original kernels.
If limits or healthy setup prevent these tiles, retry the previous
pruned graph at the same capacity. The 128-row FFN tiles and mixed
prefixes remain experimental.

Optimized mixed 3B Q4_0 prefill defaults to **128 IDs per submission**
in both the CLI and web demo. A 225-ID prompt runs 128 + 97 rows, a
480-ID prompt runs 128 + 128 + 128 + 96, and a 42-ID prompt uses just
42 rows. Smaller Q4 models retain 64. FP16 remains serial.

On the [optimized 3B path](panels.md), the final layer caches every
prompt row but computes only the last query and its remaining projections.
Earlier layers still process all live rows. The shared FFN weight panel
experiments remain opt-in. See [production checks](panels.md#decision-and-verification).

The [production decision](slabs.md#production-default-for-63) accepts
7,307,520 extra requested GPU bytes per model and about 42–61 ms
additional cancellation drain in the [three qualifying sessions](slabs.md#independent-validation)
in exchange for earlier first IDs and lower total latency on long prompts.
The original workgroup ordering remains in use. The earlier studies below
give results for the graph and capacity measured at each revision.

The [epilogue study](epilogue.md) selected a 128-lane fused down
reduction and next-layer RMSNorm for 3B. Tiled attention now writes
FP16 directly for its projection. KV remains FP32. For 225 IDs this
removed 140 dispatches over four 64-row submissions. At 128 rows
it removes 70 over two submissions.

The [adaptive attention study](head.md) compares per-slab switching
with tiled and subgroup-only prefill. Selection uses the absolute
end position and live row count before encoding the layer loop.

The [subgroup study](subgroups.md) measures changes to reductions,
attention and Q4 activation sharing against the full #51 graph.

The [3B gate and tail study](gate.md) selected unsplit FP32 FMA with
8 or 16 row tiles for short remainders. At 225 IDs the pair computes
225 rows across two submissions, saving 31 rows of arithmetic.

For 3B, [register-blocked FP32 FMA and split-K](down.md) now
accelerate the batched FFN down projection. Every slab uses the
same 16 × 32 output tile and eight K partitions, including short final
slabs. The following studies describe the earlier defaults and controls.

The [3B reuse study](reuse.md) compares packed Q4 weights and cross-head
KV reuse independently and together on the fused graph.

See [batched QKV and FFN fusion](combined.md) for the current default
and [mixed precision](mixed.md) for projection geometry. The [FP32 experiments](#large-model-experiment-for-33)
established the 64-ID chunk and fallback schedule. The original serial
versus batch experiment below remains an FP32 control.

On the fused mixed 3B path, [tiled attention](attention.md) shares KV
panels across four query rows and shares softmax weights within each row.
The 480-ID trials motivated this choice. The 0.5B and 1.5B paths keep
the original attention shader, as do FP32 fallback and serial decode.

The [RoPE experiment](rope.md) keeps the selected projections, attention,
[activation storage](precision.md) and chunk sizes fixed while comparing
the original trigonometry with a shared FP32 table.
The first batched request includes any table setup and construction.

The [product study](products.md) holds these production kernels fixed
while varying arithmetic inside the three fused or down projections.

## Reproduce

Use the [quickstart prerequisites](../README.md#quickstart), Chrome and a
hardware WebGPU adapter. From a clean revision run the following commands.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run models
npm run test:gpu
npm run test:prefill
npm run bench:prefill -- --probe
npm run bench:prefill
npm run bench:prefill -- --repeat
```

The [runner](../bench/prefill/run.js) bundles one [workload](../bench/prefill/workload.js)
for Node/Dawn and Chrome. A [test-only override](../bench/prefill/prepare.js)
runs the shared loader twice, once with original GGUF and once with split
weights. It preserves the adapter report. Production builds keep the
[layout selector](layout.md). Both checks require hardware. The benchmark
also requires committed sources. Keep the machine idle and use the same
physical GPU for both runtimes. The output files are
`artifacts/{verify-prefill,probe,prefill,repeat}-{gguf,split}-{native,chrome}.json`.

## Execution and memory

[Generation](../src/model.js) accepts `prefill` modes `auto`, `serial` and
`batch`. The latter two are controls for tests and measurements. A Q4 model
with sufficient limits exposes `prefill(ids, signal, chunkSize)`, which
starts at position zero and returns one vector of logits. Both runtimes
use [the same graph](../src/qwen.js) for each layer, with shared weights,
cache, step uniform and output projection.

Automatic mode selects batch from **16 formatted prompt IDs** for both
Q4_0 layouts. The [short-prompt measurements](#short-prompt-decision-for-29)
include the first request on each model. A missing or redacted GPU name
leaves the original GGUF path eligible. Shorter prompts and FP16 stay serial. The backend checks
the model's attention lane count, five storage bindings, dispatch grid,
workgroup storage and every buffer size. It reserves support for the
four-token, 32-row fallback (8 KiB of shared storage). If the 64-row
activation bindings exceed device limits, or dimensions do not support
32-channel tiles, use that fallback. If the original graph cannot fit,
use serial. A device unable to run serial cannot load the model.

When `shader-f16` is available, production uses the [per-shape schedule](mixed.md#screening-results)
with FP16 workgroup tiles and FP32 dot products. On fused 3B prefill,
[direct FP16 stores](precision.md) halve the normalized and activated
slabs without conversion dispatches. Check `batchPlan.precision.norm`
and `batchPlan.precision.gate` for those stores. When `precision` is
absent the graph keeps FP32 slabs. A failed direct setup first retries
the fused mixed plan with FP32 storage on a healthy device.
The selected 3B plan also reports `batchPlan.epilogue.lanes` (128)
and `batchPlan.epilogue.output` (true). It prepares both graphs at
load. If 128 exceeds limits or setup fails on a healthy device, the
loader discards any partial pair and retries the same fused graph at
64 with the uploaded weights. If that also fails, it rebuilds serial
before submission. The next batch request tries split-K with a separate
RMSNorm and FP32 attention output. Inspect `epilogueFallback` on the
generation result for the reason. `batchPlan.capacity` gives the actual
allocation and `batchPlan.chunk` the effective limit per submission.
An explicit load plan replaces the default. A smaller `chunkSize` on
a request leaves the allocation intact.
Inspect `batchPlan.shapes` for the effective geometry of each projection.
When `batchPlan.qkv` is true, three groups of channels share a dispatch.
When `batchPlan.ffn` is `swiglu`, gate and up share one input panel and
only the final activation reaches storage. Insufficient binding limits
or failed combined setup on a healthy device retain separate mixed
projections. Without half support or after failed mixed setup, use the
16-token × 32-channel FP32 schedule when it fits. Request `prefillPlan: { tile: 16, capacity: 64 }` to force this control.

Before the first submission, validation, allocation or internal setup
errors roll back new buffers, byte counts and pipelines. A healthy
device can retry separate projections and then the FP32 graph. If recovery fails, automatic mode records
`prefillFallback` and replays serially from zero. Forced batch propagates
that failure. Device loss, invalid requests and execution errors propagate.
Generation reports the actual `batchPlan` and any `batchFallback`.
For controlled measurements, pass `prefillPlan: { tile: 4, capacity: 32 }`
to `load` for the original graph.

* Each submission handles up to the effective chunk size. Five gather dispatches select
  embedding shards. RMSNorm, RoPE, attention and standalone SwiGLU
  run on live rows. Fused SwiGLU runs on the padded projection tile.
  The [blocked kernel](#kernel-and-correctness) rounds only projections to
  whole tiles. Up to 31 unused rows stay within allocated scratch and
  never enter KV or attention.
* RoPE uses the chunk start plus the local row. A separate dispatch writes
  rotated keys and unrotated values to absolute cache slots before GQA.
  A query at t computes scores, maximum and softmax over 0 through t,
  including earlier chunks. The final chunk copies only its last residual
  to the serial output norm and Q8 or Q6_K head. Decode starts at the prompt length.
  A fresh prompt overwrites its visible prefix, including after cancellation.
* Separate scratch costs `capacity × (4 × width + 2 × KV width + 2 × hidden + 1) × 4`
  bytes including IDs. At 64 rows this is 3,473,664 bytes for 0.5B,
  6,291,712 for 1.5B and 7,864,576 for 3B. Fused SwiGLU removes one hidden slab, leaving
  2,228,480, 3,997,952 and 5,046,528 bytes respectively with FP32 slabs.
  For optimized 3B at 64 rows, subtract 262,144 bytes each for normalized
  and attention output and 1,409,024 bytes for gate output. Add 4,194,304
  bytes for split-K partials, giving 7,307,520 bytes of batch scratch.
  The 128-row default doubles this to 14,615,040 bytes including 8 MiB
  of partials. Upload only live IDs and an eight-byte uniform.
  Stop is checked between completed chunks. Synchronous setup can delay
  event handling.

## Correctness protocol

Run `npm run test:epilogue` after building the [reference oracle](scaling.md#run-the-checks)
for the selected 3B path, independent storage factors and rollback.

Run `npm run test:combined` for both fused operators, the real-model
comparisons with separate panels and setup recovery.
Run `npm run test:mixed` for the [mixed-precision limits and oracle checks](mixed.md#accuracy-results)
including both fallback cases. The FP32 control retains all checks below.

Packed gathers must match exactly. The [operator suite](../tests/operators.js)
uses independent FP32 references and the existing finite error bound
`abs(actual - ref) <= 2e-4 * (1 + abs(ref))` for contraction, reduction
and shader math, including an absolute floor near zero. It changes the last
input of a chunk and requires identical earlier attention outputs. The
real-model check uses the same bound for every logit despite changes in FP32
summation order. It requires exact greedy IDs, compares cached
steps with identical feedback at chunk sizes 13, 32 and 64, checks the pinned
[llama.cpp decisions](../tests/oracle.json) above one logit of margin at
matching prefixes, and exercises stop, reset, EOS, invalid inputs and
the 511 + 1 budget boundary.

For 42, 225 and 480 IDs, automatic generation must dispatch the expected
gathers and tiled projections and match serial decode. A separate pass
feeds the pinned llama.cpp continuation to check every high-margin
decision, even after a low-margin disagreement. See the [oracle rebuild
instructions](validation.md#numerical-tests-and-oracle). The test injects
a gather setup failure with a previous prefix in KV, checks rollback and
serial replay, then exercises batch again. After interrupting a 480-ID
request it checks that a fresh 42-ID request uses one submission and matches its
serial reference. The suite checks the default path at 15, 16 and 32 IDs.
[Unit tests](../tests/prefill.test.js) simulate NVIDIA, AMD,
Intel, Apple and unknown or redacted identities to check selection policy.
Only real adapter runs provide correctness or timing evidence for a GPU.

## Large-model experiment for #33

[All paired results and raw records](tiles.md) include the Series 3 counting
prompts at 42 → 17, 42 → 49 and 225 → 17, plus 480 → 17 with 255 additional
` apple` tokens. The primary comparison is Chrome 3B at 225 → 17. Every
request starts at position zero. All arms must match every formatted ID
and every generated ID for the entire budget, including Dawn. Each model
load verifies the pinned GGUF. The GPU selects the greedy ID after the
last prompt position and after each subsequent decode.

### Reproduce the experiment

Follow the [scaling prerequisites](scaling.md#run-the-checks) including
the reference executable and both model commands. Use a committed tree
and an idle reference machine. The runs here used the M4 Max, macOS
27.2.1, Chrome 159.0.8154.113, Node 26.12.1 and Dawn via webgpu 0.6.2.
One physical adapter ran both backends with the production split layout.
No other hardware was timed.

```sh
npm run test:gpu
npm run bench:tiles -- --tag screen
npm run test:scaling -- --tiles 16 64
npm run bench:tiles -- --mode final --tile 16 --chunk 64
npm run bench:tiles -- --mode production
node bench/tiles/report.js artifacts/screen-*.json artifacts/run-final-*.json artifacts/run-production-*.json
```

Use `--model 3`, `--model 1.5` or `--model 0.5` with the benchmark for one
size, and a new `--tag` for repeats. To regenerate the archived tables,
run `node bench/tiles/report.js docs/evidence/tiles/*.json > docs/tiles.md`.
Each file records the exact revision and source tree. Recheck changes
with `git diff <revision> HEAD -- src bench/tiles tests/scaling.js`.

* A uses the original four-token kernel and 32 rows. B changes only the
  kernel. C increases only capacity. D combines both. P omits the override
  and records the plan actually dispatched. The two screens rotate starting
  arms over four tile rounds and five capacity rounds, each with its own A.
  Finalists and production run eight rounds with rotations and reversals,
  equally often in every position. Compare within a round and workload.
  JSON includes paired differences, candidate minus A, and wins.
* Each arm has its own device and model. Each stays resident during the
  comparison. Load through queue drain includes reading a local file,
  verification, upload and setup. Setup starts at kernel preparation.
  First use is one separate 225-ID request per arm with lazy setup, before
  warming every workload. OS and driver caches may persist. First use is
  descriptive, with no claim of statistically distinct compilation costs.
* TTFT starts before tokenization and ends at the first ID. Prefill spans
  prompt processing through readback after selector setup. Decode runs from
  first to last sampled ID. Total includes streaming and return. The stop
  probe requests cancellation just after the first submission of a warm
  480-ID request and times through queue drain three times. It excludes UI
  scheduling and initial setup. The next 42-ID request must match the
  original. Requested buffer sizes exclude driver overhead, other resident
  arms and isolated timing resources.
* Isolated layer-zero passes run after generation with the live bindings.
  Measure 32 rows on Q, K, attention output, gate and down projections.
  Each pass repeats one dispatch 16 times, dividing elapsed time by 16.
  Discard one warmup and retain seven observations. Use pass timestamp
  queries when available. Otherwise drain before encoding and time through
  queue completion. These are repeated dispatch costs with hot buffers.
  They do not measure physical memory bandwidth.
* The first 0.5B exploratory screen overlapped another GPU check. Only the
  isolated repeat is included. For the screens at `280fac3`, the reset
  observation's mutable dispatch map also counted 640 subsequent isolated
  calls. The report checks this separately. The 1.5B Chrome chunk bundle
  already included the snapshot fix from `62d0da9` when built during that
  run. The timed records and inference code were unaffected.

### Kernel and correctness

The [blocked shader](../src/q4.js) uses 64 lanes, 32 channels and K = 32.
The group loads a panel of activations and expands the existing packed
words and scales into shared FP32 vectors. Each lane accumulates four
channels for one, two or four rows. A barrier protects each completed
panel and a second protects readers before overwriting it. An 8, 16 or
32 token tile therefore has 4, 8 or 16 scalar accumulators per lane and
uses 5,120, 6,144 or 8,192 bytes of group storage. Workgroup storage and
register demand can affect occupancy. The measurements do not identify
the limiting hardware resource. K advances in four-element dot products,
changing the summation order. All activations and sums stay FP32.

[Operator tests](../tests/operators.js) check both layouts at every distinct
projection shape against the old kernel and sample independently decoded
CPU dots on boundary rows and channels. The [scaling test](../tests/scaling.js)
compares every logit at 16 matching prefixes to both llama.cpp paths,
serial and A, using the [existing bounds](scaling.md#correctness-criteria)
including the two documented direct-control exceptions. It checks greedy
decisions above one logit of margin on both controls. Additional prefixes
of 33, 63, 64, 65, 225, 480 and 511 IDs test cached decode, including the
last available slot. A changed suffix must leave an earlier recomputed
prediction identical. An injected gather setup failure exercises rollback
to A on a healthy device.

The [0.5B](evidence/tiles-scaling-0.5.json), [1.5B](evidence/tiles-scaling-1.5.json)
and [3B](evidence/tiles-scaling-3.json) records cover Chrome and Dawn.
Maximum absolute FP32 errors across the comparison were 0.000087,
0.000134 and 0.000332 respectively, rounded up. C matched A exactly.
B and D differed from A by at most 0.000155 across counting and boundary
checks. The limit remains 0.001.

### Decision

The #33 FP32 study selected **16 tokens × 32 channels with up to 64 IDs
per submission** for batched Q4 on all three sizes. The data favor the
combination. The 16-token kernel alone lost all eight 0.5B Chrome
pairs at 225 IDs.
Larger chunks alone gave inconsistent 3B gains. Together they won all
eight TTFT pairs for every size, workload and backend. This is an
end-to-end interaction. The timings cannot separate dispatch, cache,
occupancy and scheduling effects.

The 3B Chrome screen put 8, 16 and 32 rows at 721, 619 and 680 ms to
first ID versus 895 ms for A. The 32-row tile won on isolated FFN gate
but lost to 16 on down and on the full prompt. The separate 32, 64,
128, 256 and 512 capacity screen gave 873, 826, 819, 793 and 818 ms.
Median stop rose from 127 to 238, 456, 942 and 1,770 ms. Advance 64 as
the smallest increase that halves submissions for 225 IDs. With the
16-token kernel it also kept typical stop time close to the original.

These are 3B Chrome results from the eight matched rounds at
`7ee2781`. The two screens used different rounds. All values are ms.

| Arm | 225 first ID | 225 decode | 225 total | 480 first ID | 42 first ID | 225 first use | Stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 816.9 | 255.4 | 1070.2 | 1744.7 | 160.4 | 716.5 | 111.4 |
| B | 544.8 | 242.9 | 788.4 | 1049.5 | 134.4 | 505.8 | 76.8 |
| C | 802.6 | 264.2 | 1066.8 | 1698.6 | 146.3 | 666.2 | 212.3 |
| D | 417.6 | 252.6 | 670.7 | 789.9 | 94.2 | 343.7 | 97.8 |

On 3B Chrome, D reduced prompt submissions from 8 to 4 and dispatches
from 3,504 to 1,756. Requested bytes rose from 2,034,900,288 to
2,038,832,576. Isolated 32-row FFN gate fell from 1.0813 to 0.3072 ms,
down from 1.0117 to 0.6554 and Q from 0.2171 to 0.1106. Narrow K rose
from 0.0287 to 0.1024. On Dawn the primary TTFT moved from 864.8 to
418.7 ms. Chrome 1.5B moved from 413.3 to 211.2 and 0.5B from 117.4
to 73.2. For 0.5B Chrome the median drain grew from 15.2 to 17.5 ms.
On Dawn the 3B D stop range reached 182.2 ms. Single-submission stop
remains a scheduling bound, with no hard wall-clock guarantee.

### Production repeat and validation

The [production runs](tiles.md) at
`50c57be2b3614200d84afbcde39c5c7fb355ecdb` compared A with the default
on fresh models. P dispatched the 16 × 32 tile and 64-row graph on
every workload with no fallback. These are median times in ms for
225 → 17. Each row summarizes eight pairs. Stop uses the separate 480-ID probe.

| Runtime | Model | A first ID | P first ID | A total | P total | A stop | P stop |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | 3B | 871.9 | 400.4 | 1135.7 | 662.8 | 101.0 | 98.1 |
| Dawn | 3B | 855.1 | 399.5 | 1129.5 | 670.4 | 100.8 | 86.5 |
| Chrome | 1.5B | 392.5 | 200.0 | 568.4 | 371.4 | 50.0 | 52.3 |
| Dawn | 1.5B | 384.7 | 200.0 | 569.2 | 374.0 | 47.6 | 49.6 |
| Chrome | 0.5B | 119.1 | 74.7 | 206.0 | 161.1 | 14.9 | 18.4 |
| Dawn | 0.5B | 125.9 | 81.5 | 218.6 | 172.0 | 14.4 | 18.0 |

Chrome 3B prefill used four submissions. First-use TTFT fell from 720.1
to 348.8 ms. Warm decode took 265.8 / 259.9 ms. The 480-ID first ID
fell from 1829.1 to 848.0 ms and the 42-ID first ID from 155.1 to 86.4.
The smaller models incur extra scratch and several milliseconds of stop
latency. On 0.5B Dawn at 42 → 49, D won only four total-time pairs.
In the production repeat P won six. The median paired decode increase
shrank from 6.35 to 3.0 ms. The same single-row kernels run with the
same IDs. Scheduling variability remains, and the shorter prefill
does not guarantee faster completion on every request.

At this revision the clean install, build, 44 unit tests, smoke, GPU,
model hash checks, real integration, prefill and both scaling commands
passed locally. Production verification includes full logits on
[0.5B](evidence/prefill/large/scaling-0.5.json),
[1.5B](evidence/prefill/large/scaling-1.5.json) and
[3B](evidence/prefill/large/scaling-3.json). The broader 0.5B suite
covers Chrome [GGUF](evidence/prefill/large/verify-prefill-gguf-chrome.json)
and [split](evidence/prefill/large/verify-prefill-split-chrome.json),
and Dawn [GGUF](evidence/prefill/large/verify-prefill-gguf-native.json)
and [split](evidence/prefill/large/verify-prefill-split-native.json).
The [Series 3 comparison](benchmarks.md) uses separate trials and
different engine formats. On 3B at 225 → 17 the refreshed medians to
first ID were 459.3 ms for Soku and 279.3 ms for WebLLM. WebLLM finished
earlier overall. Compare A and P above to isolate the Soku changes.
The [new archive](evidence/compare/2026-12-22T09-58-47.853Z.json)
regenerates the table exactly. Only documentation, raw evidence and
a return link in the tile report renderer changed after measurement.

## Short-prompt decision for #29

Keep the 32-row graph lazy. Use it automatically from 16 IDs on
compatible devices. This includes every ordinary chat prompt. The change
affects prompt processing only. Both paths use the same selector, Q8 head,
KV layout and fused single-row FFN during decode.

### Protocol

All runs used the verified Q4_0 checkpoint on the reference M4 Max,
macOS 27.2.1 (26B131), Chrome 159.0.8154.108 and Node 26.12.1 with
webgpu 0.6.2 (Dawn). Both runtimes reported non-fallback Apple Metal.
One physical GPU was available. The cutoff is a shared default, with
no performance claim for other hardware.

* Run the counting prompt first. Keep 512 context slots, temperature
  zero, seed 42, the production GPU greedy selector and 16 generated
  IDs. Require complete matching ID sequences and streamed text across
  all arms and repeats for each input. Check the counting oracle.
* The shortest chat cases are “Hello” (30 IDs) and “Hello there!” (32).
  Use the pinned counting request (42), prepend repeated “Hi ” for
  64, 128 and 224, and use the tag controls below for 225 and 480.
  Check lengths **after** tokenization. For smaller sizes only, substitute
  valid raw digit and comma IDs from `1,2,3,...` for the tokenizer result
  in the benchmark. Those runs isolate the crossover, with no chat
  formatting or BPE cost. Production inputs and limits are unchanged.
* Alternate batch-first and serial-first for seven pairs per length.
  Each arm gets a fresh device and model, including local file read,
  SHA-256 verification, parse, upload, setup and queue drain. Generate
  twice from position zero on that model. The second call reuses
  pipelines and allocations. Driver and filesystem caches can persist
  across loads. A fresh device does not guarantee a cold shader cache.
* TTFT starts before tokenization and ends at first sampled ID. Prefill
  includes any lazy batch setup through first readback. Decode measures
  the next 15 intervals. Total includes streaming through return.
  Add each arm's load time to its TTFT or total **before** summarizing
  to estimate immediate load-to-ID or load-to-completion, excluding
  network download, user delay and benchmark checks.
* `setupMs` covers the end of load from kernel preparation through drain.
  `batchSetupMs` measures lazy graph construction including error scopes.
  `pipelineMs` sums synchronous cache misses (shader module, pipeline and
  first binding, including the selector). `firstSubmitMs` covers command
  buffer finish and the first queue submission. These intervals overlap
  other measurements. Deferred compilation and GPU work are visible in
  TTFT, with no extra fence or isolated GPU compiler timer.
* Raw records include every input, output, order, timing, operation count
  and requested allocation. Summaries give min, median, max and paired
  batch wins. The stop probe aborts just after submission one and times
  through drain. It excludes UI scheduling and time spent before submit.

### Selecting a threshold

The forced-path probe (`--probe`) at `b4e8e8967faccd55d481624396d2a5fa78b8fb11`
used the original production sources. Entries are fresh median TTFT
in ms, serial / batch.

| Runtime and raw probe | 1 ID | 4 IDs | 8 IDs | 30 IDs | 42 IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Dawn GGUF](evidence/prefill/short/probe-gguf-native.json) | 12.8 / 24.6 | 21.6 / 24.8 | 32.9 / 28.6 | 94.1 / 37.1 | 125.8 / 43.6 |
| [Dawn split](evidence/prefill/short/probe-split-native.json) | 11.3 / 24.7 | 22.4 / 23.2 | 30.6 / 27.2 | 81.5 / 39.5 | 110.6 / 44.0 |
| [Chrome GGUF](evidence/prefill/short/probe-gguf-chrome.json) | 11.6 / 15.9 | 22.8 / 18.4 | 32.2 / 18.5 | 92.3 / 20.7 | 124.3 / 36.0 |
| [Chrome split](evidence/prefill/short/probe-split-chrome.json) | 10.5 / 16.5 | 19.2 / 17.4 | 27.8 / 19.3 | 80.8 / 28.2 | 106.5 / 37.5 |

Always batching lost at one ID even warm. At two IDs the warmed
graph won 26/28 pairs, but fresh batch won only 3/28. At four, Chrome
favored fresh batch while Dawn favored serial. Eight was the first
tested length to win every fresh pair in all four configurations.

The full sweep (`npm run bench:prefill`) tested an eight-ID cutoff at
`39a7437ffbc4d95eeecddf98cc4a267f70bcb86a`. In the sweep and repeat,
one arm uses the production default and the other forces the opposite
path. An eight-ID cutoff improved TTFT but missed a first-use cost
on Dawn. At eight raw IDs, median GGUF decode fell from 283.9 to
236.0 IDs/s and split from 319.7 to 273.5. Median time to finish
16 IDs rose from 84.7 to 89.1 ms and 76.6 to 80.6 ms respectively.
The earlier forced-path probe also showed this regression (92.2 to
99.8 ms and 81.4 to 89.6 ms). The same decode kernels execute after
either prefill. Only serial prefill exercises the single-row layer
body before the first ID.

At 16 IDs both native layouts improved TTFT and completion time in
all seven pairs. Select 16 as the first sampled length with a consistent
benefit on both measures. A readiness-dependent lower cutoff could help
some synthetic requests but cannot change the path of a formatted chat
request. Lazy setup already won every fresh 30- and 42-ID TTFT pair in
the probe. Eager setup would force allocation and pipeline work on loads
without generation. No work was moved to load.

The final repeat (`--repeat`) at
`2e49d19e88771a4ab91b109b4bc2a1d5ba8460e1` measures 8, 15, 16, 30,
32, 42, 64 and 128 IDs with the 16-ID cutoff and records each ID
delivery time. The only production difference from the sweep is
the threshold. Of the sweep inputs, only the eight-ID probe changed
path. The full command now includes 15 IDs and uses the final cutoff.

### Full sweep and first use

Across the nine lengths from 16 through 480 IDs, batch won all 252
fresh and all 252 warm TTFT pairs. All paths, layouts and runtimes
returned the same 16 output IDs and text for each fixture. These are
the 42-ID medians in ms, serial / batch, with the fresh batch range.

| Raw sweep | Fresh TTFT | Warm TTFT | Load | Load to first ID | Load to completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Dawn GGUF](evidence/prefill/short/sweep/prefill-gguf-native.json) | 122.4 / 39.1 [37.6–43.8] | 110.5 / 18.7 | 328.0 / 316.2 | 450.1 / 355.3 | 506.9 / 411.2 |
| [Dawn split](evidence/prefill/short/sweep/prefill-split-native.json) | 106.9 / 44.0 [42.0–57.6] | 95.9 / 22.3 | 397.6 / 402.3 | 505.3 / 453.5 | 556.2 / 505.1 |
| [Chrome GGUF](evidence/prefill/short/sweep/prefill-gguf-chrome.json) | 124.2 / 32.8 [31.4–46.8] | 111.6 / 18.8 | 480.9 / 481.4 | 600.6 / 518.2 | 657.2 / 577.9 |
| [Chrome split](evidence/prefill/short/sweep/prefill-split-chrome.json) | 109.7 / 39.4 [34.8–43.3] | 98.0 / 22.5 | 558.8 / 560.0 | 665.9 / 599.4 | 722.0 / 656.9 |

At 42 IDs, lazy graph setup took a median 7.4–7.8 ms in Dawn and
2.2–2.4 ms in Chrome. The largest setup in those trials was 9.8 ms.
The first batch request built 12 pipelines including two for selection.
Synchronous pipeline and first binding time was 5.7–5.9 ms in Dawn and
0.1 ms in Chrome. First submit took 0.2–0.3 ms in Dawn and rounded to
zero in Chrome. Warm calls built no pipelines. The historical 163 ms
outlier remains a possible cold-driver risk.

Both arms requested 436,615,688 bytes at load. Selection brought serial
to 436,616,896 bytes. Batch reached 438,353,728 bytes. At 42 IDs the
prompt used 594 dispatches in two submissions, down from 10,130 in 42.
Both had 15 further submissions. The warmed stop probe drained one batch
in 12.1–15.5 ms versus 2.2–3.0 ms for one serial step. This is a real
cost of larger submissions. Stop still prevented all output, and reset
matched serial. See the verification data for
[Dawn GGUF](evidence/prefill/short/verify-prefill-gguf-native.json),
[Dawn split](evidence/prefill/short/verify-prefill-split-native.json),
[Chrome GGUF](evidence/prefill/short/verify-prefill-gguf-chrome.json)
and [Chrome split](evidence/prefill/short/verify-prefill-split-chrome.json).

### Checking decode variability

Native split at 32 IDs showed a fresh decode drop from 162.3 to
136.0 IDs/s. The warm comparison reversed (125.0 to 144.3). Load
times for both arms varied from 471 to 937 ms even before path
selection. At 64 IDs fresh decode fell from 225.3 to 207.6 IDs/s
and at 128 from 193.6 to 187.3. Chrome split also showed a warm
64-ID decline from 273.7 to 262.2 IDs/s. Retain these trials and
repeat those lengths with the final policy.

In the repeat, native split fresh decode at 32 IDs was 276.8 IDs/s
for both paths. At 64 and 128 IDs it was 270.2 / 264.2 and 228.1 /
227.5 respectively. Chrome split warm decode at 64 was 277.3 / 269.3.
Some variation remains. The large 32-ID drop did not repeat, and
total time improved in all seven pairs at each of these lengths.

At eight raw IDs the first decode interval after batch was longer
on all four configurations. For example, on Dawn GGUF it took
4.6 ms versus 3.6 ms serially. The second interval was 3.6 versus
3.4 ms. At 42 IDs on Chrome split the first two intervals were
3.7 ms each for both paths. This is consistent with some first-use
cost in decode. Scheduling and deferred compilation are not isolated.
Forced batch also won at 15 IDs in this repeat. The cutoff is the
lowest tested length with repeated gains on both measures. The exact
hardware crossover may vary.

### Final default at 42 IDs

All 28 first-use and 28 warm TTFT comparisons favored the default
over forced serial. Entries are medians in ms, serial / default.
Brackets show the first-use default range.

| Repeat records | Fresh TTFT | Warm TTFT | Fresh total | Load to first ID |
| --- | ---: | ---: | ---: | ---: |
| [Dawn GGUF](evidence/prefill/short/repeat-gguf-native.json) | 125.0 / 41.1 [37.6–46.4] | 112.0 / 19.1 | 181.5 / 101.1 | 468.2 / 398.1 |
| [Dawn split](evidence/prefill/short/repeat-split-native.json) | 112.5 / 47.0 [43.0–59.4] | 97.0 / 22.7 | 169.0 / 101.2 | 536.4 / 484.7 |
| [Chrome GGUF](evidence/prefill/short/repeat-gguf-chrome.json) | 126.2 / 35.3 [32.2–42.6] | 114.4 / 19.1 | 185.3 / 93.2 | 606.0 / 608.4 |
| [Chrome split](evidence/prefill/short/repeat-split-chrome.json) | 111.3 / 38.2 [35.2–43.9] | 100.5 / 22.5 | 168.7 / 95.1 | 846.4 / 807.2 |

Chrome GGUF load-to-ID improved in the probe and sweep but lost
2.4 ms on the repeat. Load itself varied from 437.8 to 1,100.6 ms
with medians of 482.1 and 576.2 ms. Both arms finish the same load
before selecting a path and request identical buffers until generation.
This variability can obscure the TTFT improvement for a single load.
See the [browser comparison](benchmarks.md) for streamed ID delivery
with the production weight selector.

## Both layouts on one adapter for #15

### Historical protocol

The three prompts are the pinned English counting request (42 IDs), the
64 tag pairs in the repeated-tags fixture (225) and the same text with
another 85 pairs and newlines (480). The raw records include every input
and output ID. Use 512 slots, 16 new tokens, temperature zero and seed 42.
Run fresh-model first use for each path at all three lengths. Load
includes local read through queue completion. Setup includes allocation,
binding and pipeline creation after upload. Lazy batch setup is charged
to first prefill and TTFT. These runs do not flush OS or driver caches.

On one loaded model, warm both paths per case, then alternate order over
seven measured pairs. If greedy feedback differs or EOS shortens a run,
retain those traces and repeat the case with the same fixed counting IDs,
still sampling each step. Report min, median, max and paired wins on
comparable work. Prefill wall time starts after tokenization and sampling
setup and ends after mapping the last logits, including command encoding,
queue completion and readback. TTFT starts before tokenization and ends
at the first sampled output ID. Decode divides subsequent IDs by time
from first to last sample. Counts cover compute dispatches and explicit
queue submissions. Buffer totals sum requested sizes, excluding driver
overhead. The stop probe aborts immediately after the first submission
and times through queue drain on a warmed model.

The [pinned Q4 checkpoint](inference.md#pinned-inputs) ran on one Apple
M4 Max, macOS 27.2.1 (26B131), Node 26.12.1, webgpu 0.6.2 and Chrome
159.0.8154.108. Dawn identified the M4 Max. Chrome reported Apple Metal 3
with a blank device name. Both reported hardware adapters. No other
physical GPU was available. These measurements apply only to this setup.

The linked JSON files contain every pair, warmup, ID, operation count,
allocation and timing for source `d29295beacd7eccc079338498510ed531c955feb`.
To check whether a later documentation commit uses identical code, run

```sh
git diff --exit-code d29295beacd7eccc079338498510ed531c955feb HEAD -- src web scripts bench tests package.json package-lock.json .github/workflows
```

### Correctness

The verification records cover [native GGUF](evidence/prefill/verify-prefill-gguf-native.json),
[native split](evidence/prefill/verify-prefill-split-native.json),
[Chrome GGUF](evidence/prefill/verify-prefill-gguf-chrome.json) and
[Chrome split](evidence/prefill/verify-prefill-split-chrome.json).
All four runs matched serial greedy decode. Maximum absolute logit
errors were 0.00003434 for GGUF and 0.00003386 for split, rounded up.
The eight high-margin decisions at 225 IDs and three at 480 IDs matched
llama.cpp at identical prefixes. Low-margin tokens can differ from
llama.cpp. Regenerating the oracle with build 10566 reproduced the fixture.

Automatic prefill used 8 submissions and 1,344 tiled projections at
225 IDs, then 15 and 2,520 at 480 IDs. After interruption, the fresh
42-ID prompt used 42 serial submissions. The injected setup failure
returned the serial IDs and restored the original allocation count.

### Paired results

All measured serial and batch pairs generated the same 16 greedy IDs
for each prompt. The tables use **serial / batch** order. The first
table reports warmed medians and paired TTFT wins for batch.

| Runtime | Layout and records | IDs | TTFT ms | Prefill ms | Decode IDs/s | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | [gguf](evidence/prefill/prefill-gguf-native.json) | 225 | 1020.9 / 99.2 | 1020.5 / 98.8 | 136.1 / 138.2 | 7/7 |
| native | [gguf](evidence/prefill/prefill-gguf-native.json) | 480 | 2811.7 / 220.2 | 2811.3 / 218.9 | 100.6 / 100.9 | 7/7 |
| native | [split](evidence/prefill/prefill-split-native.json) | 225 | 749.1 / 117.1 | 748.7 / 116.7 | 163.4 / 164.3 | 7/7 |
| native | [split](evidence/prefill/prefill-split-native.json) | 480 | 2229.2 / 257.8 | 2228.8 / 257.3 | 114.4 / 114.6 | 7/7 |
| chrome | [gguf](evidence/prefill/prefill-gguf-chrome.json) | 225 | 1053.2 / 101.5 | 1052.9 / 101.2 | 135.4 / 135.1 | 7/7 |
| chrome | [gguf](evidence/prefill/prefill-gguf-chrome.json) | 480 | 2864.3 / 221.8 | 2864.0 / 221.3 | 100.3 / 99.7 | 7/7 |
| chrome | [split](evidence/prefill/prefill-split-chrome.json) | 225 | 752.5 / 119.8 | 752.2 / 119.4 | 164.5 / 161.5 | 7/7 |
| chrome | [split](evidence/prefill/prefill-split-chrome.json) | 480 | 2257.2 / 260.9 | 2257.0 / 260.4 | 114.3 / 115.7 | 7/7 |

First use on fresh models, in milliseconds. TTFT and prefill include
the lazy batch setup time. Each arm loads 422,782,464 bytes of weights.
The serial graph requests 436,635,144 bytes in total. Batch adds
1,736,832 bytes for a peak of 438,371,976 bytes on both layouts.

| Runtime | Layout | IDs | Load | Batch setup | TTFT | Prefill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| native | gguf | 225 | 332.8 / 375.1 | 8.2 | 1021.7 / 117.9 | 1021.4 / 117.6 |
| native | gguf | 480 | 329.8 / 381.2 | 8.1 | 2838.5 / 236.9 | 2838.1 / 236.6 |
| native | split | 225 | 403.0 / 407.7 | 7.6 | 754.2 / 134.4 | 753.8 / 134.1 |
| native | split | 480 | 402.7 / 427.4 | 7.5 | 2211.5 / 277.7 | 2211.1 / 277.3 |
| chrome | gguf | 225 | 477.6 / 459.7 | 2.2 | 1044.3 / 116.3 | 1042.8 / 116.2 |
| chrome | gguf | 480 | 465.5 / 438.2 | 2.3 | 2830.5 / 233.6 | 2830.2 / 233.2 |
| chrome | split | 225 | 538.2 / 525.8 | 2.0 | 768.2 / 131.3 | 767.9 / 131.1 |
| chrome | split | 480 | 546.4 / 534.2 | 2.3 | 2269.8 / 272.3 | 2269.4 / 272.0 |

The 42-ID control stayed serial in that revision. Forced short batch
timings are included in the raw records. The cutoff, tile size,
production layout selector and decode kernel were unchanged.

## Historical split-layout baseline for #13

The following records measured `e9735150aa12b6205df3c570656d089264f179ec`
before automatic GGUF selection and the expanded two-layout protocol.

On an Apple M4 Max with macOS 27.2.1, Node 26.12.1, webgpu 0.6.2 and
Chrome 159.0.8154.108, both adapters reported Apple Metal 3 hardware.
The Q4 SHA-256 was
`7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.
The [Dawn](evidence/prefill/verify-prefill-native.json) and
[Chrome](evidence/prefill/verify-prefill-chrome.json) records include all
predictions and maximum logit differences by chunk size. Both passed the
finite bound, with maximum absolute error 0.00003386 across all cases.
English generated 16 IDs. Japanese produced eight IDs then EOS. The
separate original GGUF test passed on Dawn (maximum error 0.00003005).
Packed gathers were exact, and the largest new operator error was below
0.000001. No future-token effect was observed.

| Local check | Result |
| --- | --- |
| Clean checkout, pinned npm 11.20.0, install with scripts disabled, build, test, smoke | 17 tests passed, Chrome passed at both mount points, no model or extra Pages assets |
| `test:gpu`, `test:layout`, `test:prefill` | Passed, including exact unpack of 169 Q4 matrices in 173 shards and full-vocabulary comparisons |
| `test:real`, `test:browser` | Passed, native Q4 and FP16 both streamed 16 tokens, manual browser load and reset passed |
| `test:download`, `test:loading` | Passed, including live download, background save, verified reuse, quota failure, invalid cache and cancellation |
| Browser dispatch instrumentation | 225 IDs used eight submissions and 1,344 tiled projections, 62 output tokens before EOS, zero inference requests. Stopping after the first submission produced no output and the next prompt matched the original |
| Diff inspection | Checked against the Issue base `0f7cde3774e240d0db08c919e2d402da78c7b8f9` as `main` in the clean checkout |

### Original hardware results and cutoff

The [native records](evidence/prefill/prefill-native.json) and
[Chrome records](evidence/prefill/prefill-chrome.json) contain the raw
timings, warmups, operation counts and configuration for the source above.
Every measured pair generated the same 16 greedy IDs, so fixed replay
was unnecessary. Each batch arm won seven of seven TTFT comparisons.
The table gives warmed medians with the TTFT range.

| Runtime | IDs | Path | TTFT ms (min / median / max) | Prefill ms | Prompt IDs/s | Decode IDs/s | Prefill dispatches / submissions |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| native | 42 | serial | 100.8 / 101.0 / 101.5 | 100.7 | 417.1 | 242.2 | 12144 / 42 |
| native | 42 | batch | 22.5 / 22.6 / 22.8 | 22.3 | 1887.2 | 243.6 | 592 / 2 |
| native | 225 | serial | 749.6 / 751.6 / 760.3 | 751.2 | 299.5 | 163.8 | 65031 / 225 |
| native | 225 | batch | 116.2 / 117.1 / 117.6 | 116.8 | 1927.0 | 164.1 | 2350 / 8 |
| native | 480 | serial | 2225.1 / 2241.4 / 2255.2 | 2240.9 | 214.2 | 114.8 | 138726 / 480 |
| native | 480 | batch | 257.8 / 259.3 / 282.3 | 258.8 | 1854.6 | 114.7 | 4401 / 15 |
| chrome | 42 | serial | 102.1 / 106.1 / 107.9 | 105.8 | 397.0 | 232.6 | 12144 / 42 |
| chrome | 42 | batch | 23.2 / 23.3 / 23.4 | 23.1 | 1818.2 | 234.4 | 592 / 2 |
| chrome | 225 | serial | 767.8 / 778.7 / 789.4 | 778.3 | 289.1 | 162.0 | 65031 / 225 |
| chrome | 225 | batch | 116.7 / 119.6 / 120.4 | 119.4 | 1884.4 | 161.8 | 2350 / 8 |
| chrome | 480 | serial | 2255.8 / 2285.3 / 2311.4 | 2285.1 | 210.1 | 114.1 | 138726 / 480 |
| chrome | 480 | batch | 258.4 / 262.0 / 263.8 | 261.6 | 1834.9 | 113.8 | 4401 / 15 |

First-use times in milliseconds on a fresh model per row and path, in
serial / batch order. Model setup is included in load. Batch setup is
included in TTFT.

| Runtime | IDs | Load | Model setup | Additional batch setup | TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| native | 42 | 462.6 / 397.1 | 9.6 / 7.6 | 7.8 | 114.3 / 42.7 |
| native | 225 | 378.0 / 412.7 | 7.5 / 7.8 | 7.4 | 748.7 / 137.0 |
| chrome | 42 | 618.4 / 552.7 | 63.2 / 36.9 | 7.5 | 113.1 / 42.1 |
| chrome | 225 | 545.8 / 547.1 | 34.2 / 34.7 | 2.3 | 789.3 / 134.0 |

The 225-ID Chrome median TTFT improved by **84.64%** with seven paired
wins, above the required 5% and five wins. Prefill alone sped up 6.52×
in Chrome and 6.43× in Dawn. At 480 IDs the prefill speedups were 8.74×
and 8.66× respectively. No median decode rate fell more than 0.23%.
The short control retained its serial path in production.

The original split Q4 experiment selected 32-row chunks from 225
prompt IDs, the lowest measured long workload. The 42-ID batch
also won on a warm driver, but first pipeline creation can cost more
than its entire serial prompt. In an exploratory native run before
the paired experiment, lazy batch setup alone took 163 ms. That experiment retained
serial for short prompts. It did not measure intermediate lengths. Chrome reports a blank device
name, so the existing Apple Metal 3 signature can include other chips.
The speedups above apply only to the M4 Max tested. Issue #15 later applied the same
cutoff to the original GGUF layout on capable devices.

Tracked buffers increased from 436,635,144 to 438,371,976 bytes on first
batch use (also the peak), with 422,782,464 bytes of unchanged weights.
The warmed stop probe took 14.8 ms for one batch submission versus
3.2 ms for one serial submission in Chrome, and 14.3 versus 2.2 ms in
Dawn. These are individual observations. UI scheduling, synchronous
compilation and up to eight outstanding serial submissions can affect
real stop latency. A larger chunk would increase both the cancellation
interval and scratch requirement.
