# Qwen2.5 context scaling

[Series 3](benchmarks.md) remains the published browser baseline.
This experiment adds 7B and 14B, two longer capacities and native Dawn.
The original three smaller models keep their schedules and 3B remains the demo default.

## Weights and storage

Use the [revision and SHA-256 manifest](../src/artifacts.js) and
[local verification records](evidence/long/shards.jsonl). The initial
downloads were made outside the timer. Null download times mark cache hits.
The totals below use decimal GB for files and binary MiB for cache.
KV values are exact allocation calculations for two FP32 arrays per
layer, each with capacity × KV heads × 128 elements for these two models.
They exclude weights, scratch, readbacks, activations and driver overhead.

| Model | Q4_0 shards | GB | KV at 512 | KV at 4096 | KV at 8192 |
|---|---:|---:|---:|---:|---:|
| [7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/bb5d59e06d9551d752d08b292a50eb208b07ab1f) | 2 | 4.43 | 56 MiB | 448 MiB | 896 MiB |
| [14B](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF/tree/b466e1f8c07172155743e8e1307507d8a4f91fbd) | 3 | 8.52 | 192 MiB | 1536 MiB | 3072 MiB |

## Register tiling and FP16 KV (#75)

**Keep the #73 defaults.** The [study and reproduction instructions](evidence/long/register/README.md)
and [raw sessions](evidence/long/register/sessions.md) cover four arms,
both backends and both capacities on the reference M4 Max. The initial
matrix used `4d0eaf2` on December 30, 2026 JST. Cache halves K/V storage
alone. The register kernel pairs queries across a four-row tile, using 16 keys
and one softmax update per query. The last column combines both changes. The columns below
show median paired GPU prefill time reductions and speedups over the
unchanged Group16 control. Each cell has three warm pairs.

| 7B input | Backend | Control GPU ms | Cache | Register | Both |
|---:|---|---:|---:|---:|---:|
| [3840](evidence/long/register/7-4096/table.md) | Chrome | 6681 | 2.24% / 1.023× | 3.75% / 1.039× | 2.80% / 1.029× |
| 3840 | Dawn | 6377 | 0.47% / 1.005× | 3.48% / 1.036× | 3.87% / 1.040× |
| [7936](evidence/long/register/7-8192/table.md) | Chrome | 19115 | 12.58% / 1.144× | 17.91% / 1.218× | 12.54% / 1.143× |
| 7936 | Dawn | 19380 | 6.82% / 1.073× | 12.09% / 1.137× | 7.80% / 1.085× |

These sessions passed the trace and thermal gates. Whole-prompt
variation was large despite stable component timings. On Chrome at
7,936 IDs, register tiling ranged from 18.66% faster to 1.07% slower.
The 128-row final-slab attention replay fell from 226 to 195 ms.
At 3,840 IDs all six register pairs improved, but two outside activity
spikes occurred and the cache-only Dawn gain disappeared in total
latency. FP16 reduced 7B decode throughput on both backends.
The initial short controls and repeat sessions encountered sustained contention.

### Monitored repeats on December 31, 2026 JST

The [repeat at `510580b`](evidence/long/register/repeat/README.md) completed
three qualifying rounds per cell. Ten attempts had sustained outside GPU
activity and are [excluded](evidence/long/register/repeat/README.md#excluded-attempts),
as are the earlier contended 14B trials. The [3B controls](evidence/long/register/recheck/README.md)
already qualified on both backends with identical IDs and median paired
differences of at most 0.42%.

Each backend link opens the full timing table. Positive percentages
mean less GPU prefill time than Group16 (7B) or Group8 (14B).
Each reduction and speedup is the median of three within-round
comparisons. No rounds were pooled with the original 7B series.

| Model | Input | Backend | Control GPU ms | Cache | Register | Both |
|---|---:|---|---:|---:|---:|---:|
| 7B | 3840 | [Chrome](evidence/long/register/repeat/7-4096-chrome-matrix/table.md) | 6644 | 4.65% / 1.049× | 8.02% / 1.087× | 6.44% / 1.069× |
| 7B | 3840 | [Dawn](evidence/long/register/repeat/7-4096-dawn-matrix/table.md) | 6451 | 0.16% / 1.002× | 4.71% / 1.049× | 4.05% / 1.042× |
| 7B | 7936 | [Chrome](evidence/long/register/repeat/7-8192-chrome-matrix/table.md) | 17096 | -0.95% / 0.991× | 1.85% / 1.019× | 7.94% / 1.086× |
| 7B | 7936 | [Dawn](evidence/long/register/repeat/7-8192-dawn-matrix/table.md) | 17229 | -1.29% / 0.987× | 6.20% / 1.066× | 8.33% / 1.091× |
| 14B | 3840 | [Chrome](evidence/long/register/repeat/14-4096-chrome-matrix/table.md) | 14280 | -0.04% / 1.000× | 3.62% / 1.038× | 4.56% / 1.048× |
| 14B | 3840 | [Dawn](evidence/long/register/repeat/14-4096-dawn-matrix/table.md) | 14499 | -2.82% / 0.973× | -8.10% / 0.925× | 6.17% / 1.066× |
| 14B | 7936 | [Chrome](evidence/long/register/repeat/14-8192-chrome-matrix/table.md) | 39800 | 5.03% / 1.053× | 7.27% / 1.078× | 6.99% / 1.075× |
| 14B | 7936 | [Dawn](evidence/long/register/repeat/14-8192-dawn-matrix/table.md) | 40874 | -3.33% / 0.968× | 7.21% / 1.078× | 1.30% / 1.013× |

**Register tiling.** All six 14B pairs improved at 7,936 IDs, by
4.79–11.47%. The Chrome final-slab attention replay fell from 543
to 461 ms and median total latency fell from 61.51 to 57.76 s.
At 3,840 IDs both backends had slower pairs. Register tiling was
slower in every [14B Chrome short pair](evidence/long/register/repeat/14-4096-chrome-controls/table.md)
and every [14B Dawn pair at 2,048 IDs](evidence/long/register/repeat/14-4096-dawn-controls/table.md).

On 7B Chrome at 7,936 IDs, the median reduction changed from 17.91%
to 1.85% while the last-slab attention replay still fell from 224 to
194 ms. At 3,840 IDs one Chrome pair slowed by 1.86%. The
[7B Chrome controls](evidence/long/register/repeat/7-4096-chrome-controls/table.md)
had both faster and slower pairs at every length. The
[7B Dawn controls](evidence/long/register/repeat/7-4096-dawn-controls/table.md)
were more consistent, with a slower register pair at 1,024 IDs.
The [default plan](../src/model.js) is selected at model load and
serves all prompt lengths. An 8K capacity can also serve short requests.
These results do not qualify a model-wide change or establish a tested
switching point within a request.

**FP16 KV.** Cache alone lost its initial 7B 8K prefill gains on both
backends. The combination improved all six repeat 7B 8K pairs but slowed
decode from 10.28 to 10.14 IDs/s on Chrome and 10.28 to 10.07 on Dawn.
At 512 IDs on Chrome median total time rose from 3,346 to 3,399 ms.
On 14B even the cache-only 8K results differed in direction across engines.
The [pinned 7B WebLLM comparison](evidence/long/register/repeat/README.md#pinned-7b-webllm-comparison)
also qualified at both capacities. The different weight formats limit
its use to browser context.

The measured reductions in requested GPU buffers were exactly 224
and 448 MiB at 7B and 768 and 1,536 MiB at 14B for 4K and 8K respectively.
Every plan matched its control for 256 free greedy IDs on each long
prompt. The [precision checks](evidence/long/register/README.md#fidelity)
found a 14B reset RMS of 0.129 for the combination, above the existing
0.1 limit. This rules out the combined 14B candidate regardless of speed.

## Tuned long prefill (#73)

On 2026-12-30 JST, revisions `45ebbd0` (7B) and `4603e54` (14B)
measured the #72 schedules and the [candidate plans](../bench/long/plans.js) on the reference
M4 Max. The selected plan combines 128-row chunks, wider projections
and FFN, FP32 FMA, eight down partitions, selective FP16 intermediates,
fused residual normalization, final-layer pruning and a shared K/V panel.
Each panel spans two rows and one complete KV group, with 16 keys
at 7B and eight at 14B. The checkpoint, prompt IDs, output budget,
causal prefix and FP32 cache are unchanged. See [methods and raw records](evidence/long/tuning/README.md)
for adapter checks, layouts, tradeoffs and reproduction.

The three percentage columns show median within-block changes in
GPU prefill **time** against the 64-row combined-attention control.
Negative means faster. Tuned includes the 128-row schedule with
the original attention. GQA changes attention alone. The final
columns compare baseline and combined medians in seconds. Each
linked table includes the range across three pairs, tokens/s,
decode, last-slab stage timings, GPU bytes and cancellation/restart.
All four sessions passed the thermal and activity protocol with
zero outside-GPU samples above 150 ms.

| Shape | Capacity | Backend | Tuned | GQA | Both | TTFT s | Total s |
|---|---:|---|---:|---:|---:|---:|---:|
| 7B | [4096](evidence/long/tuning/layout-4096.md) | Chrome | -41.5% | -13.1% | -48.6% | 12.63 → 6.51 | 19.63 → 13.51 |
| 7B | 4096 | Dawn | -41.4% | -12.3% | -47.4% | 12.67 → 6.66 | 19.64 → 13.61 |
| 7B | [8192](evidence/long/tuning/layout-8192.md) | Chrome | -37.9% | -22.9% | -51.4% | 34.34 → 16.70 | 46.61 → 28.98 |
| 7B | 8192 | Dawn | -37.9% | -22.9% | -51.4% | 34.42 → 16.76 | 46.68 → 29.04 |
| 14B | [4096](evidence/long/tuning/14-retry.md) | Chrome | -34.8% | -11.4% | -46.2% | 26.27 → 14.15 | 38.67 → 26.59 |
| 14B | 4096 | Dawn | -37.5% | -13.4% | -45.5% | 27.19 → 14.91 | 39.61 → 27.32 |
| 14B | [8192](evidence/long/tuning/14-retry8.md) | Chrome | -30.8% | -20.6% | -47.0% | 70.78 → 37.66 | 92.27 → 59.14 |
| 14B | 8192 | Dawn | -29.2% | -19.4% | -45.8% | 70.66 → 38.30 | 92.24 → 59.86 |

The combined plan improved GPU time in every primary pair. At
7936 IDs, Dawn's 14B prefill dropped from about 71 to 38 seconds.
The serial decode schedule stayed unchanged. The extra model
allocation is about 16 MiB at 7B or 23 MiB at 14B. Median time
to cancel after starting the first chunk increased by at most
21 ms across these sessions, and the 42-ID restart got faster.
The [7B](evidence/long/tuning/7-screen.md) and
[14B](evidence/long/tuning/14-screen.md) screens explain the
128-row choice. Increasing to 256 rows for the tuned graph saved
only 2–3% on 512 IDs while roughly doubling cancellation latency.

All plans generated identical 128-ID continuations on the primary
workloads. The [short controls and independent replay](evidence/long/tuning/README.md#correctness)
document one near tie at 14B with 512 input IDs. The adopted plan
matched llama.cpp at that decision. The [WebLLM comparison](evidence/long/tuning/README.md#webllm)
uses the separately pinned 7B MLC weights.

## Correctness

The following records describe the #70 baseline.

The [post-tokenizer rerun](evidence/long/3edb661/README.md) measured
the same source tree as `3edb661`. All five Q4_0 checkpoints matched
llama.cpp on eight workloads and three repetitive inputs. Chrome and
Dawn passed the 4096-position boundary, cached decode, overflow and
restart checks at every size. Both larger models also passed at 8192
and reproduced all 128 generated IDs from the earlier incident workload.
See the [entry-point results](evidence/long/3edb661/README.md#bundled-entry-points)
for the CLI and demo checks.

Build the [offline CPU oracle](../tests/reference.cpp) against llama.cpp
bb4caa754 as in [scaling](scaling.md). Use the exact first shard and sibling
files. The oracle uses FP32 KV, disabled flash attention, and a fresh
full-prefix evaluation for each step. Quantized CPU activation arithmetic
can differ from Soku. Compare the 42 prompt IDs and all 152,064 logits
at eight successive steps, feeding each oracle winner to Soku's cached
decoder. Require finite values, maximum absolute error ≤3, RMS ≤0.5,
and identical greedy decisions for margins above 1. Separately compare
a poisoned-cache restart using 31-row chunks and a cached step against
fresh prefill (RMS ≤0.1). Test the last valid position, reject one past
it, abort between submissions and require deterministic restart.
The operator suite compares independent FP64 causal attention with
GPU outputs around 512, 4096 and 8192 including poisoned future rows.
The logits oracle retains its 512-position context for the short control.
Revision `c89b391` checked all eight prompt ID sequences independently
against llama.cpp's chat template and tokenizer, including the 7936-ID
input. Both [7B](evidence/long/long-7-8192-tokens-2026-12-29T01-38-20.450Z.json)
and [14B](evidence/long/long-14-8192-tokens-2026-12-29T01-38-26.392Z.json)
matched exactly.

### Earlier hardware checks

At 4096 the 7B runs used `6ab12f1` and the 14B runs used `99c0eb3`. The intervening
change added operator tests. Both engines selected 64-row slabs, fused QKV
and SwiGLU and combined attention, with FP32 KV. Both reproduced the
prefix logits exactly after restart. After 4095 IDs and a cached step
the two backends agreed on ID 872 for 7B and 33975 for 14B. The final
position test used a repeated tokenized control, independently of the
incident workload. See the linked raw records for adapter, upload,
verification, timing, cancellation and plan details.

| Checkpoint | Capacity | Engine | Matching IDs | Max absolute error | Worst RMS | Cached RMS | Requested GPU bytes | Sampled host bytes |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 7B | 4096 | [Chrome](evidence/long/long-7-4096-chrome-2026-12-28T23-36-36.310Z.json) | 8/8 | 0.58660 | 0.12086 | 0.00264 | 4,905,336,256 | 429,123,827 |
| 7B | 4096 | [Dawn](evidence/long/long-7-4096-dawn-2026-12-28T23-35-50.726Z.json) | 8/8 | 0.58660 | 0.12086 | 0.00264 | 4,905,336,256 | 5,425,511,616 |
| 14B | 4096 | [Chrome](evidence/long/long-14-4096-chrome-2026-12-28T23-41-08.675Z.json) | 8/8 | 0.60832 | 0.12354 | 0.00328 | 10,133,040,576 | 528,933,511 |
| 14B | 4096 | [Dawn](evidence/long/long-14-4096-dawn-2026-12-28T23-39-39.213Z.json) | 8/8 | 0.60832 | 0.12354 | 0.00328 | 10,133,040,576 | 9,768,583,032 |
| 7B | 8192 | [Chrome](evidence/long/long-7-8192-chrome-2026-12-29T00-05-56.959Z.json) | 8/8 | 0.58660 | 0.12086 | 0.00264 | 5,375,098,304 | 457,925,866 |
| 7B | 8192 | [Dawn](evidence/long/long-7-8192-dawn-2026-12-29T00-03-41.788Z.json) | 8/8 | 0.58660 | 0.12086 | 0.00264 | 5,375,098,304 | 5,456,788,912 |
| 14B | 8192 | [Chrome](evidence/long/long-14-8192-chrome-2026-12-29T00-14-40.469Z.json) | 8/8 | 0.60832 | 0.12354 | 0.00328 | 11,743,653,312 | 604,198,974 |
| 14B | 8192 | [Dawn](evidence/long/long-14-8192-dawn-2026-12-29T00-10-20.679Z.json) | 8/8 | 0.60832 | 0.12354 | 0.00328 | 11,743,653,312 | 9,645,342,008 |

The last column is the largest sample taken at load progress callbacks.
It measures Chrome JS heap or Node RSS, which have different scopes.
The [7B](evidence/long/verify-7.json) and
[14B](evidence/long/verify-14.json) verification traces were explicitly
excluded from speed comparisons.

At 8192, revision `ce251d8` also ran the realistic 7936-ID workload
and generated all 128 requested IDs on both backends. Within each model,
all 128 IDs matched between Chrome and Dawn. See the
[7B](evidence/long/verify-7-8192.json) and
[14B](evidence/long/verify-14-8192.json) activity logs. These are
correctness runs. [Isolated attention](evidence/long/attention.json)
at long positions gave a largest absolute error below 2.2 × 10⁻⁸
against the scalar reference across the sampled cases.

The bundled CLI and local demo checks compared all 16 IDs after
cancellation and restart in Chrome. See [3B at 512](evidence/long/entry-3b-local.json),
[7B at 4096](evidence/long/entry-7b-local.json) and
[14B at 4096](evidence/long/entry-14b-local.json). The 7B entry
test used `ff03450` with the context selector changes in progress.
The 3B and 14B entry tests used `ce251d8`. Kernel and loader sources
are unchanged across these measurements.

Revision `817f12d` tested explicit capacity overrides through both
entry points. The CLI and browser matched all 16 IDs and requested the
same GPU bytes in each case. At 512 tokens [7B](evidence/long/entry-7b-local-512.json)
requested 4,494,294,464 bytes and [14B](evidence/long/entry-14b-local-512.json)
requested 8,723,754,432 bytes. At 4096 tokens
[3B](evidence/long/entry-3b-local-4096.json) requested 2,309,824,200 bytes.

Both one-click tests hit a storage quota in a private Chrome context.
A fresh temporary disk profile passed the actual Hugging Face downloads,
size and SHA-256 verification, generation, stop and restart, and cached
reload without another model request. See the [7B](evidence/long/entry-7b-download.json)
and [14B](evidence/long/entry-14b-download.json) records. The demo was
served locally at the Pages path. Deployed verification follows merge.
The cold ready time includes the network transfer and OPFS writes.
The load timer starts after staging. These diagnostic times lack an
idle-GPU qualification.

### Regression checks

The local build, unit and smoke suites passed. The GPU operator,
real-model, prefill, scaling, wide-tile and browser loading suites
also passed on the reference Mac. The loading experiment keeps its
historical single-file manual control in its private bundle. The
shipping demo reads local files in bounded ranges. After the hardware
measurements, changes to the reports, benchmark instrumentation,
CLI download logging, license notices and tests left the inference
kernels, default plans and model bytes unchanged.

Hosted CI still needs to run against the submitted head. Run the
publication checks on the deployed Pages revision after merge and
Issue closure, including each model's download, cache reuse, long
context, cancellation and a fresh request.

## Timing results

The following records describe the #70 baseline.

See the [balanced diagnostic measurements](evidence/long/paired/README.md)
for cold, warm and long-context timings under contention. The
[monitored rerun at `3edb661`](evidence/long/3edb661/timing.md)
retains earlier single-load observations, eligibility and startup failures.
[Series 3](benchmarks.md) remains the qualified browser baseline.

### Earlier observations at 4096 capacity

All five earlier sessions exceeded the limit for consecutive samples.
The 1.5B session
was explicitly diagnostic after the [startup check](evidence/long/quiet-1.5.json)
did not qualify.

| Model | Revision | Dawn and Chrome raw trials | Other engines | Requested GPU bytes | Over-limit samples | Timings |
|---|---|---|---|---:|---:|---|
| 0.5B | `ce251d8` | [Dawn](evidence/long/long-0.5-4096-dawn-2026-12-29T00-55-09.748Z.json) · [Chrome](evidence/long/long-0.5-4096-chrome-2026-12-29T00-55-49.048Z.json) | Series 3 only | 526,925,760 | [42/64](evidence/long/quiet-0.5.json) | N/A |
| 1.5B | `d871157` | [Dawn](evidence/long/long-1.5-4096-dawn-2026-12-29T01-07-56.851Z.json) · [Chrome](evidence/long/long-1.5-4096-chrome-2026-12-29T01-09-13.591Z.json) | Series 3 only | 1,300,434,880 | [61/86](evidence/long/control-1.5.json) | N/A |
| 3B | `35767f1` | [Dawn](evidence/long/long-3-4096-dawn-2026-12-29T01-01-48.535Z.json) · [Chrome](evidence/long/long-3-4096-chrome-2026-12-29T01-03-15.287Z.json) | Series 3 only | 2,309,824,200 | [68/116](evidence/long/quiet-3.json) | N/A |
| 7B | `ce251d8` | [Dawn](evidence/long/long-7-4096-dawn-2026-12-29T00-21-31.257Z.json) · [Chrome](evidence/long/long-7-4096-chrome-2026-12-29T00-24-40.298Z.json) | [Browser engines](evidence/long/long-7-4096-competitors-2026-12-29T00-29-04.350Z.json) | 4,905,336,256 | [329/344](evidence/long/retry-7.json) | N/A |
| 14B | `ce251d8` | [Dawn](evidence/long/long-14-4096-dawn-2026-12-29T00-33-25.421Z.json) · [Chrome](evidence/long/long-14-4096-chrome-2026-12-29T00-39-39.465Z.json) | [Browser engines](evidence/long/long-14-4096-competitors-2026-12-29T00-47-42.671Z.json) | 10,133,040,576 | [567/625](evidence/long/quiet-14.json) | N/A |

Each model completed one first-use request and two rounds of seven
workloads. All 15 Soku output sequences matched between backends at
each size. wllama completed all 15 requests for each split model.
Its prompt hashes, replayed IDs, budgets and zero cache counters were
checked independently. Different KV precision can change the answers.
The records include actual plans, allocation requests, output text,
GPU slab times and individual wall times. Treat those times as excluded.
The main memory costs are the weights and the full KV cache. Doubling
capacity adds 448 MiB at 7B and 1536 MiB at 14B. Browser verification
and serial tensor uploads are separate candidates for a quiet loading study.

## Timing protocol

Use the [reference Mac and Chrome](scaling.md), AC power, one model and
engine at a time. Record the measured revision, OS, runtime versions and
thermal status. The [activity monitor](../bench/tiles/quiet.py) waits for
three consecutive two-second intervals with outside GPU time at most
150 ms each. Exclude explicit diagnostics, thermal warnings and three
successive over-limit samples. Inspect isolated spikes manually. An
[initial attempt](evidence/long/startup.json) never qualified in 33
samples (1231.18–2017.93 ms). A subsequent
[excluded run](evidence/long/interrupted.json) was stopped during Dawn
to prioritize correctness while the GPU remained busy. No comparison
can be drawn from either trace.

The [fixed workloads](../bench/long/fixtures.js) retain the 42, 225
and 480 ID counting prompts with 17 generated IDs. At capacity 4096
they add a document review with a Python worker, dialogue and incident
log at 512, 1024, 2048 and 3840 input IDs plus 128 output IDs. At
8192 run the short control and 7936 + 128. Count the template and
compare SHA-256 of JSON-encoded ID arrays. Use greedy batch one,
fresh cache positions, no drafting and no prefix reuse. In the original
protocol each engine loads once from local files. Record first use separately, then run
the suite forward and backward. Report means of two matching warm
trials. Reject EOS-shortened, mismatched or unstable budgets.

TTFT ends at the first generated ID. Decode rate excludes it. Total
latency includes tokenization. Soku GPU prefill is a separate timestamp
replay of the slab bodies excluding final output projection and readback.
The first-use table reports load from local assets. Soku's setup time
includes tensor reads, packing, upload and kernel preparation. The
upload column isolates time in buffer creation and copies. Verification
is the sum of the individual file checks. These columns overlap.
Buffer bytes measure allocation requests. Native RSS
includes the process. Chrome's sampled JS heap excludes native allocations.
Neither sampling method bounds peak system memory.

wllama uses the exact GGUF shards, FP16 KV and disabled prompt reuse.
Check offload, input counts, cache counters and a separate ID replay.
Its text deltas do not expose first-ID time. Use its internal decode
counter. WebLLM 7B uses [separately pinned MLC weights](../bench/long/mlc.json)
in q4f16_1 and the Qwen2 7B WebGPU library from WebLLM 0.2.89. Require
prompt IDs and actual GPU submissions. Cross-format answers can differ.

| Engine | 7B | 14B |
|---|---|---|
| WebLLM | 15 hardware trials with OPFS | N/A — no matching 14B Qwen2.5 library registered in 0.2.89 |
| Transformers.js | N/A — no compatible q4 or q4f16 fixture verified | N/A — no compatible q4 or q4f16 fixture verified |
| wllama | 29/29 layers offloaded, 15 complete trials | 49/49 layers offloaded, 15 complete trials |

WebLLM's Cache API failed with an internal error in a private context.
[Switching to OPFS](evidence/long/long-7-4096-competitors-2026-12-29T01-07-29.588Z.json)
revealed a storage quota error. The [temporary disk profile](evidence/long/long-7-4096-competitors-2026-12-29T01-24-29.287Z.json)
completed the short hardware probe. A [full repeat at `9309f4d`](evidence/long/profile/long-7-4096-competitors-2026-12-29T01-25-16.577Z.json)
used the same MLC files. WebLLM and wllama each completed 15 hardware
requests with matching prompt hashes and output budgets, including two
3840 + 128 runs. The [activity log](evidence/long/profile/profile-trials-7.json)
marks this diagnostic repeat as excluded.

The onnx-community endpoints for both sizes returned HTTP 401.
The [7B](https://huggingface.co/liodon-ai/Qwen2.5-7B-Instruct-ONNX/tree/84b028251eb9a044bfa523e10651ef087fcb73e0)
and [14B](https://huggingface.co/liodon-ai/Qwen2.5-14B-Instruct-ONNX/tree/ef303495e463c750aa9a06ded18f9bf61dcbc1a0)
liodon-ai repositories listed FP32 and FP16. This is a fixture limitation.
No OOM or general engine incompatibility is inferred.

## Diagnostic protocol

When the Mac is busy, use [the matched schedule](../bench/long/schedule.js)
under the monitor with `--excluded`. Each block loads Dawn, Chrome and
an independent identical Chrome control. At 4096 the large models also
load wllama and, for 7B, WebLLM. The second block reverses engine order
and warm prompt order. Every slot loads anew, runs the same first request
and one warm pass, then closes the model before the next slot. Soku
replays each GPU timer once per load. The blocks supply two observations
per metric, with a separate pair for the Chrome control. Local loading
allows OS file caches and shader caches to remain warm.

The [diagnostic report](../bench/long/diagnostic.js) requires both complete
blocks, trace coverage, pinned inputs and matched settings. It presents
individual measurements even under contention. No diagnostic can qualify
for the idle report. The older two-engine sessions with complete timestamps
can also be inspected separately as [single loads](evidence/long/3edb661/timing.md#historical-measurements-under-contention).

## Reproduction

Install the [quickstart dependencies](../README.md#quickstart), then run
the following from a clean measured source commit. Use the first
command to log cold downloads or verify the existing cache.

```sh
npm run models -- q4_0 fp16 1.5b 3b 7b 14b
npm ci --ignore-scripts --prefix bench/compare
mkdir -p artifacts
prefix=/opt/homebrew
c++ -std=c++17 -O2 -I"$prefix/include" tests/reference.cpp -L"$prefix/lib" -lllama -o artifacts/reference
npm run build
npm test
npm run test:smoke
npm run test:gpu
node bench/attention/run.js
npm run test:real
npm run test:prefill
npm run test:scaling
npm run test:wide
npm run test:loading
node tests/large.js
node tests/large.js --context=512 7b 14b
node tests/large.js --context=4096 3b
node tests/large.js --download 7b 14b
npm run bench:long -- 7 8192 tokens verify
npm run bench:long -- 14 8192 tokens verify
npm run bench:long -- 7 4096 dawn,chrome verify
npm run bench:long -- 14 4096 dawn,chrome verify
npm run bench:long -- 7 8192 dawn,chrome verify
npm run bench:long -- 14 8192 dawn,chrome verify
```

For the diagnostic run, install the dependencies and prepare the
models above. Use a clean checkout with no earlier `artifacts/long-*.json`
records, including verification runs. Run the measurements serially.

```sh
mkdir -p artifacts
for pair in 0.5-512 0.5-4096 1.5-512 1.5-4096 3-512 3-4096 \
            7-4096 14-4096 7-512 14-512 7-8192 14-8192; do
  python3 bench/tiles/quiet.py "artifacts/$pair.json" --excluded bench:long -- "${pair%-*}" "${pair#*-}" paired diagnostic
  node bench/long/report.js --diagnostic "artifacts/$pair.json" artifacts/long-"$pair"-*.json
done
```

For a qualified comparison attempt when the GPU is quiet, use the
original protocol instead.

```sh
for size in 0.5 1.5 3 7 14; do
  for capacity in 512 4096; do
    python3 bench/tiles/quiet.py "artifacts/activity-$size-$capacity.json" bench:long -- "$size" "$capacity" dawn,chrome
  done
done
for size in 7 14; do
  python3 bench/tiles/quiet.py "artifacts/activity-$size-8192.json" bench:long -- "$size" 8192 dawn,chrome
  python3 bench/tiles/quiet.py "artifacts/engines-$size.json" bench:long -- "$size" 4096 competitors
done
```

Pass one activity file and only the matching timestamped JSON files
from that session to `node bench/long/report.js`. Archive the trace
and raw files together. Keep diagnostics separate from timing tables.
For example, reproduce the 7B exclusions with

```sh
node bench/long/report.js docs/evidence/long/retry-7.json \
  docs/evidence/long/long-7-4096-*-2026-12-29T00-2[149]*.json
```
