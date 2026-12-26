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
18 MiB independently. These are requested sizes, not measured traffic.

Only the selected 3B schedule with tiled attention can opt in. The
[graph builder](../src/qwen.js) prepares serial and batch together at
load time, including the shared cache. A healthy failure releases the
transaction and recreates the original FP32 cache before submission.
Other attention schedules retain FP32 cache storage. The default builds
batch lazily. Compare load plus first use as well as the individual times.

[Resident replay](../bench/tiles/epilogue.js) snapshots penultimate-layer
inputs during an untimed real prefill. The pass timestamps exclude
snapshot and destination initialization. For each repeat use a separate
copy of the original residual and unrotated query. The current slab
overwrites its cache segment. B2 starts from the same prefix rounded
once to half. Use 32 full epilogues or 16 attention sequences per pass.
