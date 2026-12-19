# Greedy token selection on WebGPU

## Protocol and decision rule for #17

From a clean checkout with [Node, npm](../README.md#quickstart), hardware
WebGPU, native Dawn and Google Chrome, close other GPU workloads and run

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run models
npm run test:gpu
npm run test:real
npm run test:smoke
npm run test:prefill
npm run test:decode
npm run bench:decode
```

The [runner](../bench/decode/run.js) writes
`artifacts/{verify-decode,decode}-{native,chrome}.json`. Timing requires
committed sources, a non-fallback adapter and the same physical hardware
throughout. Both runtimes use [one workload](../bench/decode/workload.js),
the normal SHA-256 checks and the prefill benchmark's private layout
override. Neither the CLI nor the UI exposes an experiment switch.

**Primary** is Chrome Q4_0 with split weights (the production layout on
this M4 Max), the 42-ID counting prompt and serial prefill. Secondary
cases cover Chrome with original GGUF weights, native Dawn with both
layouts and the 225-ID tag prompt with 32-row batch prefill in every
runtime/layout. Use temperature zero, seed 42 and 17 generated tokens
including the first prediction to measure 16 autoregressive steps.
Check every emitted ID, streamed text, stop reason, prompt and path.
If EOS truncates a case, retain the greedy data and separately feed the
16 counting continuation IDs with EOS suppression, still predicting
at every step. Compare only like workloads.

Use one verified load per runtime/layout, record shared setup through
queue completion, measure the incremental lazy selector setup and record
first uses separately. Both timed paths reuse the same device, weights,
KV buffers and pipelines. After one warmup per arm per case, alternate
CPU-first and GPU-first for seven pairs starting CPU-first. Report
min/median/max and strict paired wins. Decode rate counts intervals
between first and last emitted tokens. TTFT starts before tokenization.
Total time wraps generation including stream delivery. Allocation is
the sum of requested GPU buffer sizes, excluding driver and JS overhead.
The [isolated tail](../bench/decode/selection.js) uses a resident synthetic
vector with the last ID winning. Time 32 sequential predictions per arm
per pair through mapping and selection, including encoding and submission.
These are host elapsed times through completion, without GPU timestamps.

**Adopt only** if correctness checks pass, primary median GPU decode
throughput divided by CPU median is at least 1.05 with at least five
of seven wins, secondary median throughput never falls by more than 5%
or TTFT rises by more than 5% without explanation, and setup and memory
costs are acceptable. Missing hardware evidence blocks the decision.
Keep CPU selection by default unless the entire gate passes.
