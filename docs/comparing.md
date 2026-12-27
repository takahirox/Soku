# Comparing browser inference engines

For the matched same-engine trials, see the [128-row production
verification](slabs.md#production-default-for-63) and the
[Q6_K and attention evaluation](head.md). The browser comparison measures complete
engines and cannot isolate a kernel change.

The [latest results](benchmarks.md) compare local generation with the production
Soku defaults. Use the same series to evaluate a performance change. For a
small difference, repeat the comparison and inspect the spread and individual
trials before drawing conclusions.

For current commands, model selection, alternative fixtures and the Chrome
patch update see [Series 3](scaling.md). The sections below document Series 2.
Use its matching checkout when rerunning that protocol.

## Run on the reference Mac

Series 2 uses the existing Apple M4 Max Mac16,5 with 64 GiB, macOS 27.2.1
build 26B131 and Chrome 159.0.8154.108. Check the chip, model and memory with
`sysctl machdep.cpu.brand_string hw.model hw.memsize`, the OS with `sw_vers`
and Chrome at `chrome://version`. The runner checks the actual launched version.
Use the Node and npm versions in the [quickstart](../README.md#quickstart),
curl and several GB of free disk and memory. Close other GPU workloads.
Commit the sources to measure first.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm ci --ignore-scripts --prefix bench/compare
npm run bench:compare
```

The nested install isolates the three competitors, WASM and ONNX Runtime from
the demo and regular CI. On first use the runner downloads about 2 GB into
ignored `models/`. It checks SHA-256 even on cache hits. A failed download
or digest check stops the run. Check the identified file and its pinned source
before retrying. Do not commit these files or update a digest just to pass.
`npm run test:compare` exercises all four engines and the same rounds without
publishing data. It relaxes the OS and browser version check for
diagnosis. Hardware, engine and effective thread checks still apply.
`npm test` validates the protocol and published table without a GPU, network
downloads or the nested install.

Review the timestamped JSON in `artifacts/`. Inspect device details, logs,
counts, output text, timing outliers and failures. Run the exact report
command printed by the runner with that file. For example, to reproduce the
current report from the most recent archive on any machine, run the following
from the repository root.

```sh
npm run bench:report -- "$(find docs/evidence/compare -name '*.json' | sort | tail -1)"
git diff --exit-code -- docs/benchmarks.md
```

The command validates the series, recalculates summaries, archives new raw
bytes under [docs/evidence/compare](evidence/compare/) and generates the
latest Markdown. It refuses to replace a different archive at the same
timestamp, roll back to older evidence or publish without matching Soku and
wllama GPU outputs on every fixture. Review and commit both files.
Keep failed attempts separate and describe errors, attempted fixes and
retry conditions in the PR. An unsupported engine gets N/A and its error.
A failed workload gets no ratio. Never substitute CPU or software GPU results.

If the Mac is unavailable, keep the previous results and follow the
[development flow](development-flow.md#implement-and-validate). When the
browser, OS, hardware, dependencies, models or methodology change, increment
`protocol.series` and update the [reference and checks](../bench/compare/protocol.js),
[package pins](../bench/compare/package.json) and nested lockfile,
[artifact URLs](../bench/compare/assets.js), [digests](../bench/compare/hashes.json)
and these notes as applicable. Record the reason for the new series in the
PR. Run verification and establish a fresh comparison before updating the
table. Preserve all older evidence. To regenerate an older series use its
reporting checkout, including that archive and the matching protocol.

## Measurement

Series 2 changes streaming, timing boundaries, thread selection, warmups
and engine residency. Keep [Series 1](evidence/compare/2026-12-20T10-16-45.097Z.json)
as historical evidence. Its wllama text events and WebLLM direct forwards
cannot serve as a common sampled-ID baseline.

- Use the same [Qwen chat format](../src/tokenizer.js) and [oracle prompts](../tests/oracle.json).
  The counting prompt has 42 IDs and the repeated-tag prompt has 225.
  Request 17 generated IDs on both and 49 on a second counting run. Use
  batch one, 512 context where configurable, no drafting and no reused prompt.
  Reject prompt differences, early EOS, wrong budgets, control IDs, invalid
  text, prompt echo, inconsistent greedy output and mismatched GGUF answers.
  These checks cover the workload, not general answer quality.
- The loopback server serves only allowlisted assets. Chrome blocks external
  traffic, service workers, WebSockets and HTTP during generation. Each load
  gets a fresh context. Only one engine is loaded at a time in primary runs.
  Shuffle engines, then repeat in reverse order. Per load, run two warmup
  rounds and four measured rounds, independently shuffling all three fixtures
  in each round. Each reported median pools eight measured trials. Raw
  sequence numbers preserve the actual order. Ready time includes import,
  verified local loading and setup. Load time excludes import. File downloads
  are separate and OS caches can be warm.
- Start the page clock before formatting and tokenization, after any explicit
  reset. First ID ends on delivery of the first sampled ID. First text is
  the first nonempty detokenized piece available to the caller, before UI
  rendering. Total ends when the full stream and generation call finish,
  including text handling and any final usage chunks. Verification is outside
  this interval. Include worker hops, scheduling and API overhead.
- ID decode measures delivery during streaming, including intervening adapter
  work. Compute `1000 * (N - 1) / (lastIdMs - firstIdMs)`. Compare only
  complete ID streams. Text chunk counts never establish ID boundaries.
  Use unrounded medians for ratios. Native counters below have different
  boundaries and receive no ratios.
- Observe hardware device creation, queue submissions and read-mode
  `mapAsync` calls on the page or in the wllama worker. Require actual
  submissions on non-fallback Apple Metal during every request. Where IDs
  are available, record counts through first ID and full request. Their
  difference covers subsequent decode and any completion work. Mapping
  counts measure requests, without isolating bytes, stalls or GPU time.
  Hardware activity alone cannot establish placement of every operation.

### Adapter boundaries

- **Soku** uses production [load and generate](../src/model.js) from position
  zero, GPU greedy selection and streaming UTF-8 decoding. The callback
  delivers each ID with its piece. Native prefill covers the prompt through
  first prediction, excluding tokenization. Both fixtures now use
  [batched prefill](prefill.md) on the reference Mac. Native decode
  uses internal first/last sample timestamps.
- **wllama 4.1.0** uses raw `createCompletion` with temperature zero,
  repetition penalty one, one sequence, 512-token processing batch,
  f16 K/V, no prompt cache and zero reported cached or drafted tokens.
  Normal OpenAI text chunks omit IDs even with `return_tokens`. Check
  prompt tokenization, predicted and usage counts and retokenize the whole
  answer. For each distinct prompt, budget and answer per load, separately
  replay with `logprobs: 1` and require the actual `logprobs.content[].id`
  sequence, text and stop reason to match. This keeps probability work out
  of normal timing. The replay verifies deterministic output, without
  exposing the timed request's ID timestamps. Report llama.cpp `prompt_ms`
  and `predicted_per_second` (N−1 intervals in `predicted_ms`) separately.
- **WebLLM 0.2.89** resets chat and streams raw `completions.create` through
  the pinned Qwen2 0.5B v0_2_87 library. Its top-p sampler floors temperature
  zero to 1e-6. Use top-p 1e-5, seed 42 and repetition penalty one. This is
  a near-greedy path. Read the pinned pipeline's committed `outputIds` at
  each public yield, requiring one new ID per recorded ID event and the
  complete sequence at finish. This read-only internal field needs checking
  on upgrades. Verify prompt IDs, usage and final decoding separately.
  Native usage times include prefill through first sampling and subsequent
  forward/sample steps, excluding commit and stream delivery.
- **Transformers.js 4.3.2** uses ONNX Runtime Web WebGPU, fresh `generate`,
  one beam, no sampling, neutral repetition penalty and no past state.
  The dynamic graph has no separate 512-token capacity setting here.
  `TextStreamer` skips the prompt and reports tokens before decoding. Its
  text callback can wait for word boundaries or final flush. Match IDs
  to the returned sequence and text to its decoding. Separate native
  prefill and decode counters are unavailable through this API.

## Series 2 results

Only Soku and wllama use the same verified 408.9 MiB GGUF Q4_0.
WebLLM's 265.1 MiB MLC q4f16_1 and the 749.7 MiB ONNX q4 graph have
different weight layouts and precision paths. Outputs differ on repeated
tags. Treat those as practical comparisons of Qwen2.5-0.5B-Instruct on
this Mac. They do not isolate a kernel or quantization effect.

### Configuration and residency controls

Run `npm run bench:compare -- --audit` for isolated configurations and
`npm run bench:compare -- --resident` to keep the four selected engines
loaded concurrently in separate contexts. Run only one request at a time.
These controls use one load, two warmups and eight measured rounds per
fixture. Their JSON records are diagnostic only. Archive them separately
from report inputs. The audit's order indexes its engine array.

The [December 21 audit](evidence/compare-controls/audit-2026-12-21T05-31-56.498Z.json)
at `89ca1152bf080b0948a3b62b5f88e196b9af9e99` measured the following
wllama full-request times in ms, median [min–max].

| FlashAttention | Threads | 42 → 17 | 225 → 17 | 42 → 49 |
| --- | ---: | ---: | ---: | ---: |
| Auto | 1 | 135.3 [133.1–147.1] | 167.3 [164.6–189.9] | 305.5 [296.9–332.0] |
| Auto | 4 | 135.4 [131.9–147.4] | 166.4 [163.5–169.2] | 315.2 [306.8–342.7] |
| Auto | 8 | 131.4 [129.8–164.8] | 164.5 [163.0–185.5] | 296.7 [294.1–320.2] |
| Off | 1 | 135.8 [134.1–137.5] | 166.8 [162.2–186.4] | 297.2 [289.7–334.4] |
| Off | 4 | 134.6 [130.0–138.5] | 167.0 [162.6–170.7] | 302.2 [290.1–332.5] |
| Off | 8 | 129.7 [127.4–140.5] | 165.4 [161.1–169.5] | 286.0 [282.4–322.4] |

All six settings matched Soku's IDs and logged 25/25 layers and the KV
buffer on WebGPU, plus CPU buffers. In the pinned bridge `flash_attn: true`
means automatic. Logs confirm Flash Attention enabled, then report CPU
assignment for a specific K/V-row operation and disable that unsupported
optimization. No forced mode was used. The default half of browser hardware
concurrency gave eight effective threads. With FlashAttention off it had
the lowest median on both counting workloads and was within 0.9 ms of
automatic on tags. Use this setting throughout. Ranges overlap.

The verified 460.6 MiB ONNX q4f16 graph loaded on WebGPU. On both counting
workloads it echoed the question and stopped at ID 151645 on step 14
in every trial. Its tag run completed (273.4 ms median vs q4's 313.1 ms).
The same input IDs and generation settings worked on all three workloads
with q4, so use q4 throughout. The source of the echo remains unresolved.

The [resident control](evidence/compare-controls/resident-2026-12-21T05-33-46.512Z.json)
at `68af419b7cbc2d6a68b4ad96ce3255b5263fe9b2` changed median totals by
−1.0% to +1.8% against the same isolated audit settings. The two runs
also differ in order and time. No large residency effect was evident.
The primary comparison retains isolated loads and balances order.

### Before short-prompt batching on December 21, 2026

Both the [first run](evidence/compare/2026-12-21T05-35-21.023Z.json) and
[repeat](evidence/compare/2026-12-21T05-36-12.737Z.json) used
`fc239ef65397db5f7be431c0d431491217edac56` on the reference Mac.
Each pair below gives first run / repeat medians.

| Engine | 42 → 17 total ms | 225 → 17 total ms | 42 → 49 total ms | 42 → 17 ID decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Soku | 148.1 / 147.7 | 202.7 / 203.1 | 261.9 / 264.9 | 300.2 / 301.1 |
| wllama | 133.1 / 136.4 | 166.6 / 169.8 | 292.5 / 293.6 | N/A |
| WebLLM | 91.2 / 93.0 | 132.7 / 137.2 | 240.4 / 248.6 | 217.5 / 212.5 |
| Transformers.js | 246.6 / 245.3 | 302.5 / 299.0 | 666.5 / 650.9 | 76.8 / 77.4 |

The original two fixtures retained the Series 1 order for median total
time in both runs. WebLLM finished first, then wllama, Soku and
Transformers.js. With 49 generated IDs, Soku finished before wllama
despite later first text. Both GGUF engines returned identical IDs
and text on every fixture.

Soku's roughly 300 tok/s short-prompt result persisted. It led WebLLM
and Transformers.js in observed ID delivery. A four-way decode ranking
is unsupported. The median final wllama text interval on the short run
was 0.063 ms and 0.060 ms on repeat, consistent with buffering. Its
native rates were 201.9 and 197.1 tok/s and use different boundaries.
For the repeat, Transformers.js delivered the first ID at 37.8 ms and
first text at 64.2 ms. Using either event as a proxy for the other would
hide that delay.

On the repeat's short prompt, Soku submitted 42 times through first ID
and 16 more times through completion. WebLLM submitted 8 then 128 more.
Both requested 17 read mappings in total. These counts show different
scheduling patterns. They cannot attribute the gap to a particular kernel,
readback cost or worker overhead.

### Short-prompt batching on December 21, 2026

The [first run](evidence/compare/2026-12-21T06-46-25.111Z.json) at
`aefe5dc6d32844092fe5c7858b9decfac04f3a96` and
[repeat](evidence/compare/2026-12-21T06-57-44.428Z.json) at
`2e49d19e88771a4ab91b109b4bc2a1d5ba8460e1` used identical production
sources. The [report](benchmarks.md) uses the repeat. Each cell shows
Soku medians before / first run / repeat. The baseline is the previous
Series 2 repeat above.

| IDs | First ID ms | Total ms | ID decode tok/s |
| --- | ---: | ---: | ---: |
| 42 → 17 | 94.6 / 22.9 / 22.7 | 147.7 / 80.1 / 76.5 | 301.1 / 279.8 / 296.5 |
| 225 → 17 | 117.4 / 118.8 / 117.0 | 203.1 / 209.1 / 202.5 | 186.9 / 177.1 / 187.8 |
| 42 → 49 | 94.8 / 22.9 / 22.4 | 264.9 / 203.3 / 196.1 | 282.1 / 266.0 / 276.4 |

Soku now submits twice through the first counting ID and still submits
once per subsequent prediction. WebLLM delivered the first ID earlier
(17.8 ms for 42 → 17 on repeat). Soku delivered subsequent IDs faster
(296.5 vs 214.1 tok/s) and finished both counting workloads first in
both runs. On the shorter repeat wllama took 132.1 ms and Transformers.js
244.5 ms. Timed wllama ID delivery is still unavailable. WebLLM retained
the lead on 225 IDs.

The first run showed lower Soku decode rates across all workloads,
including the unchanged 225-ID path. The repeat's ranges overlap the
previous Series 2 ranges for all three. The [paired measurements](prefill.md#checking-decode-variability)
also show variability with identical decode kernels. There is no evidence
here for a decode speedup. The counting gain comes from prompt processing.
