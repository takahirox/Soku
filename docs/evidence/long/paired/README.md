# Matched measurements under contention for #70 AC3

**Diagnostic only.** These are observations on a shared GPU. Differences
between identical loads were large enough to change the apparent ordering
of engines. Use [Series 3](../../../benchmarks.md) for the last qualified
browser comparison. See [correctness](../3edb661/README.md) separately.

All 12 sessions completed, with 78 independent loads, 444 timed
requests and clear thermal and performance readings at all 156
endpoints. Outside GPU time exceeded 150 ms in 551/735 intervals
at 7B and 336/974 at 14B for the 4096 runs. The 8192 sessions were
quieter (2/380 and 5/732 respectively). They remain diagnostic by design.

On December 29, 2026, the AC-powered M4 Max (64 GiB, macOS 27.2.1
26B131) ran Node v26.12.1 with webgpu 0.6.2 and hardware Chrome
159.0.8154.113. Measured GitWeave commit
`0825fad0ea3d8c454b2046960ce7942422687ea1` added the paired runner.
The inference tree (`git rev-parse HEAD:src`) was
`d655732bd972875d0dd5a90377b6ea5d69ca660b`. Subsequent changes
are confined to reporting, tests and evidence. See the [five GGUF
downloads](shards.jsonl) and [pins](../../../../src/artifacts.js).
The GGUF and MLC downloads overlapped some earlier measurements.
The local load clock excludes network transfer. The first WebLLM slot
includes completion of its asset cache before that clock starts.

## Observed scaling

Each cell shows block 1 / block 2 in seconds for the **longest warm
request** at that capacity. The 512 control uses 480 + 17, the 4096
workload uses 3840 + 128 and the 8192 workload uses 7936 + 128. Both
live input and budget change across these rows. The linked reports give
all prompts, **cold local load**, first use, warm TTFT, GPU prefill and
decode rates. They include per-load conditions, allocations and sampled
host memory.

| Model | Capacity | Dawn | Chrome | Independent Chrome control | wllama | WebLLM |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | [512](0.5-512.md) | 0.32 / 0.30 | 0.37 / 0.33 | 0.35 / 0.30 | — | — |
| 0.5B | [4096](0.5-4096.md) | 9.01 / 10.19 | 9.03 / 9.47 | 11.07 / 9.28 | — | — |
| 1.5B | [512](1.5-512.md) | 1.32 / 0.78 | 0.69 / 0.78 | 0.67 / 0.77 | — | — |
| 1.5B | [4096](1.5-4096.md) | 16.08 / 15.41 | 13.88 / 15.83 | 13.49 / 18.58 | — | — |
| 3B | [512](3-512.md) | 1.78 / 0.60 | 0.99 / 1.56 | 0.96 / 0.81 | — | — |
| 3B | [4096](3-4096.md) | 17.78 / 18.04 | 21.48 / 16.33 | 15.03 / 16.19 | — | — |
| 7B | [512](7-512.md) | 2.05 / 1.50 | 1.57 / 1.51 | 1.51 / 1.52 | — | — |
| 7B | [4096](7-4096.md) | 25.65 / 20.82 | 28.25 / 31.28 | 29.33 / 20.59 | 38.36 / 29.77 | 26.17 / 25.58 |
| 7B | [8192](7-8192.md) | 47.67 / 46.66 | 50.79 / 46.61 | 46.31 / 46.55 | — | — |
| 14B | [512](14-512.md) | 3.17 / 3.09 | 3.08 / 3.08 | 3.09 / 3.09 | — | — |
| 14B | [4096](14-4096.md) | 53.77 / 42.58 | 50.64 / 38.65 | 41.36 / 38.83 | 52.20 / 47.10 | — |
| 14B | [8192](14-8192.md) | 98.73 / 99.38 | 92.26 / 92.17 | 91.95 / 91.96 | — | — |

Dashes indicate sessions outside the competitor matrix or unavailable
fixtures. At 4096 wllama 4.1.0 used the GGUF shards with FP16 KV and
offloaded all 29 or 49 layers. Its TTFT is unavailable because the API
streams text fragments. WebLLM 0.2.89 used [different q4f16_1
weights](../../../../bench/long/mlc.json) at 7B and has no registered
matching 14B library. Neither size had a verified Transformers.js q4 or
q4f16 fixture. See the [availability checks and metric definitions](../../../long-context.md#timing-protocol).
Competitor GPU prefill timestamps are unavailable.

At 4096 the two 7B Chrome control totals were 29.3 and 20.6 seconds.
In the second block the primary Chrome load took 31.3 seconds for the
same IDs. At 14B the first block's primary and control took 50.6 and
41.4 seconds. The measurements support no ranking or speedup claim.
File verification accounted for 108.7–115.3 seconds of the two primary
14B Chrome loads (115.6–125.0 seconds). Verification and long-prompt
prefill warrant separate investigation.

## Matching and interpretation

Each model and capacity ran serially under [the updated contention
guidance](https://github.com/takahirox/Soku/issues/70#issuecomment-8172319688).
Every slot created a fresh model and device or browser session. Each
block used identical production settings for Chrome and its independent
control. The second block reversed both slot order and warm workload
order. First use was always 42 + 17. A cold load allows OS file caches.
Greedy requests start at position zero with no inter-request KV reuse.
See the [schedule](../../../../bench/long/schedule.js), [Soku workload](../../../../bench/long/workload.js)
and [competitor adapters](../../../../bench/compare/browser.js).

The [report checks](../../../../bench/long/diagnostic.js) match each
actual prompt against the independent llama.cpp ID hashes, check full
budgets, hardware and capacities, and require repeatable IDs within each
engine and across Soku backends. wllama also requires zero cached tokens
and replayed IDs. WebLLM resets chat and checks streamed IDs. Cross-engine
answers can differ. No comparison assumes the same quantization or KV
precision across formats.

The activity traces contain runner and outside GPU milliseconds sampled
approximately every two seconds. Per-slot counts include overlapping
boundary intervals. Totals count each interval once. Each raw record
includes start and end `pmset -g therm` readings. These report warning
states. A clear reading cannot establish an idle GPU.
Requested bytes use the Soku generation counter or the sum of competitor
device requests. Allocation requests are cumulative and can depend on
order. Maximum sampled host bytes are Node RSS or Chrome JS heap during
Soku loading. These scopes differ and neither bounds peak memory.

## Reproduction and raw records

Follow the [run commands](../../../long-context.md#reproduction).
Reproduce each table from its trace and the raw slots listed in execution
order below. For example, from the repository root run

```sh
d=docs/evidence/long/paired
node bench/long/report.js --diagnostic "$d/7-4096.json" "$d"/7-4096-*.json
node --test tests/long-diagnostic.test.js
```

The tests recompute each report and check that the default reporter
keeps these sessions excluded. Retry a missing or invalid session with
both blocks after fixing the cause. A quiet period would allow a separate
qualified comparison. No further idle confirmation is needed for diagnostics.

| Model and capacity | Trace | Serial loads |
|---|---|---|
| [0.5-512](0.5-512.md) | [Activity](0.5-512.json) | [dawn 1](0.5-512-1-dawn.json) · [chrome 1](0.5-512-1-chrome.json) · [control 1](0.5-512-1-control.json) · [control 2](0.5-512-2-control.json) · [chrome 2](0.5-512-2-chrome.json) · [dawn 2](0.5-512-2-dawn.json) |
| [0.5-4096](0.5-4096.md) | [Activity](0.5-4096.json) | [dawn 1](0.5-4096-1-dawn.json) · [chrome 1](0.5-4096-1-chrome.json) · [control 1](0.5-4096-1-control.json) · [control 2](0.5-4096-2-control.json) · [chrome 2](0.5-4096-2-chrome.json) · [dawn 2](0.5-4096-2-dawn.json) |
| [1.5-512](1.5-512.md) | [Activity](1.5-512.json) | [dawn 1](1.5-512-1-dawn.json) · [chrome 1](1.5-512-1-chrome.json) · [control 1](1.5-512-1-control.json) · [control 2](1.5-512-2-control.json) · [chrome 2](1.5-512-2-chrome.json) · [dawn 2](1.5-512-2-dawn.json) |
| [1.5-4096](1.5-4096.md) | [Activity](1.5-4096.json) | [dawn 1](1.5-4096-1-dawn.json) · [chrome 1](1.5-4096-1-chrome.json) · [control 1](1.5-4096-1-control.json) · [control 2](1.5-4096-2-control.json) · [chrome 2](1.5-4096-2-chrome.json) · [dawn 2](1.5-4096-2-dawn.json) |
| [3-512](3-512.md) | [Activity](3-512.json) | [dawn 1](3-512-1-dawn.json) · [chrome 1](3-512-1-chrome.json) · [control 1](3-512-1-control.json) · [control 2](3-512-2-control.json) · [chrome 2](3-512-2-chrome.json) · [dawn 2](3-512-2-dawn.json) |
| [3-4096](3-4096.md) | [Activity](3-4096.json) | [dawn 1](3-4096-1-dawn.json) · [chrome 1](3-4096-1-chrome.json) · [control 1](3-4096-1-control.json) · [control 2](3-4096-2-control.json) · [chrome 2](3-4096-2-chrome.json) · [dawn 2](3-4096-2-dawn.json) |
| [7-4096](7-4096.md) | [Activity](7-4096.json) | [dawn 1](7-4096-1-dawn.json) · [chrome 1](7-4096-1-chrome.json) · [control 1](7-4096-1-control.json) · [wllama 1](7-4096-1-wllama.json) · [webllm 1](7-4096-1-webllm.json) · [webllm 2](7-4096-2-webllm.json) · [wllama 2](7-4096-2-wllama.json) · [control 2](7-4096-2-control.json) · [chrome 2](7-4096-2-chrome.json) · [dawn 2](7-4096-2-dawn.json) |
| [14-4096](14-4096.md) | [Activity](14-4096.json) | [dawn 1](14-4096-1-dawn.json) · [chrome 1](14-4096-1-chrome.json) · [control 1](14-4096-1-control.json) · [wllama 1](14-4096-1-wllama.json) · [wllama 2](14-4096-2-wllama.json) · [control 2](14-4096-2-control.json) · [chrome 2](14-4096-2-chrome.json) · [dawn 2](14-4096-2-dawn.json) |
| [7-512](7-512.md) | [Activity](7-512.json) | [dawn 1](7-512-1-dawn.json) · [chrome 1](7-512-1-chrome.json) · [control 1](7-512-1-control.json) · [control 2](7-512-2-control.json) · [chrome 2](7-512-2-chrome.json) · [dawn 2](7-512-2-dawn.json) |
| [14-512](14-512.md) | [Activity](14-512.json) | [dawn 1](14-512-1-dawn.json) · [chrome 1](14-512-1-chrome.json) · [control 1](14-512-1-control.json) · [control 2](14-512-2-control.json) · [chrome 2](14-512-2-chrome.json) · [dawn 2](14-512-2-dawn.json) |
| [7-8192](7-8192.md) | [Activity](7-8192.json) | [dawn 1](7-8192-1-dawn.json) · [chrome 1](7-8192-1-chrome.json) · [control 1](7-8192-1-control.json) · [control 2](7-8192-2-control.json) · [chrome 2](7-8192-2-chrome.json) · [dawn 2](7-8192-2-dawn.json) |
| [14-8192](14-8192.md) | [Activity](14-8192.json) | [dawn 1](14-8192-1-dawn.json) · [chrome 1](14-8192-1-chrome.json) · [control 1](14-8192-1-control.json) · [control 2](14-8192-2-control.json) · [chrome 2](14-8192-2-chrome.json) · [dawn 2](14-8192-2-dawn.json) |
