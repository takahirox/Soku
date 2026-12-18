# Q4 prompt prefill on WebGPU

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
npm run bench:prefill
```

The [runner](../bench/prefill/run.js) bundles one [workload](../bench/prefill/workload.js)
for Node/Dawn and Chrome. A [test-only override](../bench/prefill/prepare.js)
runs the shared loader twice, once with original GGUF and once with split
weights. It preserves the adapter report. Production builds keep the
[layout selector](layout.md). Both checks require hardware. The benchmark
also requires committed sources. Keep the machine idle and use the same
physical GPU for both runtimes. The output files are
`artifacts/{verify-prefill,prefill}-{gguf,split}-{native,chrome}.json`.

## Execution and memory

[Generation](../src/model.js) accepts `prefill` modes `auto`, `serial` and
`batch`. The latter two are controls for tests and measurements. A Q4 model
with sufficient limits exposes `prefill(ids, signal, chunkSize)`, which
starts at position zero and returns one vector of logits. Both runtimes
use [the same graph](../src/qwen.js) for each layer, with shared weights,
cache, step uniform and output projection.

Automatic mode selects batch from **225 prompt IDs** for both Q4_0
layouts. A missing or redacted GPU name leaves the original GGUF path
eligible. Shorter prompts and FP16 stay serial. The backend requires
64 invocations in X, five storage buffers per stage, 32,768 workgroups
per dimension and 2 KiB of workgroup storage. It checks each shared
buffer and binding during model setup. Batch additionally requires
8 KiB of workgroup storage in total and a 622,592-byte activation
buffer and storage binding. If those extra limits are unavailable, even
a batch request uses serial. A device unable to run the serial graph
cannot load the model.

Before the first batch submission, the backend captures validation,
allocation and internal errors. On setup failure it destroys new buffers,
restores the byte count and pipeline cache and checks device health.
Automatic mode records the reason in `prefillFallback`, reports `serial`
and processes every ID from position zero. A later request can retry
setup. Forced batch reports the setup failure. Device loss, invalid
requests and errors during dispatch or readback propagate to the caller.

* Each submission processes up to 32 prompt IDs. Five gather dispatches
  select the appropriate embedding shard by ID. For each of 24 layers,
  workgroup Y selects a token for RMSNorm, RoPE and attention. The gated
  MLP applies SwiGLU independently to every row.
* A [Q4 projection](../src/q4.js) workgroup computes eight output channels
  for four tokens. Each lane decodes one packed word and scale per loop
  iteration, reuses those eight weights in four f32 dot products, then
  reduces the partial products in the same order as the single-row kernel.
  It reads the existing split planes or reconstructs the word directly
  from GGUF. No expanded matrix or duplicate weights persist. The last
  projection tile can compute up to three unused rows in allocated scratch.
  Only live rows enter normalization, RoPE, KV writes and attention.
* RoPE uses the chunk start plus the local row. A separate dispatch writes
  rotated keys and unrotated values to absolute cache slots before GQA.
  A query at t computes scores, maximum and softmax over 0 through t,
  including earlier chunks. The final chunk copies only its last residual
  to the serial output norm and Q8 head. Decode starts at the prompt length.
  A fresh prompt overwrites its visible prefix, including after cancellation.
* The 32-row allocation bounds each submission and gives eight projection
  tiles per channel group. The model reuses these buffers until device
  destruction. Extra storage is 32 × (4 × 896 + 2 × 128 + 2 × 4864)
  floats and 32 u32 IDs, or 1,736,832 bytes. The largest new binding is
  622,592 bytes. Host upload payload is 128 bytes plus an eight-byte
  uniform per chunk, excluding JS objects and driver staging. Workgroup
  storage peaks at 8 KiB. Dispatch Y is at most 32, with no increase to
  the existing maximum X or storage binding count. Stop is checked between
  completed chunks. Synchronous first-use setup can delay event handling.

## Correctness protocol

Packed gathers must match exactly. The [operator suite](../tests/operators.js)
uses independent FP32 references and the existing finite error bound
`abs(actual - ref) <= 2e-4 * (1 + abs(ref))` for contraction, reduction
and shader math, including an absolute floor near zero. It changes the last
input of a chunk and requires identical earlier attention outputs. The
real-model check uses the same bound for every logit because both kernels
preserve the reduction tree. It requires exact greedy IDs, compares cached
steps with identical feedback at chunk sizes 13 and 32, checks the pinned
[llama.cpp decisions](../tests/oracle.json) above one logit of margin at
matching prefixes, and exercises stop, reset, EOS, invalid inputs and
the 511 + 1 budget boundary.

For 225 and 480 IDs, automatic generation must dispatch the expected
gathers and tiled projections and match serial decode. A separate pass
feeds the pinned llama.cpp continuation to check every high-margin
decision, even after a low-margin disagreement. See the [oracle rebuild
instructions](validation.md#numerical-tests-and-oracle). The test injects
a gather setup failure with a previous prefix in KV, checks rollback and
serial replay, then exercises batch again. After interrupting a 480-ID
request it checks that a fresh 42-ID request uses serial and matches its
reference. [Unit tests](../tests/prefill.test.js) simulate NVIDIA, AMD,
Intel, Apple and unknown or redacted identities to check selection policy.
Only real adapter runs provide correctness or timing evidence for a GPU.

## Measurement protocol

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

## Both layouts on one adapter for #15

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

The 42-ID control remains serial in automatic mode. Forced short batch
timings are included in the raw records. The cutoff, tile size,
production layout selector and decode kernel are unchanged.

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
the paired experiment, lazy batch setup alone took 163 ms. Keep short
prompts serial to avoid that exposure. This cutoff is conservative.
Intermediate lengths were not benchmarked. Chrome reports a blank device
name, so the existing Apple Metal 3 signature can include other chips.
The speedups above apply only to the M4 Max tested. The same cutoff
now applies to the original GGUF layout on capable devices.

Tracked buffers increased from 436,635,144 to 438,371,976 bytes on first
batch use (also the peak), with 422,782,464 bytes of unchanged weights.
The warmed stop probe took 14.8 ms for one batch submission versus
3.2 ms for one serial submission in Chrome, and 14.3 versus 2.2 ms in
Dawn. These are individual observations. UI scheduling, synchronous
compilation and up to eight outstanding serial submissions can affect
real stop latency. A larger chunk would increase both the cancellation
interval and scratch requirement.
