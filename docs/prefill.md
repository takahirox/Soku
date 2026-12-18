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
for Node/Dawn and Chrome. It writes per-runtime JSON to
`artifacts/{verify-prefill,prefill}-{native,chrome}.json`. The benchmark
requires committed sources and rejects fallback or software adapters.
Keep the machine idle and use the same physical GPU for both runtimes.

## Execution and memory

[Generation](../src/model.js) accepts `prefill` modes `auto`, `serial` and
`batch`. The latter two are controls for tests and measurements. A Q4 model
with sufficient limits exposes `prefill(ids, signal, chunkSize)`, which
starts at position zero and returns one vector of logits. Both runtimes
use [the same graph](../src/qwen.js) for each layer, with shared weights,
cache, step uniform and output projection. FP16 uses serial generation.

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

## Measurement protocol

The three prompts are the pinned English counting request (42 IDs), the
64 tag pairs in the repeated-tags fixture (225) and the same text with
another 85 pairs and newlines (480). The raw records include every input
and output ID. Use 512 slots, 16 new tokens, temperature zero and seed 42.
Run fresh-model first use for each path on short and long inputs. Load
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

## Validation of the selected path

The measured source is `e9735150aa12b6205df3c570656d089264f179ec`.
The evidence commit changes documentation only. To check equivalence,
run the following from the repository root.

```sh
git diff --exit-code e9735150aa12b6205df3c570656d089264f179ec HEAD -- src web scripts bench tests package.json package-lock.json .github/workflows
```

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

The hosted workflow still needs a PR head. After merge and Issue closure,
verify the deployed revision on [Pages](https://takahirox.github.io/Soku/)
with download and cached loads, both prompt lengths, stop/reset, metrics,
network and console checks.

## Hardware results and decision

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

Use 32-row chunks **from 225 prompt IDs** on the validated split Q4
signature. This is the lowest measured long workload. The 42-ID batch
also won on a warm driver, but first pipeline creation can cost more
than its entire serial prompt. In an exploratory native run before
the paired experiment, lazy batch setup alone took 163 ms. Keep short
prompts serial to avoid that exposure. This cutoff is conservative.
Intermediate lengths were not benchmarked. Chrome reports a blank device
name, so the existing Apple Metal 3 signature can include other chips.
The speedups above apply only to the M4 Max tested. Other signatures,
FP16 and insufficient compute limits keep serial prefill.

Tracked buffers increased from 436,635,144 to 438,371,976 bytes on first
batch use (also the peak), with 422,782,464 bytes of unchanged weights.
The warmed stop probe took 14.8 ms for one batch submission versus
3.2 ms for one serial submission in Chrome, and 14.3 versus 2.2 ms in
Dawn. These are individual observations. UI scheduling, synchronous
compilation and up to eight outstanding serial submissions can affect
real stop latency. A larger chunk would increase both the cancellation
interval and scratch requirement.
