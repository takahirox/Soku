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
