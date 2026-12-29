# Inference design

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

The [long-context study](long-context.md#tuned-long-prefill-73) extends
the 128-row fused graph and projection tiles to the 7B and 14B
geometries. On slabs of at least 64 rows, one workgroup handles two
tokens and every query head in one KV group. Each stripe scores one key per lane
and accumulates 128 output channels. A single FP32 panel holds K
and then V for all stripes. At seven heads the 16-key version uses
224 lanes and 9,984 bytes of workgroup storage. At five heads the
8-key version also stages queries and uses 80 lanes and 9,856 bytes. Short slabs use combined attention. Device limits and
shader setup govern eligibility independently of Q4 weight layout.

The [subgroup experiments](subgroups.md) use the same browser and native
device setup and batch graph. They leave the serial decoder unchanged.

The [3B packing study](reuse.md) tests an alternative Q4 order shared
by prefill and decode and measures its loading and buffer costs.

The CLI runs JavaScript on Node with native Dawn bindings. The browser
uses the same ECMAScript modules with its built-in WebGPU API. This keeps
the model, WGSL and sampling code identical and avoids a second toolchain
or WASM bridge. esbuild bundles both entry points. The CLI executable needs
Node and the installed native module. The browser build is self-contained.

## Pinned inputs

The loader checks the entire file against [the allowed hashes](../src/artifacts.js)
before interpreting the little-endian GGUF v3 directory. It checks alignment
(default 32 bytes), byte ranges, overlaps, block divisibility, metadata and all
tensor names, dimensions and formats. The original four files have
151,936 vocabulary entries and two KV
heads. The split [7B and 14B checkpoints](../src/artifacts.js) have
152,064 entries and four and eight KV heads respectively. They share
the 151,387 BPE merges and single-turn chat format. GGUF declares
8,192 positions for FP16, 32,768 for the original Q4 files and 131,072
for the split Q4 files. Soku allocates only the requested capacity.

| Official file | File bytes | SHA-256 |
| --- | ---: | --- |
| qwen2.5-0.5b-instruct-q4_0.gguf | 428730208 | `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed` |
| qwen2.5-1.5b-instruct-q4_0.gguf | 1066227232 | `dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb` |
| qwen2.5-3b-instruct-q4_0.gguf | 1997879712 | `670d82d0fbee6289b661eb323612c65bd2e97ec8c65cdbd9131aa44d30e9816a` |
| qwen2.5-0.5b-instruct-fp16.gguf | 1266425696 | `8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc` |

| Size | Tensors | Layers | Width | FFN | Query heads × channels | KV width | Q4 file output |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0.5B | 291 | 24 | 896 | 4864 | 14 × 64 | 128 | Q8_0 |
| 1.5B | 339 | 28 | 1536 | 8960 | 12 × 128 | 256 | Q6_K |
| 3B | 435 | 36 | 2048 | 11008 | 16 × 128 | 256 | Q6_K |
| 7B | 339 | 28 | 3584 | 18944 | 28 × 128 | 512 | Q6_K |
| 14B | 579 | 48 | 5120 | 13824 | 40 × 128 | 1024 | Q6_K |

All GGUFs store separate embedding and output tensors. The 1.5B and 3B
files have 197 and 253 Q4_0 matrices respectively, one Q6_K output and
141 and 181 F32 vectors. The [model configuration](../src/gguf.js)
sets every shape in the shared graph. RoPE rotates half a head per group.
Each lane pairs two channels separated by half the head width. The
absolute position is the chunk start plus its row. Only KV heads write
rotated keys and unchanged values at that position. The [RoPE table
experiment](rope.md) changes coefficient retrieval for batch prefill only.
The serial graph always computes FP32 sine and cosine directly.
Attention scales by the inverse square root of the channel count, maps
5 to 8 query heads to each KV head and uses 64 or 128 lanes for decode.

[3B tiled attention](attention.md) reuses the FP32 cache and uniform
buffer. Each group processes four query rows and up to 16 keys at
a time, updating a running maximum, weighted output and denominator.
Fused mixed 3B prefill and the split models use tiled attention. Insufficient
workgroup limits or a recoverable setup error retain the original shader.
In a batch, the first uniform word supplies the live row count and the
second supplies the absolute chunk start.
Single-token embedding still uses the first word for its local row.

### 0.5B checkpoints

Matrix dimensions below are GGUF order, with contiguous input channels
first. Block tensors have the prefix `blk.0.` through `blk.23.`.

| Tensor | Dimensions | Q4 file | FP16 file |
| --- | --- | --- | --- |
| token_embd.weight | 896 × 151936 | Q4_0 | F16 |
| output.weight | 896 × 151936 | Q8_0 | F16 |
| output_norm.weight | 896 | F32 | F32 |
| attn_norm.weight, ffn_norm.weight | 896 | F32 | F32 |
| attn_q.weight, attn_output.weight | 896 × 896 | Q4_0 | F16 |
| attn_k.weight, attn_v.weight | 896 × 128 | Q4_0 | F16 |
| attn_q.bias, attn_k.bias, attn_v.bias | 896, 128, 128 | F32 | F32 |
| ffn_gate.weight, ffn_up.weight | 896 × 4864 | Q4_0 | F16 |
| ffn_down.weight | 4864 × 896 | Q4_0 | F16 |

Q4 has 169 Q4_0 matrices, one Q8_0 matrix and 121 F32 vectors.
FP16 has 170 F16 matrices and the same vector types. Each quantized
block starts with a half scale followed by 32 values. Q4_0 uses low and
high nibbles for the first and second groups of 16, offset by 8. Q8_0
uses signed bytes. The original path reads the 18- and 34-byte blocks
from u32 storage and unpacks only the terms in use. F16 weights and scales
use `unpack2x16float`. All accumulation, residuals and KV use f32.
Batched Q4 projections can narrow local inputs and expand weights in
FP16 with the [mixed-precision schedule](mixed.md). On the fused 3B, 7B and 14B
paths the [RMSNorm and SwiGLU stores](precision.md) clamp FP32 results
to the finite half range and round directly into reusable FP16 slabs.
The grouped QKV, gate/up and down kernels load these operands directly.
All production panel products and sums use FP32.

The [arithmetic study](products.md) documents per-layer range checks
and the experimental short-dot and direct-conversion paths.

For verified Q4 checkpoints, [the split layout](layout.md) is selected on
non-fallback WebGPU adapters reporting vendor `apple`, architecture
`metal-3` and device `apple-m4-max` or an empty device string (as observed
in Chrome). Chrome can group multiple chips under that signature. Only
one M4 Max was measured. Other signatures retain the original path.
The shared loader reports `weightLayout` as `split` or `gguf`. It copies
each Q4 shard's codes and raw scale bits into two planes before upload.
Eight lanes now read a 64-channel slice with one packed word per lane.
The Q8 and Q6_K heads and F16/F32 tensors retain their GGUF bytes. Downloads,
verification, manual inputs and browser cache entries still use GGUF.

## Batched 3B gate and up

The [gate study](gate.md) selected unsplit FP32 FMA with direct FP16
SwiGLU storage. Complete tiles cover 32 rows. A remainder of 1–16
uses a guarded 8 or 16 row shader. Its constant row offset equals
the completed prefix length, 0, 32, 64 or 96 at the default capacity.
Larger remainders keep the full arithmetic tile and guard
loads and stores. Guarded dispatches share the slab length uniform.
Failed setup retries the original fused dot pair with the selected
down kernel before considering further fallbacks.

The [shared loader](../src/model.js) selects 128 rows for optimized
mixed 3B, 7B and 14B. The original workgroup order is unchanged. The 256-row plan
remains an experiment. A smaller request chunk leaves capacity intact.
A short final slab passes its actual length and absolute start to
the shaders. The last live residual feeds prediction.

## Batched 3B FFN down

The [down study](down.md) selected eight independent groups along K
for each 16-row, 32-channel output tile. The panel kernel widens staged
half operands, transposes four channel vectors in registers and uses
FP32 vector FMA. One FP32 scratch buffer serves every layer and slab
(8 MiB at 128 rows, 4 MiB at 64). A second dispatch combines all
partials in order and adds the residual once. This adds one dispatch
per layer per slab within the existing submission. Cancellation still
checks between slabs.
Scratch scales with capacity × 8 × 2048 × 4 bytes. The experimental
tile permutations preserve physical grids, logical output strides,
partition coverage and summation order.

The wider schedule requires shader-f16, compatible geometry, enough
workgroup storage and a bindable scratch buffer. It adds no adapter
identity check. Unsupported schedules and transactional setup failures
retry the previous narrow fused graph before further fallback. The
other projections, checkpoint layouts, smaller defaults, serial FFN
and KV precision are unchanged.

On eligible 3B, 7B and 14B graphs the [selected epilogue](epilogue.md) combines
the second dispatch with the next layer's attention normalization in
one 128-lane workgroup per row. Only live rows enter the fused dispatch.
The final layer still writes the residual for the serial output head.
Tiled attention writes saturated FP16
vectors for the guarded projection. KV remains FP32 by default.
Serial and batched graphs bind one cache type for the lifetime of a model.
A failed optional setup discards both graphs before any GPU submission.

## Single-token FFN

For either Q4 layout, the shared graph uses one `ffn.swiglu` dispatch
per layer during serial prefill and decode. Each group handles eight
rows, sharing input loads across the gate and up projections. It writes
one FP32 activation vector directly for the down projection. Default
0.5B greedy decode uses 249 dispatches in one submission per prediction.

Fusion requires the existing compute limits and at least 4 KiB of
workgroup storage. The kernel uses 64 invocations, four storage
bindings and FFN width / 8 groups. It adds no adapter identity requirements.
The graph prepares all layer bindings before execution. If optional setup
fails on a healthy device or the limits are insufficient, the graph uses
the original projections and SwiGLU (297 dispatches per 0.5B greedy prediction).
Device loss and execution errors propagate. The FP16 checkpoint keeps
separate projections. See [single-row FFN measurements](fusion.md) and
[batched QKV and FFN fusion](combined.md).

## Q8 output projection

The [Q8 kernel](../src/q8.js) uses eight lanes per vocabulary row and
eight rows per workgroup. Each lane reads a four-byte code word from
each block in a pair, reconstructing unaligned words in registers.
It sign-extends each byte and uses FP32 arithmetic with the original
half scale. All five shards still feed the same logits buffer at the
last prompt position and every decode step.

Use this path for the validated Q8 output with 896 columns and whole
eight-row groups on non-fallback adapters passing the existing compute
limits. It needs 64 lanes, 1 KiB shared memory and three storage bindings.
Build all five bindings together before inference. A setup failure on a
healthy device retries with the scalar GGUF kernel using the same buffers.
Unknown fallback status and fallback adapters also use scalar. Device
loss and execution errors propagate. Selection is independent of Q4
layout, vendor, prefill and sampling. Only one M4 Max was measured.
See [the Q8 controls, evidence and limitations](q8.md).

## Q6_K output projection

The [packed Q6_K head](head.md) processes four vocabulary rows per
64-thread workgroup at widths 2048, 3584 and 5120 and eight at width 1536 on hardware
adapters. It preserves the full FP32 logit buffer and aligned output
shard boundaries. Unknown or fallback adapters and optional setup
failures use the scalar one-workgroup-per-row path on identical bytes.

The Q8 byte kernel cannot read Q6_K. Each 210-byte block encodes
256 weights with 128 bytes of low nibbles, 64 bytes of high bits, 16 signed
sub-block scales and one trailing half scale. The shader reconstructs
each six-bit value, subtracts 32 and applies both scales in f32. There is
no weight conversion or reduced precision cache. The largest 3B output
shard is 52.5 MiB. The Q4 layout selection, FFN fusion, batched prefill
and greedy selection still apply.

## Browser loading

The selector defaults to 3B. Split downloads (7B and 14B) stream
to separate temporary OPFS entries under a per-model lock. Each
file is hashed in 8 MiB slices. The loader checks split indices,
counts and directory consistency before preparing the GPU. It reads
only the current weight range for upload. Local files follow the
same bounded path. Failed transfers close writers and discard staging.
For the original single-file downloads, the following policy applies. Only **Load model** requests weights. It uses the
same [revision, filename and hash](../src/artifacts.js) as the CLI and
comparison fixtures. The browser streams into one fixed-size byte array,
rejecting short and oversized responses. The shared loader requires the
selected variant's digest before saving or preparing GPU resources.
**Choose GGUF** instead detects the verified local variant, including
0.5B FP16, and skips persistence.

Use hardware WebGPU on HTTPS or localhost. Budget several times the GGUF
size for host and GPU memory during setup, plus browser storage for each
cached file. If the device runs out of memory or hits a compute limit,
choose a smaller download and click **Load model** again. Changing the
selection releases the previous GPU device and disables generation until
the new model is ready. The loaded label shows the actual size and format.

[The cache coordinator](../web/checkpoint.js) takes an exclusive Web Lock
named for the pinned OPFS file, `soku-<sha256>.gguf`. Each size has its
own lock and `.part` file. The original 0.5B cache key still works.
Reads, retries and clearing wait for pending persistence of that size
across tabs. Clear removes only the selected cache and temporary file.
An explicit load with inaccessible storage can still run from memory. Only a verified download starts a save.
The writer streams views of the same GGUF into a temporary entry, closes
it, checks its size and moves it to the established name. The UI reports
success only after publication. A page hide signals cancellation and the
next lock holder removes abandoned staging data. Committed files undergo
the usual size and SHA-256 checks on every load.

The caller gets the model once the ordinary loader finishes GPU setup.
The lock holder awaits the save independently and reports failure without
invalidating inference. A new selection ignores older notices. Device
creation still follows validation in both runtimes. See the
[loading experiment](loading.md) for the measured tradeoff.

## Execution

1. [The tokenizer](../src/tokenizer.js) implements the pinned template's
   single-user branch with its default system message and assistant prefix.
   It matches the GGUF vocabulary's control and user-defined tokens
   literally, including adjacent `<tool_call></tool_call>` tags. Remaining
   text uses Qwen2 segmentation, reversible byte encoding and the file's
   merge ranks. A streaming UTF-8 decoder joins bytes split across tokens.
2. [The backend](../src/gpu.js) owns device selection, buffers, pipelines,
   bindings, dispatch and readback. [The forward pass](../src/qwen.js)
   builds an ordered list of these operations once. A future backend can
   implement the same allocation and dispatch interface with kernels
   selected by operation and shape. There is no CPU model fallback.
3. The embedding initializes the residual. Each block applies RMSNorm
   (epsilon 1e-6), biased Q/K/V projections and split-half RoPE (base
   1,000,000). Groups of query heads share each KV head. Each head attends
   through the current position with scaled, max-shifted softmax. Output
   projection adds to the residual. A second RMSNorm feeds a SwiGLU gate
   and up projection, then a down projection with residual addition.
4. [Generation](../src/model.js) uses [batched prefill](prefill.md) for
   verified Q4_0 prompts of at least **16 IDs after formatting** when the
   device supports batching. Chunks contain up to 128 IDs on optimized
   3B, 7B and 14B and 64 on smaller models. On Q4 models
   the loader requests `shader-f16` when advertised and retries device
   creation without it if needed. The [measured panels](mixed.md#screening-results)
   vary by projection and model width. With sufficient bindings, one
   dispatch writes biased Q, K and V and another computes gate/up and
   SwiGLU together. A failed direct-store setup first retries fusion with
   FP32 storage. A healthy device can retry separate mixed panels if
   combined setup fails. Missing half support or failed mixed setup
   selects the 16 × 32 × 32 FP32 graph. Limited
   activation bindings can require the original four-token, 32-row graph.
   Even a one-token user message clears
   this threshold with the pinned chat template. Eligible 3B, 7B and 14B models
   prepare both graphs together at load. If limits, compilation or
   allocation prevent 128 rows on a healthy device, the loader retries
   the same optimized graph at 64 with a fresh shared FP32 cache before
   considering FP32 attention output and separate RMSNorm. That latter
   fallback and the other models build the batch graph on first use.
   Both GGUF and split weights qualify, even
   when adapter identity is unavailable. The signature above only selects
   the weight layout. Shorter prompts, FP16 and devices with insufficient
   batch limits use serial prefill. If batch setup and recovery fail on a healthy
   device, automatic mode releases the temporary resources, records
   `prefillFallback` and processes the prompt serially from position zero.
   Device loss and execution errors propagate. Both paths run the final norm
   and vocabulary projection only at the last prompt position.
   Each subsequent step uses the newest ID and previously written KV.
   At temperature zero, the GPU selects the first token after either
   prefill path and every subsequent token by default.
   Generation ends at the requested limit, cancellation,
   im_end (151645) or endoftext (151643). EOS is excluded from output counts.

## Token selection

The browser and native CLI share the `generate` default of `selection: 'gpu'`.
Greedy generation copies and maps 8 bytes per prediction, including EOS.
Callers can set `selection: 'cpu'` for diagnostics or comparisons. The CPU
sampler also handles positive temperatures and unavailable GPU selectors.
It reads all FP32 logits (607,744 bytes for the original checkpoints
or 608,256 bytes for 7B and 14B). Raw `forward` and
`prefill` calls still return the entire vector by default. See the
[adoption decision and measurements](decode.md).

For a greedy GPU request, [two WGSL dispatches](../src/greedy.js)
follow the last output projection in the same compute pass. All output
shards write consecutive ranges of the same buffer. Each 64-lane group
reduces up to 1,024 logits, including a 384- or 512-element tail. The second
group reduction consumes the 149 winners. Each compares unsigned integer
keys derived from the original FP32 bits, reversing the order of negative
values and giving either zero the same key. An all-ones key outranks
every finite value and marks any NaN or infinity. The lowest absolute
vocabulary ID wins ties, including the first invalid index.

The two-word result carries the key and ID. Mapping it still synchronizes
each prediction with the host. The existing serial compute limits cover
the reduction, including 512 bytes of workgroup scratch. Setup is lazy
and independent of adapter names. On a healthy device, a setup failure
rolls back the new buffers and pipelines and returns to CPU selection
before any inference submission. Device loss, invalid logits and errors
after dispatch propagate. No stochastic RNG step runs on the GPU.

## Limits

- One sequence, 512–8192 total tokens. The template and requested output
  both count. A preliminary byte bound allows 128 bytes per token. No history or tool templates.
  A new prompt overwrites cache entries from zero before reading them.
  Each layer reserves two capacity × KV width f32 buffers.
  Beyond 512, the serial and fallback attention shaders scan 512-score
  tiles, rescaling both FP32 accumulators around a running maximum.
  Batched combined attention retains its 16-key tiles. Stop takes effect between submissions, with up to eight
  serial prefill steps or one batch chunk queued at once. The
  [128-row decision](slabs.md#production-default-for-63) accepts about
  42–61 ms more drain after a stop and 7,307,520 extra requested GPU
  bytes per optimized 3B model for faster long inputs.
- Vocabulary weights split at up to 32,768 rows. At the default 128 MiB
  binding limit the 14B Q6_K head uses 16,384 rows per full shard.
  Soku checks compute and buffer limits and reports setup or device errors.
  Available device memory can still limit loading. The browser target is Q4.
- Pipeline creation is synchronous. Original single-file downloads
  can temporarily require several copies of the file. Measurements depend on the adapter,
  browser timing resolution, shader cache and system load.

## Third-party components

Weights are downloaded directly from [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
and remain subject to the upstream model terms. No weights are distributed
here. npm installs [webgpu](https://github.com/dawn-gpu/node-webgpu)
(MIT, native Dawn bindings), [@noble/hashes](https://github.com/paulmillr/noble-hashes)
(MIT, streaming SHA-256), esbuild (MIT) and Playwright Core (Apache-2.0).
See their installed license files and upstream notices, including those
for [Dawn](https://dawn.googlesource.com/dawn/+/refs/heads/main/LICENSE).
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) is used only to
regenerate test fixtures. Neither executable links to it.
