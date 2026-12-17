# Q4 layout experiment for Issue #9

## Protocol and decision rule declared before timing

Primary case: Chrome WebGPU, 42-token English counting prompt, 16 greedy
tokens. Compare split against production baseline by the ratio of median
decode tokens/s across seven pairs. Require at least +5% and strictly faster
decode in at least five pairs, all correctness and integration checks passing,
and no unexplained regression over 5% in median TTFT, secondary or native
decode throughput, or steady buffer allocation. Review startup, peak memory
and break-even before adopting. Restrict any win to demonstrated hardware
with a baseline fallback. Missing hardware or checkpoint blocks a decision.
Use no historical measurements in the comparison.

Run from a clean committed checkout with hardware WebGPU and Google Chrome.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run models
npm run test:gpu
npm run test:layout
npm run test:real
npm run test:smoke
npm run bench:layout
```

The [runner](../bench/run.js) writes native.json and browser.json plus
corresponding -summary.json files to ignored artifacts/. Confirm the same
physical GPU and driver in both runtimes using the host inventory and adapter
fields. Fallback devices are rejected. A local File in Chrome and readFile
in Node supply the [pinned Q4 checkpoint](inference.md#pinned-inputs).
Every load verifies SHA-256. No external transfer or UI rendering is timed.

## Comparisons

- Baseline runs the production kernels. Split uses [aligned planes and
  word reads](../src/q4.js). Control uses the same word kernel on
  original blocks, isolating the effect of repacking. All three use the
  shared loader, tokenizer, forward pass, queue ordering, greedy sampler
  (temperature 0, seed 42), FP32 arithmetic and 512-token capacity.
- Each runtime runs one unmeasured warmup triple followed by seven measured
  triples with alternating baseline/split order and rotating control position.
  Each entry loads one model on a fresh device, runs all cases, then destroys
  it. The other model is never resident alongside it. Caches are warm,
  without an explicit flush. Load spans local read through queue completion.
  Repack measures CPU conversion including scratch allocation in the initial run.
  After integration scratch allocation counts toward upload instead. Upload spans
  the weight loop including mapped copies and scheduled yields minus repack.
  Setup covers other buffers, pipelines, bindings and error checks. These
  components omit reading, hashing, parsing, tokenization and device creation.
- Run real greedy generation on the 42- and 225-ID oracle fixtures, each
  followed by a fixed continuation replay. Replay feeds the first 15 oracle
  counting IDs after the prompt, samples 16 predictions including any EOS,
  and records those predictions separately from the forced inputs. Check all
  prompt IDs, finite logits, first three counting decisions, generated IDs,
  text, finish, counts and dispatch totals. Suppress greedy comparisons for
  differing work. TTFT includes prompt encoding and serial prefill. Decode
  measures 15 intervals after the first token. Total includes text decoding.
- After generation, reuse the loaded bindings for isolated dispatch batches
  (local embedding row zero, layer zero projections and first/final shards).
  Warm one batch per case, measure another. Use 256 dispatches or 32 for
  Q8 output. Divide wall time from submission through queue completion by
  batch size. These are amortized microseconds including queue overhead,
  not GPU timestamps. Pipeline creation and command encoding are excluded.
- Summaries give [minimum, median, maximum], ratio-of-medians percent
  change and seven paired changes, 100 × (split / reference − 1). Positive
  means an increase, including for costs. For faster decode, divide positive
  added median load time by the savings per subsequent token and round up.
  This estimate excludes TTFT and assumes constant decode speed.

## Layout and cost model

GGUF Q4_0 block b starts at byte 18b. Its little-endian FP16 scale
occupies bytes 0–1, followed by 16 bytes pairing low-nibble columns 0–15
with high-nibble columns 16–31. Even blocks start their codes two bytes
into a word. The control reconstructs a word with two reads there.

Split treats each existing shard as B consecutive blocks in row-major
order. The first 16B bytes are the original codes with scales removed.
Word 4b+j covers columns 4j through 4j+3 and their partners 16 columns
later. The final 2B bytes are raw scales in block order, so word
4B+floor(b/2) contains two scales. B is even for both model widths.
One storage binding still contains 9B/2 words and uses its original
size. The embedding shader selects a row local to the same 32,768-row
shard. Formats other than Q4_0 are unchanged, including the Q8_0
vocabulary head with its original 34-byte blocks.

Each lane decodes eight weights from one code word and one scale read.
The baseline handles one weight per lane per loop iteration. To retain
its order of accumulation, eight lanes now cover 64 channels and each
component still advances by 64. Matvec groups handle eight rows, reducing
within each row at offsets 32, 16, 8, 4, 2 and 1. Workgroup storage is
2,048 bytes. The embedding uses eight lanes per group. No quantization,
activation precision, token processing or sampling changes are involved.

Tracked steady and peak GPU memory sum requested buffers, including KV,
scratch and readback. No new buffers are allocated during generation.
Driver allocations and implicit copies are unmeasured. Estimated host
payloads common to both paths include the 428,730,208-byte local file
in memory, potentially another file-sized copy during SHA-256, and one
mapped upload at a time (largest Q8 shard 31,195,136 bytes). These phases
need not overlap. The split path additionally reuses one 16,515,072-byte
host array across all 173 Q4 shards, releasing the reference after upload.
No expanded model, second GPU model or converted cache is required.
