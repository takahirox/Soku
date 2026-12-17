# Q4 layout experiment for Issue #9

**Adopt on the measured Apple WebGPU signatures, retain GGUF elsewhere.**
On one M4 Max, median Chrome decode increased 30.6% and won all seven
pairs. Split also beat the matched word kernel by 14.2%. Local load took
135.5 ms longer in Chrome. A short one-off request can take longer overall.
See [measurements](#measurements) and [selection](inference.md#pinned-inputs).

## Protocol and decision rule declared before timing

The primary case uses Chrome WebGPU, the 42-token English counting prompt
and 16 greedy tokens. Compare split against production baseline by the ratio of median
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
npm run test:download
npm run bench:layout
```

The [runner](../bench/run.js) writes native.json and browser.json plus
corresponding -summary.json files to ignored artifacts/. Confirm the same
physical GPU and driver in both runtimes using the host inventory and adapter
fields. Fallback devices are rejected. A local File in Chrome and readFile
in Node supply the [pinned Q4 checkpoint](inference.md#pinned-inputs).
Every load verifies SHA-256. No external transfer or UI rendering is timed.

## Comparisons

- Baseline runs the original GGUF kernels. Split uses [aligned planes and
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
  measured without GPU timestamps. Pipeline creation and command encoding are excluded.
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

## Measurements

The adoption run used commit `b7375e4cef884fdd2efece2b3426a800463c5a39`,
whose original path was unchanged from main at `cd1ea5e`. One 40-core Apple
M4 Max, macOS 27.2.1 build 26B131 with its Metal driver, ran both Node
26.12.1 (Dawn webgpu 0.6.2) and headless Chrome 159.0.8154.59. Both
reported non-fallback Apple metal-3. Native reported apple-m4-max.
Chrome hid the device name. The host inventory identified one GPU.
This comparison supports the observed adapter class, with no estimate
for other chips that Chrome might report under the same signature.

- [Browser raw records](evidence/layout/browser.json) and
  [browser spreads and paired changes](evidence/layout/browser-summary.json)
- [Native raw records](evidence/layout/native.json) and
  [native spreads and paired changes](evidence/layout/native-summary.json)

Records include warmup, order within each triple, settings, digest,
prompt IDs, continuation, actual predictions, text, dispatch counts and
every timing. All variants on both runtimes agreed on the 16 predictions
in each case, with 16,569 dispatches for short and 69,456 for long.
The greedy responses began `1, 2, 3, 4, 5, 6` and
`I'm sorry, but I don't have the ability to count tags or analyze`.

### End-to-end medians

Decode is in tokens/s. Percent change compares split to baseline.
Time columns give baseline → split in ms. Break-even counts additional
decode tokens to recover load cost alone. All rows won seven of seven pairs.

| Runtime and prompt | Baseline | Control | Split | Change | TTFT | Total generation | Break-even |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome 42 greedy | 177.5 | 203.0 | 231.8 | +30.6% | 165.5 → 118.0 | 247.9 → 183.8 | 103 |
| Chrome 42 fixed | 173.0 | 204.9 | 234.4 | +35.5% | 158.4 → 103.5 | 245.2 → 167.6 | 90 |
| Chrome 225 greedy | 112.4 | 143.7 | 154.8 | +37.8% | 1236.9 → 781.8 | 1380.3 → 876.7 | 56 |
| Chrome 225 fixed | 111.0 | 145.3 | 153.4 | +38.1% | 1301.2 → 778.2 | 1442.5 → 873.8 | 55 |
| Native 42 greedy | 171.8 | 194.2 | 217.8 | +26.8% | 167.4 → 108.8 | 255.4 → 178.9 | 73 |
| Native 42 fixed | 155.4 | 192.4 | 224.2 | +44.3% | 161.0 → 105.2 | 255.8 → 171.9 | 46 |
| Native 225 greedy | 109.2 | 140.3 | 153.7 | +40.7% | 1219.8 → 783.3 | 1366.1 → 881.0 | 34 |
| Native 225 fixed | 108.2 | 137.7 | 152.3 | +40.8% | 1284.8 → 782.0 | 1446.9 → 881.7 | 34 |

Primary ranges were 172.6–183.4 baseline and 222.2–237.0 split.
Paired gains were 26.3%, 26.8%, 22.5%, 28.5%, 34.6%, 30.8% and 34.3%.
The short native range was 137.9–173.4 baseline and 213.8–221.6 split.
Short samples are sensitive to host scheduling, so the seven-pair
direction and the longer prompt matter more than any one observation.

### Local startup and allocation

| Runtime | Median local load ms | Repack ms | Upload ms | Setup ms |
| --- | ---: | ---: | ---: | ---: |
| Chrome | 592.2 → 727.7 | 0 → 84.7 | 33.4 → 31.9 | 40.1 → 41.4 |
| Native | 366.1 → 455.7 | 0 → 77.8 | 66.7 → 63.9 | 7.0 → 7.3 |

Both paths requested 422,782,464 weight bytes and 436,635,144 total GPU
bytes at steady state and peak. The bounded extra host scratch is about
15.75 MiB. The browser load penalty (+22.9%) and native penalty (+24.5%)
include more than repacking alone. Adding medians for a rough estimate,
one short generation including load costs 71 ms more in Chrome or 13 ms
more in native. Three short browser prompts on one load recover that cost.
A single long prompt saves about 368 ms in Chrome and 396 ms in native
including load. The extra CPU work and temporary array are acceptable for
reused models and longer prompts given those savings and unchanged GPU
space. The tradeoff is least favorable for short-lived CLI invocations.

### Microbenchmarks

Median µs per dispatch, in baseline / control / split order.
The embedding reads one 896-element row. Output projects 896 inputs.

| Operation | Chrome | Native |
| --- | ---: | ---: |
| Embedding 32,768 rows | 2.73 / 2.73 / 2.73 | 2.16 / 2.05 / 2.01 |
| Embedding 20,864 rows | 2.73 / 2.73 / 2.73 | 2.14 / 1.97 / 1.96 |
| K 896 × 128 | 6.64 / 6.64 / 5.47 | 6.08 / 5.93 / 4.70 |
| Q 896 × 896 | 10.55 / 6.64 / 5.47 | 10.13 / 5.93 / 4.80 |
| Gate 896 × 4864 | 35.94 / 10.16 / 8.59 | 34.89 / 9.49 / 8.03 |
| Down 4864 × 896 | 33.98 / 23.83 / 16.41 | 33.06 / 23.50 / 15.26 |
| Q8 output 32,768 rows | 218.75 / 171.88 / 168.75 | 215.31 / 166.26 / 166.59 |
| Q8 output 20,864 rows | 143.75 / 112.50 / 109.38 | 143.32 / 109.94 / 108.00 |

The gate projection benefited substantially from the word kernel alone.
The down projection improved further with aligned reads. The unchanged Q8
head also timed faster after the word kernels, even in the control. This
indicates sensitivity to surrounding workload or device state. These
batches cannot attribute the whole difference to memory alignment.
Q8 timings were much closer between control and split. There is no
evidence here for changing Q8 storage. The adoption decision uses the
paired end-to-end results, including the matched control.

## Integrated path

The independent fixture covers all 65,536 FP16 scale bit patterns and
checks the code plane, scale plane and source immutability. On the verified
checkpoint, [the full comparison](../bench/verify.js) reversed all 169
matrices (173 shards) to the original bytes. All 493,961,216 unpacked
FP32 values were bit-identical on Dawn. [Operator cases](../tests/operators.js)
include bias, write, residual addition and both real input widths. Maximum
absolute split matvec error was below 4e-7 in the integration run, inside
the existing 2e-4 × (1 + |reference|) tolerance.

The second full run used the integrated loader and kernels at
`c4b2fa7c45591c0e3ac279a915f54637b89071c9`. The runner overrides the
layout selection for each variant without changing the installed CLI or
browser build. Use `git diff c4b2fa7 HEAD -- src bench tests scripts web package*.json`
to check the measured sources against a later documentation commit.

- [Integrated Chrome records](evidence/layout/integrated-browser.json)
  and [summary](evidence/layout/integrated-browser-summary.json)
- [Integrated native records](evidence/layout/integrated-native.json)
  and [summary](evidence/layout/integrated-native-summary.json)

Chrome's primary median rose from 176.1 to 229.0 tokens/s (+30.1%,
seven wins, ranges 163.8–183.4 and 223.2–239.6). Control reached 199.5.
Paired gains were 32.1%, 23.4%, 26.7%, 31.3%, 26.8%, 33.3% and 46.3%.
Median TTFT fell from 168.4 to 117.3 ms. Native short greedy improved
22.4% with six wins. Long greedy improved 32.7% in Chrome and 12.3% in
native. Predictions still matched throughout. All secondary medians
improved for TTFT and decode versus baseline, and GPU bytes were unchanged.
Native timings varied more, with just five long greedy wins and little
difference from control on long decode. Native embedding batches took up
to 0.22 µs longer, small against the millisecond-scale per-token savings.

Added median load was 54.3 ms in Chrome and 51.9 ms in native, giving
short decode-only break-even estimates of 42 and 47 tokens. The change in
startup penalties between runs despite similar conversion times shows the
uncertainty in a single load estimate. The integrated run independently
cleared the performance gate. The original layout remains the fallback.
