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
  word reads](../bench/layout.js). Control uses the same word kernel on
  original blocks, isolating the effect of repacking. All three use the
  shared loader, tokenizer, forward pass, queue ordering, greedy sampler
  (temperature 0, seed 42), FP32 arithmetic and 512-token capacity.
- Each runtime runs one unmeasured warmup triple followed by seven measured
  triples with alternating baseline/split order and rotating control position.
  Each entry loads one model on a fresh device, runs all cases, then destroys
  it. The other model is never resident alongside it. Caches are warm,
  without an explicit flush. Load spans local read through queue completion.
  Repack measures CPU conversion including scratch allocation. Upload spans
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
