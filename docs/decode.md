# Greedy token selection on WebGPU

**Decision for [#17](https://github.com/takahirox/Soku/issues/17)**
— Keep CPU selection. The Chrome gain fell from 5.37% in the initial
experiment to 4.53% on the default-enabled revision, below the 5% gate.
The GPU path remains available for controlled comparisons. See the
[validation record](#mandatory-pre-merge-validation).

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

## Initial decision

At `5f3427ae92d23b6bc9bece8811793495edb51dcf` the explicit GPU arm
passed. Chrome split Q4 short decode improved **5.37%** and won **7/7**.
All seven secondary medians improved in throughput. The largest TTFT
increase was 1.02%. The selector added 1,208 bytes and took 0.60–1.60 ms
to set up on this machine. This justified testing it as the default.

The [Chrome](evidence/decode/gate/decode-chrome.json) and
[Dawn](evidence/decode/gate/decode-native.json) measurements include
warmups, execution order, IDs, individual copy and map sizes, submissions,
buffer sizes, every timed pair and metric distributions. See also the
[Chrome](evidence/decode/gate/verify-decode-chrome.json) and
[Dawn](evidence/decode/gate/verify-decode-native.json) correctness records.
Both runs used an Apple M4 Max with macOS 27.2.1 (26B131), Chrome
159.0.8154.108, Node 26.12.1 and native Dawn via webgpu 0.6.2.
Chrome reported Apple Metal 3 with an empty device name. Dawn identified
`apple-m4-max`. The exact checkpoint digests are in each record and the
[pinned inputs](inference.md#pinned-inputs).

Decode columns are minimum / median / maximum tokens per second. Wins
count higher GPU decode rates out of seven. Paired time columns show
CPU / GPU medians in milliseconds. Negative TTFT changes are faster.

| Runtime | Q4 | IDs | CPU decode | GPU decode | Change | Wins | TTFT | TTFT change | Total |
| --- | --- | ---: | --- | --- | ---: | ---: | --- | ---: | --- |
| Chrome | split | 42 | 243.90 / 247.30 / 251.18 | 258.90 / 260.59 / 262.30 | 5.37% | 7 | 99.50 / 99.10 | -0.40% | 164.30 / 160.60 |
| Chrome | split | 225 | 167.01 / 169.13 / 170.58 | 164.95 / 172.79 / 174.48 | 2.16% | 6 | 116.80 / 116.10 | -0.60% | 211.90 / 208.70 |
| Chrome | GGUF | 42 | 187.57 / 192.31 / 193.94 | 195.84 / 198.76 / 200.50 | 3.35% | 7 | 150.10 / 149.70 | -0.27% | 232.90 / 230.10 |
| Chrome | GGUF | 225 | 139.98 / 141.84 / 142.86 | 140.60 / 143.50 / 146.25 | 1.17% | 5 | 97.60 / 98.60 | 1.02% | 210.50 / 210.10 |
| Dawn | split | 42 | 232.58 / 238.11 / 239.45 | 239.23 / 249.71 / 251.75 | 4.87% | 7 | 100.55 / 100.19 | -0.36% | 168.03 / 164.27 |
| Dawn | split | 225 | 160.02 / 164.48 / 166.37 | 165.17 / 167.20 / 170.80 | 1.66% | 7 | 117.11 / 117.24 | 0.11% | 214.37 / 212.67 |
| Dawn | GGUF | 42 | 117.99 / 181.72 / 185.75 | 188.92 / 192.56 / 193.73 | 5.97% | 7 | 150.72 / 150.11 | -0.40% | 238.55 / 234.04 |
| Dawn | GGUF | 225 | 88.21 / 135.42 / 139.35 | 138.85 / 140.94 / 142.52 | 4.08% | 6 | 99.83 / 99.32 | -0.52% | 217.67 / 213.02 |

First-use measurements in milliseconds. Shared load includes kernel
setup. Additional selector setup precedes first GPU TTFT. The CPU ran
first on the shared model, so first-use TTFT can reflect driver warmup.

| Runtime | Q4 | Load | Kernel setup | Selector setup | Batch setup | First short TTFT |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Chrome | split | 651.10 | 67.40 | 1.60 | 7.30 | 113.30 / 99.70 |
| Chrome | GGUF | 515.80 | 35.60 | 0.60 | 7.90 | 164.30 / 149.30 |
| Dawn | split | 469.31 | 10.63 | 1.54 | 8.72 | 118.12 / 99.29 |
| Dawn | GGUF | 429.24 | 7.56 | 1.31 | 8.70 | 160.63 / 150.24 |

The isolated tail median fell from 0.322 to 0.172 ms in Chrome (7/7)
and from 0.376 to 0.151 ms in Dawn (6/7). Each timed generation used
17 predictions and 58 short or 24 long submissions, including prefill.
The candidate copied and mapped 8 bytes per prediction versus 607,744,
with two additional dispatches and no extra submissions. Buffers grew
from 436,635,144 to 436,636,352 bytes on selector setup and reached
438,373,184 after batch setup. The CPU path retains its full staging
buffer. Both arms still wait for a map before choosing the next input.

## Decision after enabling the candidate

**Keep CPU selection in production.** On the default-enabled revision
`f13cffb812767555a9a67e31dfd74669be096763` the same primary measurement
reached **4.53%** with **5/7** wins. This missed the required 5%.
The initial win did not reproduce at the required magnitude. The lower
readback traffic consistently reduced isolated selection time, but it
accounts for only part of a decode step. Other GPU families remain
untested. FP16 was checked functionally only.

See [Chrome](evidence/decode/recheck/decode-chrome.json) and
[Dawn](evidence/decode/recheck/decode-native.json) for the full repeat
and [Chrome](evidence/decode/recheck/verify-decode-chrome.json) and
[Dawn](evidence/decode/recheck/verify-decode-native.json) for correctness.
[Production integration](evidence/decode/recheck/results.json) independently
observed an eight-byte buffer copy and map per prediction, including EOS,
with no inference requests. No paired generation needed fixed replay.

| Runtime | Q4 | IDs | CPU decode | GPU decode | Change | Wins | TTFT | TTFT change | Total |
| --- | --- | ---: | --- | --- | ---: | ---: | --- | ---: | --- |
| Chrome | split | 42 | 227.60 / 231.21 / 249.61 | 234.26 / 241.69 / 259.32 | 4.53% | 5 | 105.90 / 103.80 | -1.98% | 176.20 / 168.20 |
| Chrome | split | 225 | 157.48 / 164.27 / 169.67 | 165.80 / 168.60 / 171.12 | 2.63% | 5 | 118.90 / 119.10 | 0.17% | 217.20 / 213.70 |
| Chrome | GGUF | 42 | 180.38 / 181.20 / 187.13 | 183.91 / 189.13 / 193.00 | 4.37% | 6 | 159.10 / 154.60 | -2.83% | 245.90 / 240.70 |
| Chrome | GGUF | 225 | 134.34 / 137.46 / 139.49 | 135.94 / 139.13 / 143.24 | 1.22% | 6 | 100.20 / 100.50 | 0.30% | 216.70 / 215.20 |
| Dawn | split | 42 | 205.99 / 211.90 / 227.43 | 218.10 / 223.70 / 233.34 | 5.57% | 6 | 107.30 / 110.86 | 3.31% | 180.62 / 181.50 |
| Dawn | split | 225 | 143.72 / 146.26 / 152.89 | 150.83 / 156.72 / 158.54 | 7.15% | 7 | 123.98 / 120.95 | -2.44% | 233.81 / 223.07 |
| Dawn | GGUF | 42 | 117.29 / 171.88 / 176.74 | 171.51 / 177.46 / 189.42 | 3.24% | 6 | 156.95 / 160.32 | 2.15% | 248.35 / 250.71 |
| Dawn | GGUF | 225 | 93.65 / 128.11 / 131.73 | 130.25 / 134.84 / 139.99 | 5.25% | 6 | 103.64 / 103.95 | 0.30% | 230.37 / 222.44 |

No secondary throughput or TTFT median regressed by over 5%. Total
time increased slightly for both short Dawn cases. Selector setup
ranged from 0.40 to 1.74 ms. Isolated medians fell from 0.419 to
0.244 ms on Chrome and 0.395 to 0.174 ms on Dawn (7/7 each).
The final run below checks the restored CPU revision. The adoption
decision uses the measured result on the enabled revision.

## Final source measurements

At `47f2e71259f227198b668ebe2ea8214b2641adf5` the primary median
gain was **3.48%** with **6/7** wins, again below the threshold.
The implementation in `src` and `bench/decode` matches the initial
experiment byte for byte. Across all three revisions each timed arm
matched the corresponding verification sequence. The full results
include all outliers, including the slowest long GGUF native trials.

| Runtime | Q4 | IDs | CPU decode | GPU decode | Change | Wins | TTFT | TTFT change | Total |
| --- | --- | ---: | --- | --- | ---: | ---: | --- | ---: | --- |
| Chrome | split | 42 | 231.88 / 234.26 / 246.15 | 239.16 / 242.42 / 260.16 | 3.48% | 6 | 104.70 / 103.20 | -1.43% | 173.70 / 169.00 |
| Chrome | split | 225 | 160.32 / 163.77 / 166.49 | 165.29 / 167.89 / 172.60 | 2.52% | 7 | 119.40 / 118.40 | -0.84% | 216.80 / 213.70 |
| Chrome | GGUF | 42 | 183.70 / 188.90 / 189.57 | 191.39 / 192.31 / 197.04 | 1.80% | 7 | 150.10 / 150.70 | 0.40% | 235.70 / 233.90 |
| Chrome | GGUF | 225 | 135.14 / 137.58 / 138.05 | 138.05 / 140.35 / 142.86 | 2.02% | 7 | 100.10 / 99.20 | -0.90% | 216.50 / 213.70 |
| Dawn | split | 42 | 220.08 / 228.35 / 237.06 | 232.31 / 244.91 / 248.48 | 7.25% | 7 | 103.24 / 103.52 | 0.27% | 173.71 / 169.33 |
| Dawn | split | 225 | 156.92 / 160.31 / 162.27 | 162.54 / 165.94 / 167.36 | 3.51% | 7 | 118.04 / 117.77 | -0.23% | 217.59 / 214.97 |
| Dawn | GGUF | 42 | 166.75 / 172.67 / 174.61 | 174.43 / 177.90 / 182.20 | 3.03% | 7 | 161.22 / 161.13 | -0.06% | 253.90 / 252.23 |
| Dawn | GGUF | 225 | 83.64 / 127.27 / 128.89 | 129.96 / 131.51 / 137.24 | 3.33% | 7 | 105.73 / 105.00 | -0.69% | 230.90 / 226.86 |

| Runtime | Q4 | Load | Kernel setup | Selector setup | Batch setup | First short TTFT |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Chrome | split | 679.00 | 68.20 | 1.50 | 7.10 | 117.80 / 104.10 |
| Chrome | GGUF | 521.80 | 36.50 | 0.40 | 8.00 | 161.10 / 160.40 |
| Dawn | split | 516.58 | 10.84 | 1.73 | 8.90 | 118.82 / 105.02 |
| Dawn | GGUF | 430.75 | 7.23 | 1.34 | 9.29 | 181.25 / 157.00 |

Isolated selection/readback medians were 0.359 / 0.203 ms in Chrome
and 0.405 / 0.163 ms in Dawn (7/7 each). The buffer sizes, readback
sizes and submission counts were unchanged from the initial comparison.

## Source Issue

Refs [#17](https://github.com/takahirox/Soku/issues/17). Target `main`
at `6a8344b5df84b1ffbacafc24bb1dcda22bb424e7`.

## Changes

The shared [inference core](inference.md#selection-experiment) can reduce
the full vocabulary on the GPU. Internal callers can set
`selection: 'gpu'` for comparison. The UI and CLI keep CPU sampling.
The layout and prefill benchmarks explicitly retain their historical
CPU sampler. The loading benchmark still instruments the shared loader.

## Mandatory pre-merge validation

Validated source head `47f2e71259f227198b668ebe2ea8214b2641adf5`.
Later evidence and documentation can be checked against this source
digest with the following command.

```sh
git ls-files --stage src scripts web tests bench .nvmrc .github/workflows package.json package-lock.json |
  shasum -a 256 -c docs/evidence/decode/source.sha256
```

| Criterion | Command or inspection | Expected result | Actual result and evidence |
| --- | --- | --- | --- |
| AC1 | `npm run test:decode` | Exact greedy IDs or rejection, including boundaries, ties and EOS | 89 synthetic vectors per runtime. CPU readback and two GPU repeats per vector agreed, including negative extremes, subnormals, signed zeros, both EOS IDs, each shard boundary and invalid indices. See the tail records in [Chrome](evidence/decode/verify-decode-chrome.json) and [Dawn](evidence/decode/verify-decode-native.json). |
| AC2 | Install, build, test and model commands above, plus `npm run test:loading` | Existing checks pass. Both selectors agree for verified checkpoints and streaming stays local. | Node 26.12.1, npm 11.20.0, both bundles, 23 unit tests, both hashes, operators, real, smoke, loading, prefill and decode passed. [Default integration](evidence/decode/results.json) and both verification records cover production readback, serial and batch selection, EOS, length, stop, reset, seeded sampling and setup rollback. Chrome recorded zero inference requests. |
| AC3 | `npm run bench:decode` | Hardware, seven alternating pairs per case with equivalent inputs and outputs | Eight cases per run, matching 17 IDs throughout, no fixed replay. Raw [Chrome](evidence/decode/decode-chrome.json) and [Dawn](evidence/decode/decode-native.json) records include load, setup, allocation, TTFT, total and decode times, submissions and readback. |
| AC4 | Apply the declared gate and recheck the default | Require 5% and five wins without material regressions | Enabled revision gained 4.53% on Chrome short split. Restored CPU default. No vendor check or automatic GPU rollout. |
| AC5 | Inspect the scoped diff and run `git diff --check main...HEAD` | Clean diff, documentation, no model or secret, passing required CI | Local diff and CI commands passed. No weights or secrets tracked by this change. Hosted `check` remains unverified. |

For the llama.cpp prefixes the exact ID checks use the repository's
margin greater than 1 rule. Both selectors matched all such decisions
and agreed with one another at **every** prefix. Q4 long step 15
(one-based) chose 476 in both paths versus reference 13 at margin
0.0177155. Replaying the reference prefix also checked step 16.
FP16 has a counting reference only. Its long and Japanese runs compare
directly against CPU generation. Q4 exercises serial and batched prefill
for both layouts. FP16 uses serial. The temperature 0.8 check uses seed
42 and requires identical full-readback streams for both switch values.

## Remaining work

Confirm required CI for the reviewed PR head and refresh its evidence
if sources change.

## Blockers

Hold merge for #17 AC5 until the hosted `check` job passes on the
reviewed PR head. This local worktree has no published PR head.

## Post-publication checks

None for this decision. Production keeps CPU token selection.
