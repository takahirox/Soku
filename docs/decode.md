# Greedy token selection on WebGPU

## Default for [#19](https://github.com/takahirox/Soku/issues/19)

The browser and CLI now use [GPU greedy selection](inference.md#token-selection)
by default on compatible WebGPU devices, regardless of vendor. This
supersedes the CPU decision and 5% minimum gain in [#17](https://github.com/takahirox/Soku/issues/17)
and [#18](https://github.com/takahirox/Soku/pull/18). The maintainer adopted
the selector for its repeatable benefit and low cost. It reduces readback
from 607,744 to 8 bytes per prediction with 1,208 additional requested
buffer bytes and no extra queue submissions.

On one M4 Max the three Chrome short split-Q4 median gains were 5.37%,
4.53% and 3.48%. The final #17 run gained 7.25% on native Dawn for that
case, and all secondary decode medians improved. Other GPUs may behave
differently. Keep measuring variance and investigate material or unexplained
regressions. There is no minimum throughput gain for adoption.

## Paired hardware protocol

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

Verification compares the implicit default and explicit GPU selection
against explicit CPU selection, including seeded sampling, and checks
readback size for every prediction. Timing retains the explicit CPU and
GPU arms so the comparison stays the same across changes to the default.

## Hardware validation for #19

Source `411cd85660ba4341f0cbfde2fd5035d52adb5aaa` ran on one Apple M4 Max
(Metal 3, macOS 27.2.1 build 26B131), Chrome 159.0.8154.108 and native
Dawn via webgpu 0.6.2 on Node 26.12.1. Both adapters reported hardware
acceleration. To verify that the current checkout has the measured sources,
run this from the repository root.

```sh
git ls-files --stage src scripts web tests bench .nvmrc .github/workflows package.json package-lock.json |
  shasum -a 256 -c docs/evidence/decode/default/source.sha256
```

The local commands above passed, including 24 unit tests, both official
checkpoint hashes, operators, smoke, prefill and loading/cache tests.
[Production integration](evidence/decode/default/results.json) observed
8-byte copies and maps in Chrome, including EOS after batched prefill,
and both selector dispatches per prediction in the CLI. Streaming, stop
and reset passed. Chrome recorded zero inference requests.

[Chrome](evidence/decode/default/verify-decode-chrome.json) and
[Dawn](evidence/decode/default/verify-decode-native.json) each passed 89
synthetic vectors covering ties, boundaries and non-finite values. Default,
explicit GPU and CPU generation agreed for both Q4 layouts with serial
and batched prefill and for serial FP16. The injected setup failure
triggered rollback and CPU fallback. Both fallback and sampling at
temperature 0.8 with seed 42 read all logits. All high-margin
oracle decisions matched. Both selectors chose 476 instead of 13 at Q4
long step 15 (margin 0.0177155), as in #17.

### Paired results

The first run ([Chrome](evidence/decode/default/decode-chrome.json),
[Dawn](evidence/decode/default/decode-native.json)) and repeat
([Chrome](evidence/decode/default/repeat/decode-chrome.json),
[Dawn](evidence/decode/default/repeat/decode-native.json)) retained all
trials. Each pair matched all 17 IDs without fixed replay. Decode columns
show first-run min / median / max tokens per second. Wins count faster GPU
trials out of seven. Gains compare median decode rates. TTFT columns show
CPU / GPU medians in milliseconds.

| Runtime | Q4 | Prompt IDs | CPU decode | GPU decode | Gain | Wins | TTFT | Repeat gain | Repeat TTFT |
| --- | --- | ---: | --- | --- | ---: | ---: | --- | ---: | --- |
| Chrome | split | 42 | 228.57 / 233.24 / 245.02 | 235.29 / 241.33 / 244.27 | 3.47% | 5 | 104.80 / 106.60 | 2.30% | 102.80 / 103.20 |
| Chrome | split | 225 | 161.94 / 166.15 / 168.60 | 166.32 / 171.31 / 174.67 | 3.10% | 7 | 118.20 / 116.40 | 2.10% | 118.40 / 118.30 |
| Chrome | GGUF | 42 | 185.61 / 189.57 / 191.85 | 187.57 / 196.56 / 197.29 | 3.69% | 6 | 150.70 / 150.00 | 3.28% | 159.20 / 157.80 |
| Chrome | GGUF | 225 | 134.91 / 138.89 / 142.10 | 135.48 / 140.35 / 142.48 | 1.05% | 5 | 100.00 / 100.60 | 2.58% | 100.60 / 100.50 |
| Dawn | split | 42 | 224.95 / 235.73 / 237.57 | 244.89 / 246.82 / 248.90 | 4.71% | 7 | 101.79 / 101.31 | 6.07% | 101.01 / 101.13 |
| Dawn | split | 225 | 161.04 / 164.42 / 167.84 | 163.62 / 169.28 / 173.34 | 2.96% | 7 | 117.04 / 117.27 | 4.12% | 117.61 / 116.74 |
| Dawn | GGUF | 42 | 145.96 / 178.87 / 185.73 | 181.78 / 186.90 / 193.95 | 4.49% | 7 | 153.70 / 153.14 | 3.75% | 151.56 / 150.91 |
| Dawn | GGUF | 225 | 119.77 / 135.19 / 135.34 | 137.59 / 139.58 / 143.98 | 3.25% | 7 | 99.97 / 99.61 | 2.99% | 99.11 / 98.48 |

Both runs improved median decode in all eight cases. Chrome short split
TTFT rose by 1.8 ms and 0.4 ms, with overlapping ranges. Its median total
time fell by 1.8 ms on the first run and rose by 1.0 ms on repeat. The
repeat checked a 212.19 ms GPU TTFT outlier on Dawn long split. The GPU
maximum there fell to 132.12 ms and the CPU maximum was 143.41 ms.
The spike did not repeat, and the timings alone cannot identify its cause.

Lazy selector setup took 0.60–1.60 ms across both runs. It increased
requested buffers from 436,635,144 to 436,636,352 bytes before batch
setup (438,373,184 bytes after). CPU / GPU readback was 607,744 / 8
bytes per prediction with 58 submissions per short run and 24 per long
run for either arm. First-run isolated selection medians fell from
0.341 to 0.203 ms in Chrome and 0.392 to 0.163 ms on Dawn.

## Historical experiment for #17

The following results and validation record describe #17. Its original
rule required at least 5% primary median throughput gain and five of
seven wins, acceptable setup and memory costs, and no unexplained
secondary throughput or TTFT regression over 5%.

### Initial decision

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

### Decision after enabling the candidate

**#17 retained CPU selection.** On the default-enabled revision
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
The final run below checked the restored CPU revision. The #17 decision
used the measured result on the enabled revision.

### Final source measurements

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

### Mandatory pre-merge validation

The #17 validation used source head `47f2e71259f227198b668ebe2ea8214b2641adf5`.
Check its source digest from a checkout of the #17 merge (`1a91dd4`).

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
