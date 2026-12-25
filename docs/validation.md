# Issue #3 validation

Run from the repository root with the [quickstart prerequisites](../README.md#quickstart).
The first three commands are the ordinary CI job. The remaining commands
require WebGPU, both local checkpoints and, for E2E, Google Chrome.
The real-model suite starts and stops its own loopback server.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run models
npm run test:gpu
npm run test:real
git diff --check main...HEAD
git ls-files '*.gguf' '*.gguf.part'
```

The [build, checksum and operator log](evidence/checks.txt),
[native and browser measurements](evidence/results.json) and
[browser screenshot](evidence/browser.png) came from a clean export of
the indexed code. The saved measurements omit the parent revision from
the pre-commit run. To check that the implementation, dependencies, tests
and CI match these results, verify the [source digest](evidence/source.sha256)
in a clean checkout. This excludes the documentation and evidence themselves.

```sh
git ls-files --stage src scripts web tests .nvmrc .github/workflows package.json package-lock.json |
  shasum -a 256 -c docs/evidence/source.sha256
```

For a new head, save the console output and attach `artifacts/results.json`
(includes the current Git SHA) and `artifacts/browser.png` to the review.

## Expectations and observations

| Check | Expected | Observed locally |
| --- | --- | --- |
| AC1 | Clean install and both builds succeed, all lightweight tests pass | Node 26.12.1, npm 11.20.0, CLI and static browser bundle built, 7/7 passed |
| AC2 | Both digests and directories match, reject invalid files, template and IDs match the oracle | Both verified, 291 tensors each, malformed fixtures rejected, English, Japanese and both tool tag prompts matched |
| AC3 | Operators within bounds, finite logits and exact greedy IDs at three prefixes per file | Exact unpack, maximum absolute operator error 6.68e-6, all six decisions matched, no non-finite logits |
| AC4 | Both native processes exit zero and stream 16 new tokens, packed kernels dispatched | Both returned `1, 2, 3, 4, 5, 6`, Q4 ran 9,576 Q4_0 and 80 Q8_0 matvec dispatches |
| AC5 | Real WebGPU streaming, error, stop, reset, native agreement and no requests after load | Invalid GGUF rejected, 16 English tokens, stopped a new run after 10, Japanese EOS after 8, repeat matched, 16,569 browser dispatches on English, zero requests |
| AC6 | Positive finite measurements for identical Q4 inputs | See the table below |
| AC7 | One shared forward pass, no external inference or weights, scoped clean diff | Both bundles use src/model.js and src/qwen.js, only tests use llama.cpp, no weights or credentials staged, diff check clean against main at fa4db08 |

The local CI commands ran on macOS. Hosted Actions runs on push or pull request.
Review the diff again and check hosted CI on the actual PR head before merging.

### Numerical tests and oracle

[Operator tests](../tests/operators.js) use independent packed encoders and
FP32 reference vectors. Packed reads require exact equality. For arithmetic
the acceptance rule is `abs(actual - ref) <= 2e-4 * (1 + abs(ref))`.
This allows f32 reduction reordering, contraction and shader transcendentals
on bounded inputs, with an absolute floor near zero. The tests include
matvec, RMSNorm, a full gated MLP with residual, RoPE and cached grouped
attention against fresh full prefixes, including reset and position 511.

[The pinned fixtures](../tests/oracle.json) record formatted strings, prompt
IDs and pairs of greedy ID and top-two logit margin. The counting prompt
is `Count from 1 to 20, separated by commas.` and the Japanese prompt is
`日本の首都はどこですか？`. The independent oracle uses llama.cpp
bb4caa754 (build 10566), supplies the template's default system message
explicitly, clears KV and recomputes the entire prefix at every step.
Soku reuses KV between steps. Every sampled vocabulary vector is checked
for finite logits. Exact ID comparisons require an oracle margin above
1.0 logit at each of the first three English prefixes.

The single-tag fixture uses the oracle's `--tokenize-only` mode. The
[prefill suite](prefill.md) also checks greedy decisions for the repeated
tags and a 480-ID extension with 149 pairs. The native
CLI and browser both matched all 35 prompt IDs for `What does <tool_call> mean?`,
including ID 151657. For `"Count these tags:\n" + "<tool_call></tool_call>\n".repeat(64)`,
both matched all 225 IDs, including adjacent 151657 and 151658. With the
default 64-token budget, both generated 62 tokens before EOS on Q4_0.

| Formatted English input | Q4 margin | FP16 margin | Expected ID | Native Q4 / FP16 | Browser Q4 |
| --- | ---: | ---: | ---: | --- | ---: |
| 42 prompt IDs | 1.57528 | 3.93604 | 16 | 16 / 16 | 16 |
| Prompt + 16 | 4.01828 | 4.38965 | 11 | 11 / 11 | 11 |
| Prompt + 16, 11 | 1.64955 | 1.85352 | 220 | 220 / 220 | 220 |

To regenerate the oracle separately, install the pinned llama.cpp build
with headers and shared library under the same prefix. The recorded run
used Homebrew on Apple Silicon. Numerical margins can vary with build flags
and hardware. Compare token IDs and the margin threshold across machines.

```sh
llama-cli --version
mkdir -p artifacts
prefix=/opt/homebrew
c++ -std=c++17 -O2 -I"$prefix/include" tests/reference.cpp -L"$prefix/lib" -lllama -o artifacts/reference
node tests/oracle.js > artifacts/oracle.json
diff -u tests/oracle.json artifacts/oracle.json
```

### Baseline

Run `npm run test:real` to repeat. It invokes the [documented CLI](../README.md#native-cli)
for both files and the Q4_0 tag cases. Playwright drives the UI, counts DOM
text updates and calls to the browser's WebGPU dispatch method, and checks
page network traffic. The Japanese response was `日本の首都は、東京です。`.

Single runs on Apple M4 Max hardware, macOS 27.2.1, Metal 3, native Dawn
via webgpu 0.6.2 and headless Chrome 159.0.8154.59. Both reported hardware
adapters. No explicit warmup or cache flush. Each used a 512-token capacity,
the same 42-token input, greedy temperature 0, seed 42 and 16 new tokens.
The file digests are in the [model inventory](inference.md#pinned-inputs)
and every measurement record.

| Entry point | Load ms | First token ms | Decode tokens/s | GPU buffer bytes |
| --- | ---: | ---: | ---: | ---: |
| Native Q4_0 | 481.2 | 171.7 | 165.3 | 436635144 |
| Browser Q4_0 | 747.8 | 184.5 | 183.6 | 436635144 |
| Native FP16 | 1151.2 | 170.0 | 164.7 | 1274330632 |

Load runs from local file read through verification, tokenization setup,
upload and pipeline setup. First-token timing starts at generation, includes
prompt encoding and prefill and ends at the first sampled non-EOS ID.
Decode rate divides 15 subsequent tokens by elapsed seconds between first
and last samples. Rates are unavailable with fewer than two samples.
GPU bytes sum requested buffer sizes including weights, cache, scratch,
uniform and readback. This excludes driver overhead, other processes and
host allocations. Q4 weights occupy 422,782,464 bytes in original formats.

## Issue #11 loading validation

See [the protocol, decision and raw timings](loading.md). After the
ordinary build and `npm run models -- q4_0 1.5b 3b`, run `npm run test:loading` for the
[Chrome lifecycle suite](../tests/loading.js). It injects failures around
real model reads, WebGPU and OPFS. It checks cancellation, duplicate
clicks, truncated and corrupt responses, device failure during I/O, denied
and incomplete writes, quota failure, clear, retry, file selection and
navigation during a pending save. The benchmark also checks real committed
reuse with no network transfer. Run `npm run test:download` separately for
upstream download, inference, durable reuse, quota fallback and damaged
cache rejection. Keep `npm run test:real`, `npm run test:gpu` and
`npm run test:layout` for native, browser, operator and Q4 layout regressions.

## Issue #52 browser model selection

On 2026-12-25, hardware Chrome 159.0.8154.113 ran the built demo under
`/Soku/` on an Apple M4 Max with 64 GiB of memory (Metal, no fallback).
The [browser results](evidence/model-selection.json) retain the revision,
adapter, pinned requests, response origins, final progress, Ready messages,
hashes, continuations and manual file results from the integration reports.
The download run used `0b70cfd` and the manual run used `b9f05e3`.
Both used identical browser sources, build scripts and integration tests.

| Requested Q4_0 | Cold bytes | Ready on both loads | Reload bytes | Generated on both loads |
| --- | ---: | --- | ---: | --- |
| 3B (fresh default) | 1,997,879,712 | Qwen2.5-3B | 0 | `1, 2, 3, 4, 5, 6` |
| 1.5B | 1,066,227,232 | Qwen2.5-1.5B | 0 | `1, 2, 3, 4, 5, 6` |
| 0.5B | 428,730,208 | Qwen2.5-0.5B | 0 | `1, 2, 3, 4, 5, 6` |

- **AC1** passed locally with `npm ci --ignore-scripts`, `npm run build`,
  `npm test` (63 passed) and `npm run test:smoke`. Both paths showed the
  labeled selector, correct sizes and links with no automatic transfer.
- **AC2** passed with `npm run test:loading` and the integration checks.
  Two tabs shared the 3B lock while 1.5B saved independently. Generation
  worked during a held save. Switching closed the old device and ignored
  stale notices. Injected memory failure left 3B selected until explicit
  retry with 1.5B. Truncated and corrupt caches for all sizes triggered
  zero model requests or GPU initialization. Clearing 0.5B retained both
  larger files. The forced quota failure still allowed generation.
- **AC3** passed with `npm run models`, `npm run models -- 1.5b 3b`,
  `npm run test:browser` and `npm run test:download`. All three official
  downloads followed a 302 from Hugging Face to a 200 at
  `us.aws.cdn.hf.co` under the production CSP. All 16 generated IDs matched
  the [counting fixture](../tests/oracle.json) on cold and cached loads.
  Local 0.5B Q4_0 and FP16 also streamed the expected text.
- **AC4** inspection found no changes to kernels, pinned inputs, comparison
  protocol or the [Series 3 report](benchmarks.md). The separate loading
  experiment still selects 0.5B. Its early device fixture requests the
  same shader features as the regular Q4 loader. All four warmup arms
  passed with `npm run bench:loading -- --trial`. Hosted CI remains to
  be verified on the PR head.
