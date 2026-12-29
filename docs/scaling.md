# Qwen2.5 size comparison

For the current default and refreshed comparison see the
[3B projection decision](refine.md#repeated-generation),
[comparison under contention](refine.md#browser-comparison) and
[latest qualifying table](benchmarks.md). The original Series 3 results below
predate the 16-token projection and 64-row chunks.

## What changed with model size

Soku's short-prompt decode lead over WebLLM did **not** persist consistently
as the models grew. The [first run](evidence/compare/2026-12-22T06-17-11.165Z.json)
and [repeat](evidence/compare/2026-12-22T06-21-31.200Z.json) used the same
source revision, Chrome build and protocol. These are 42 → 17 medians,
first run / repeat.

| Model | Soku tok/s | WebLLM tok/s | Soku / WebLLM rate | Soku total ms | WebLLM total ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 290.8 / 291.2 | 207.4 / 213.2 | 1.40× / 1.37× | 77.1 / 78.6 | 95.3 / 92.9 |
| 1.5B | 116.6 / 120.6 | 101.6 / 122.5 | 1.15× / 0.98× | 216.9 / 207.7 | 205.5 / 174.0 |
| 3B | 73.0 / 75.3 | 76.5 / 84.8 | 0.95× / 0.89× | 393.3 / 370.7 | 288.5 / 257.2 |

At 0.5B even the lowest Soku ID rate exceeded the highest WebLLM rate
in both runs. At 1.5B the ordering changed. We repeated all sizes after
seeing the two 1.5B Soku loads span 191.5–193.8 ms and 240.0–251.8 ms.
The repeat also showed variation across loads. At 3B WebLLM delivered IDs
faster by median both times. The ranges overlap at both larger sizes.
WebLLM also returned its first ID earlier at every size, which helped it
finish the short request sooner on both larger models. The difference
cannot be attributed solely to model size or a specific optimization.
The engines use different formats and the GGUF output changes to Q6_K.

All included engines produced the same counting sequence. No early EOS
occurred on these fixtures. wllama matched the GGUF outputs on every
workload with 25/25, 29/29 and 37/37 layers offloaded including output.
It finished the short request later than Soku in all six runs. Its normal
stream lacks ID timestamps, so a decode ranking against it is unavailable.

The larger Transformers.js workloads have no valid ratios. On both runs
the 1.5B q4 graph failed to create a session with `std::bad_alloc` on both
loads. The q4f16 alternative loaded and submitted GPU work but generated
repeated punctuation instead of counting on every fixture. The 3B export
failed ONNX Runtime type checking at `/model/layers.0/input_layernorm/Add`
with float and float16 operands. No CPU substitute or graph edits were
used. Recheck those combinations with a compatible export or runtime
in a new series. These failures do not establish a general engine limit.

## Series 3 protocol

Use the Series 2 [measurement boundaries and balanced schedule](comparing.md#measurement)
on the same Mac, now with Chrome 159.0.8154.113. Use the same counting
request at 42 → 17 and 42 → 49. For 225 → 17, prepend `Ignore this list:`,
178 repetitions of ` apple` and a newline. This replaces the variable-length
tag answer before timing any models. Validate every input ID and require the
counting prefix, exact budget and stable outputs. An EOS, failed workload
or unsupported engine has no speed ratio. Both GGUF engines must pass and
match exactly before publication. Preserve the Series 2 report until all
three size records pass validation.

## Correctness criteria

On each Q4 file, evaluate the first 16 counting steps with llama.cpp
bb4caa754 on CPU, clearing KV and recomputing from scratch each time.
Use those same prefixes on Chrome and Dawn. Require finite logits across
the whole vocabulary. The initial check specified RMS difference at most 0.5 and
maximum absolute error at most 2.0 per step versus llama.cpp (which uses
quantized activation dot products and f16 KV). Require exact greedy
decisions whenever the reference top-two margin exceeds 1.0, with at least
three such decisions. Compare serial and batched prefill and all subsequent
decode logits within 0.001 absolute error. Require the same 16 streamed
counting tokens on both backends, including after an interrupted request.

### Precision control added after the first 3B check

The initial direct bounds failed on counting decisions 4 and 7 of 3B.
Dawn's maximum differences were 5.158 and 3.374. The exact decisions
matched. To separate arithmetic differences from indexing errors, use
`llama-quantize --allow-requantize --pure ... F32` to expand the same
verified GGUF weights without further quantization. Run the same llama.cpp
reference with FP32 K/V and flash attention disabled. This is a test-only
control. Neither production engine loads an expanded file.

On **every** step and size require both Soku paths to agree with this
control within 0.001 absolute error on every logit, with identical oracle
prefixes. Keep the original direct bounds except at those two documented
positions. At every position also bound the maximum direct difference by
the maximum difference between the two independent llama.cpp paths plus
0.001. Retain the direct RMS, maximum and pass flag even at the exceptions.
This tests the implementation without treating the original threshold as
having passed. The controls vary both activation arithmetic and KV precision
so they do not identify the contribution of each.

## Run the checks

Use the [quickstart](../README.md#quickstart), Google Chrome, curl and
the reference Apple M4 Max. Allow at least 32 GB of free disk for caches
and dependencies. Install llama.cpp build 10566 (bb4caa754) with the
headers, shared libraries and `llama-quantize` under the same prefix. Check `llama-cli --version`.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run test:smoke
npm run models
npm run models -- 1.5b 3b
npm run test:gpu
npm run test:real
mkdir -p artifacts
prefix=/opt/homebrew
c++ -std=c++17 -O2 -I"$prefix/include" tests/reference.cpp -L"$prefix/lib" -lllama -o artifacts/reference
npm run test:scaling
```

The scaling test uses [the offline oracle](../tests/reference.cpp) to
produce temporary full-vocabulary FP32 records in `artifacts/`. Pass
one or more sizes (0.5, 1.5, 3) to limit the test. Both WebGPU backends
run the same production modules. Check the per-step decisions, errors,
dispatch counts, hashes and device details in `artifacts/scaling-*.json`.

## Run the comparison

Commit the sources first. Close other GPU workloads. The default size
is 0.5. Select one size with `--model 1.5` or `--model 3`. Use `all` for a
complete set. Keep the three runs on the same commit. Diagnostic
verification permits a different browser or OS. Publication pins both.

```sh
npm ci --ignore-scripts --prefix bench/compare
npm run test:compare
npm run test:compare -- --model 1.5
npm run test:compare -- --model 3
npm run bench:compare -- --regression
npm run bench:compare -- --model all
npm run bench:report -- artifacts/comparison-<first>.json artifacts/comparison-<second>.json artifacts/comparison-<third>.json
```

Review each run before reporting. The report command accepts the three
files in any order. It validates the source revision, machine, pins,
order, workload and summaries and archives the original JSON records
together in an array. To regenerate the current table from that archive
run the following from the repository root.

```sh
npm run bench:report -- "$(find docs/evidence/compare -name '*.json' | sort | tail -1)"
git diff --exit-code -- docs/benchmarks.md
```

The regression control extracts only the previous production `src/` at
`c364b67e1a981c96f834021558080526481ae92a` into an ignored temporary
directory. The same harness builds and measures both paths in shuffled
then reverse order, with fresh page contexts and identical 0.5B GGUF,
fixtures and sampling. The order indexes the two entries in the engine
array. This diagnostic is separate from the four-engine runs.

## Artifacts and counters

Both engines receive a Chrome file input pointing at the same verified
GGUF. Select the file before starting the clock and read it inside load.
This applies to every size and both regression arms. In the initial 3B
verification wllama failed twice with `NotReadableError` slicing the Blob
returned by fetch. Using the file directly resolved it. The loopback
server serves the other allowlisted artifacts.
[Source pins](../bench/compare/pins.js), [larger artifact hashes](../bench/compare/scaling.json)
and the nested npm lockfile fix the files and versions. WebLLM uses
the Qwen2 0.5B and 1.5B libraries and the Qwen2.5 3B library from
v0_2_87 with the corresponding Qwen2.5-Instruct q4f16_1 weights.
Transformers.js requests ONNX Community q4 at 0.5B and 1.5B. If 1.5B
session creation fails, close the context and try the same revision's
q4f16 graph on WebGPU. Record the first error and reject mixed precision
across loads. The corresponding
3B ONNX Community repository returned HTTP 401. Use the pinned
[Opalite Studios 3B export](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac)
with its q4f16 graph, external weights and float16 cache configuration.
Chrome failed to fetch the 2,213,838,848-byte external payload with the
default array-buffer reader despite HTTP 200. A progress callback selects
the library's streaming reader. The resulting session error is recorded
in the raw runs. These artifacts differ in layout and precision from GGUF.

The monitor counts observed WebGPU `createBuffer` request sizes cumulatively
per device, including the wllama worker. The startup snapshot precedes the
first warmup. This counts temporary and reused allocations differently
from live memory. The device totals at teardown also include generation.
The Soku observations give the core's own requested bytes after lazy
setup. Actual peak residency and process memory remain unavailable.

## Validation on the reference Mac

Measured at `6d7f09d175130279e44f5d1e8e58700422656869` with Node 26.12.1,
npm 11.20.0, Chrome 159.0.8154.113 and Dawn via webgpu 0.6.2.
Both hardware backends had the same results below. Each row covers 16
steps × 151,936 logits per path, including the prompt prediction.
The linked JSON includes the original direct pass flags.

| Size and evidence | Greedy matches with margin > 1 | Min margin | Max direct error | Max FP32 control error | Max batch vs serial | Attention dispatches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [0.5B](evidence/scaling/scaling-0.5.json) | 16/16 | 1.575 | 0.690 | 0.000076 | 0.000027 | 408 |
| [1.5B](evidence/scaling/scaling-1.5.json) | 16/16 | 6.202 | 0.798 | 0.000134 | 0.000050 | 476 |
| [3B](evidence/scaling/scaling-3.json) | 16/16 | 2.914 | 5.158 | 0.000290 | 0.000042 | 612 |

The 42-ID prefill used two chunks. Fifteen subsequent forwards visited
every layer, yielding 17 × layer count attention dispatches overall.
The streams produced `1, 2, 3, 4, 5, 6`, stopped after three IDs on a
second request and repeated the first output on reset. All three used
split Q4, fused serial FFN and GPU greedy selection. Both larger models
used the [packed Q6_K projection](inference.md#q6_k-output-projection).
The original FP16 and Q4_0 integration suite passed too.

## Matched 0.5B regression control

The [first control](evidence/compare-controls/regression-2026-12-22T06-14-28.008Z.json)
ran immediately before the first three-size run and the
[second control](evidence/compare-controls/regression-2026-12-22T06-18-52.108Z.json)
immediately after it. Both compare the previous production sources with
the measured revision above. Each cell is previous / current. Startup
medians cover two loads. Other medians cover eight requests.

| Control | Ready ms | Load ms | IDs | First ID ms | Decode tok/s | Total ms |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Before | 653.7 / 652.1 | 651.3 / 650.0 | 42 → 17 | 22.4 / 22.4 | 297.4 / 294.8 | 76.1 / 76.8 |
| Before | | | 225 → 17 | 117.7 / 117.6 | 187.7 / 187.6 | 202.8 / 203.0 |
| Before | | | 42 → 49 | 22.1 / 22.3 | 283.5 / 281.4 | 192.0 / 193.0 |
| After | 652.9 / 671.7 | 650.7 / 669.3 | 42 → 17 | 22.7 / 22.7 | 289.1 / 291.5 | 77.7 / 77.6 |
| After | | | 225 → 17 | 118.2 / 118.9 | 182.6 / 182.1 | 205.7 / 206.6 |
| After | | | 42 → 49 | 22.7 / 22.4 | 274.8 / 272.8 | 197.7 / 198.5 |

Both paths generated identical IDs, requested 436,615,688 bytes at startup
and reached 438,353,728 bytes with lazy allocations. The second control
showed a 19 ms ready-time increase. Its two ranges overlap (636–670 ms
and 665–678 ms), and the first control showed a 2 ms decrease. Load time
accounts for the movement. There are too few loads to assign a cause.
The short decode difference changed sign. Both paths slowed on extended
generation between controls by more than the within-control difference.
There is no clear material regression in these samples.
