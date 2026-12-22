# Qwen2.5 size comparison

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
