# Comparing browser inference engines

The [latest results](benchmarks.md) compare local generation with the production
Soku defaults. Use the same series to evaluate a performance change. For a
small difference, repeat the comparison and inspect the spread and individual
trials before drawing conclusions.

## Run on the reference Mac

Series 1 uses the existing Apple M4 Max Mac16,5 with 64 GiB, macOS 27.2.1
build 26B131 and Chrome 159.0.8154.108. Check the chip, model and memory with
`sysctl machdep.cpu.brand_string hw.model hw.memsize`, the OS with `sw_vers`
and Chrome at `chrome://version`. The runner checks the actual launched version.
Use the Node and npm versions in the [quickstart](../README.md#quickstart),
curl and several GB of free disk and memory. Close other GPU workloads.
Commit the sources to measure first.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm ci --ignore-scripts --prefix bench/compare
npm run bench:compare
```

The nested install isolates the three competitors, WASM and ONNX Runtime from
the demo and regular CI. On first use the runner downloads about 1.5 GB into
ignored `models/`. It checks SHA-256 even on cache hits. A failed download
or digest check stops the run. Check the identified file and its pinned source
before retrying. Do not commit these files or update a digest just to pass.
`npm run test:compare` exercises all four engines and the same rounds without
publishing data. It allows a different Mac or Chrome version for diagnosis.
`npm test` validates the protocol and published table without a GPU, network
downloads or the nested install.

Review the timestamped JSON in `artifacts/`. Inspect device details, logs,
counts, output text, timing outliers and failures. Run the exact report
command printed by the runner with that file. For example, to reproduce the
current report from the most recent archive on any machine, run the following
from the repository root.

```sh
npm run bench:report -- "$(find docs/evidence/compare -name '*.json' | sort | tail -1)"
git diff --exit-code -- docs/benchmarks.md
```

The command validates the series, recalculates summaries, archives new raw
bytes under [docs/evidence/compare](evidence/compare/) and generates the
latest Markdown. It refuses to replace a different archive at the same
timestamp, roll back to older evidence or publish without Soku and at least
one external GPU result on each fixture. Review and commit both files.
Keep failed attempts separate and describe errors, attempted fixes and
retry conditions in the PR. An unsupported engine gets N/A and its error.
A failed workload gets no ratio. Never substitute CPU or software GPU results.

If the Mac is unavailable, keep the previous results and follow the
[development flow](development-flow.md#implement-and-validate). When the
browser, OS, hardware, dependencies, models or methodology change, increment
`protocol.series` and update the [reference and checks](../bench/compare/protocol.js),
[package pins](../bench/compare/package.json) and nested lockfile,
[artifact URLs](../bench/compare/assets.js), [digests](../bench/compare/hashes.json)
and these notes as applicable. Record the reason for the new series in the
PR. Run verification and establish a fresh comparison before updating the
table. Preserve all older evidence. To regenerate an older series use its
reporting checkout, including that archive and the matching protocol.

## Measurement

- A loopback server serves an allowlist of verified local files and browser
  modules. Chrome uses a new isolated context per engine. The runner blocks
  external requests, service workers and WebSockets and blocks HTTP during
  generation. It observes actual device creation and counts queue submissions
  on the page or inside the wllama worker. Each generation must submit work
  to non-fallback Apple Metal WebGPU. The counts show GPU activity. They
  cannot establish the placement of every operation.
- The raw record separates file download durations and cache hits from
  startup. Cold ready time includes importing the engine, reading local
  weights, engine-specific setup and any load-time compilation. Load is
  ready minus import. Soku verifies the GGUF again during load. Each engine
  initializes once. OS caches may be warm. Lazy initialization can also
  affect the first request, retained as a warmup for each fixture.
- Every engine receives the [same Qwen chat text](../src/tokenizer.js)
  for the [counting and repeated-tag prompts](../tests/oracle.json).
  Compare all 42 or 225 prompt IDs. Generate one sequence greedily with no
  drafting or prefix reuse and a 512-token limit. Each of seven measured
  rounds shuffles the eight engine and workload pairs. Only one request
  runs at a time. The JSON records the actual order and every observation.
- The browser timer starts before prompt formatting and tokenization, after
  any explicit reset. TTFT ends on the first sampled ID or first nonempty
  wllama text. For N emitted tokens, decode throughput is
  `1000 * (N - 1) / (lastMs - firstMs)` tokens/s. Total ends
  after the generated text and completion are available. All statistics
  exclude warmups. Ratios use unrounded medians.
- Reject an early stop, EOS or control ID, wrong prompt or count, invalid
  text, missing token boundaries or a short answer missing the counting
  prefix. These checks verify the workload. Answer quality is outside the scope. Long answers
  may differ across formats. Compare the raw text and IDs before publishing.

## Adapter details for series 1

- **Soku** runs [load and generate](../src/model.js) with production defaults.
  Each request starts at position zero. The raw record includes the selected
  layout, serial or batch prefill, GPU greedy dispatches and buffer requests.
- **[wllama](https://github.com/ngxson/wllama)** uses llama.cpp WebGPU on the
  same [GGUF](../src/artifacts.js), one thread and one sequence. Its 512
  token processing batch allows a whole prompt per batch. Flash attention
  is disabled because the initial automatic setup logged CPU placement for
  that operation. Require 25/25 layers offloaded, cache disabled and zero
  cached tokens. The raw completion API tokenizes the chat text. Verify
  prompt and response IDs separately by tokenizing after timing. Use
  llama.cpp's predicted count and completion usage, with one nonempty
  text arrival per token required for these fixtures. Stream buffering and
  worker handoff can affect the first and last arrivals.
- **[WebLLM](https://github.com/mlc-ai/web-llm)** uses the MLC
  Qwen2.5-0.5B-Instruct-q4f16_1 conversion and the package's Qwen2 0.5B
  WebGPU library from v0_2_87. Reset chat and feed actual sampled IDs back
  through `forwardTokensAndSample`. The pinned sampler floors temperature
  zero at 1e-6. Use top-p 1e-5 and repetition penalty one for greedy behavior.
  The first forward timer includes sampling. Detokenization runs at the end.
- **[Transformers.js](https://github.com/huggingface/transformers.js)** runs
  the ONNX q4 graph with ONNX Runtime Web's WebGPU provider. A fresh
  `generate` call uses one beam, no sampling, neutral repetition penalty and
  no past state. The dynamic graph receives at most 242 tokens including
  generation. It has no separate fixed 512-token allocation setting here.
  Match streamer IDs to the returned sequence. The preliminary q4f16 graph
  echoed the short prompt and stopped at EOS. Series 1 uses q4 throughout.
