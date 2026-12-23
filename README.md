# Soku

[**Live Demo**](https://takahirox.github.io/Soku/) · [Local quickstart](#quickstart) · [**Browser benchmarks**](docs/benchmarks.md)

Run Qwen2.5-Instruct locally with a shared WebGPU inference core.
The one-click demo uses 0.5B. Larger checkpoints are opt-in.
Open the [demo](https://takahirox.github.io/Soku/) in WebGPU-enabled Chrome
and click **Load model (~429 MB)**. When the status says **Ready**, enter a
prompt and click **Generate**. GitHub Pages serves only the static app.
Inference runs on your GPU with no network requests. Prompts, responses
and files you select stay on your device.

The first click downloads the [official Q4_0 GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf)
(428,730,208 bytes) directly from Hugging Face. You can **Cancel download**
and click **Load model** to restart. The browser verifies SHA-256 before
saving the model in this site's origin-private file system. You can generate
as soon as **Ready** appears, even while saving continues. Wait for **Model
saved** before leaving the page if you want to reuse the download. On later visits,
the same button checks the cached bytes again before GPU upload.
**Clear cached model** removes the stored copy without unloading the running model.
Browser eviction, unavailable storage or a full quota may mean another
download next time. You can still run from memory if saving fails.

Already have a copy or can't reach Hugging Face from the demo? Click
**Choose GGUF** and select the official Q4_0 or FP16 file. This checks the
file locally without downloading or caching it.

## Quickstart

Use Node 26.12.1 (see `.nvmrc`, tested with npm 11.20.0), curl and a WebGPU
adapter. With nvm, run `nvm install` in the checkout. For the browser use a
WebGPU-enabled Chrome installation. Leave several GB of host memory free
for reading, verifying and uploading the checkpoint.

```sh
npm ci --ignore-scripts
npm run build
npm test
```

### Browser

Run `npm start`, open [Soku on localhost](http://127.0.0.1:8080) and use
**Load model** or **Choose GGUF**. Localhost and the live demo have separate
caches. The download policy allows only `https://huggingface.co` and its
[CDN redirect](https://huggingface.co/docs/hub/en/models-downloading)
at `https://us.aws.cdn.hf.co`. The GET omits credentials and referrer.
Wait for **Ready**, enter a prompt and choose **Generate**. **Stop** cancels
generation. Every prompt starts a new conversation. Set temperature to 0
for greedy decoding. The page shows timing and allocated GPU buffer bytes.

### Native CLI

Download and verify Q4_0 with the first command below, or put the existing
file in `models/` under its original name. Run `npm run models` without
arguments to fetch or verify both variants (about 1.7 GB combined).

```sh
npm run models -- q4_0
./dist/soku --model models/qwen2.5-0.5b-instruct-q4_0.gguf \
  --prompt 'Count from 1 to 20, separated by commas.' \
  --max-new-tokens 16 --temperature 0 --seed 42
```

To select the official larger Q4_0 files, run either or both commands.
The CLI detects the model from the verified file. The browser's file picker
also uses the shared loader. Budget several times the file size for setup.

```sh
npm run models -- 1.5b
npm run models -- 3b
./dist/soku --model models/qwen2.5-1.5b-instruct-q4_0.gguf --prompt 'Count from 1 to 20, separated by commas.'
./dist/soku --model models/qwen2.5-3b-instruct-q4_0.gguf --prompt 'Count from 1 to 20, separated by commas.'
```

For FP16, run `npm run models -- fp16` and substitute
`models/qwen2.5-0.5b-instruct-fp16.gguf`. The CLI streams text to stdout
and writes status and a final JSON record to stderr. The record includes
prompt and output IDs, which can reveal your text. Defaults are 64 new
tokens, temperature 0 and seed 42. A positive temperature enables sampling
with an unsigned 32-bit seed. Allow 512 tokens total for the formatted
prompt and requested output.

Both the browser and CLI use [GPU greedy selection](docs/inference.md#token-selection)
at temperature 0. They fall back to CPU selection if the selector is
unavailable on a healthy device. Positive temperatures use the seeded
CPU sampler.

## Deploy to GitHub Pages

In **Settings → Pages → Build and deployment**, set **Source** to
**GitHub Actions**. The [workflow](.github/workflows/ci.yml) builds and tests
pushes and pull requests. Only a successful push to `main` or a successful
manual run on `main` publishes `dist/web/` to the `github-pages` environment.
The artifact contains only `index.html`, `app.js` and `style.css`.

To deploy after enabling Pages or to redeploy, open **Actions → Build, test
and deploy Pages → Run workflow**, select **main** and run it. Check the
deployment URL in the run summary and try the [Live Demo](https://takahirox.github.io/Soku/)
in a fresh WebGPU browser session. Load the model, generate, then reload
and verify cached reuse and no requests during generation.

## Verification and design

- After building, run `npm run test:smoke` with Chrome installed. CI runs this
  check at both `/` and `/Soku/` without downloading any models.
- Run `npm run test:download` to exercise the real Hugging Face redirect,
  progress, checksum, WebGPU generation, cache reuse after reload, clearing
  and quota fallback at `/Soku/`. This transfers about 858 MB across two
  downloads. See `artifacts/download.json` and `artifacts/download.png`.
- Run `npm run models -- q4_0` followed by `npm run test:browser` for the real
  WebGPU test at `/Soku/` without localhost security headers. It checks
  streaming, stop, reset, metrics and zero requests during file selection
  and inference. See `artifacts/results.json` and `artifacts/browser.png`.
- With the local Q4 checkpoint, run `npm run test:loading` for browser cache
  and device lifecycle tests and `npm run bench:loading` for the
  [paired loading and inference experiment](docs/loading.md).
- `npm run test:gpu` compares WebGPU operators with small CPU reference calculations.
- After building and verifying both checkpoints, run `npm run test:real`
  with Chrome installed for native and browser integration and benchmarks.
- `npm test` includes model validation, kernel dimensions and shard boundaries.
  After [building the llama.cpp oracle](docs/scaling.md#run-the-checks), run
  `npm run test:scaling` on all three Q4 files or select sizes with
  `npm run test:scaling -- 1.5 3` for Chrome and Dawn.
- For the [Series 3 comparison](docs/scaling.md), run
  `npm ci --ignore-scripts --prefix bench/compare`, `npm run test:compare`,
  `npm run bench:compare -- --model all` and `npm run bench:compare -- --regression`.
  Regenerate the [latest report](docs/benchmarks.md) with
  `npm run bench:report -- <recorded-result>`. See the
  [Series 2 configuration audit](docs/comparing.md#series-2-results).
- With the official Q4 checkpoint, run `npm run test:layout` for exact
  unpacking and `npm run bench:layout` for the [hardware comparison](docs/layout.md).
- Run `npm run test:prefill` with Q4 to compare final logits and cached decode
  on Dawn and Chrome. Run `npm run bench:prefill` on hardware to repeat the
  [paired prefill measurements](docs/prefill.md).
- Verify [mixed Q4 prefill](docs/mixed.md) with `npm run test:mixed` after
  building the scaling oracle. Use `npm run bench:mixed` for projection
  screening, then add `-- --mode final` or `-- --mode production` for
  paired generation on Chrome and Dawn.
- Screen Q4 tiles and chunks with `npm run bench:tiles`, compare finalists
  with `npm run bench:tiles -- --mode final --tile 16 --chunk 64` and
  check the default with `npm run bench:tiles -- --mode production`.
  See the [protocol and results](docs/prefill.md#large-model-experiment-for-33)
  for the three checkpoints, reference build and numerical checks.
- Run `npm run test:decode` with both checkpoints to compare GPU and CPU
  greedy selection in Chrome and Dawn. Run `npm run bench:decode` on
  hardware to repeat the [paired decode experiment](docs/decode.md).
- With Q4, run `npm run test:q8` for the output projection and
  `npm run bench:q8` for the [paired kernel and layout comparison](docs/q8.md).
- Run `npm run test:fusion` with Q4 to verify the one-row FFN and fallback.
  Use `npm run bench:fusion -- --integrated` on hardware for the
  [paired FFN and generation measurements](docs/fusion.md).
- See [architecture and limitations](docs/inference.md) and
  [verification and baseline measurements](docs/validation.md).

## Contributing

Start with the [development flow](docs/development-flow.md) to take an Issue
through merge. Use the [review guidelines](docs/review-guidelines.md) to
evaluate a pull request. [AGENTS.md](AGENTS.md) summarizes the workflow for
contributors and ProjectWeave.
