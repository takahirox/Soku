# Soku

Run Qwen2.5-0.5B-Instruct locally with a shared WebGPU inference core.
Choose a GGUF in the browser or stream text from a native Node CLI.
The demo serves static files on loopback. Prompts and weights stay on your device.

## Quickstart

Use Node 26.12.1 (see `.nvmrc`, tested with npm 11.20.0), curl and a WebGPU
adapter. With nvm, run `nvm install` in the checkout. For the browser use a
WebGPU-enabled Chrome installation. Leave several GB of host memory free
for reading, verifying and uploading the checkpoint.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run models -- q4_0
```

The last command downloads the official [Qwen GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/main)
and checks SHA-256. To reuse existing files, put them under `models/` with
their original names. Run `npm run models` without arguments to fetch or
verify both variants (about 1.7 GB combined). Both entry points also verify
the selected file before uploading any weights.

### Browser

Run `npm start`, open [Soku on localhost](http://127.0.0.1:8080), click
**Choose GGUF** and select `models/qwen2.5-0.5b-instruct-q4_0.gguf`.
Wait for **Ready**, enter a prompt and choose **Generate**. **Stop** cancels
generation. Every prompt starts a new conversation. Set temperature to 0
for greedy decoding. The page shows timing and allocated GPU buffer bytes.

### Native CLI

```sh
./dist/soku --model models/qwen2.5-0.5b-instruct-q4_0.gguf \
  --prompt 'Count from 1 to 20, separated by commas.' \
  --max-new-tokens 16 --temperature 0 --seed 42
```

For FP16, run `npm run models -- fp16` and substitute
`models/qwen2.5-0.5b-instruct-fp16.gguf`. The CLI streams text to stdout
and writes status and a final JSON record to stderr. The record includes
prompt and output IDs, which can reveal your text. Defaults are 64 new
tokens, temperature 0 and seed 42. A positive temperature enables sampling
with an unsigned 32-bit seed. Allow 512 tokens total for the formatted
prompt and requested output.

## Verification and design

- `npm run test:gpu` compares WebGPU operators with small CPU reference calculations.
- After building and verifying both checkpoints, run `npm run test:real`
  with Chrome installed for native and browser integration and benchmarks.
- See [architecture and limitations](docs/inference.md) and
  [verification and baseline measurements](docs/validation.md).

## Contributing

Start with the [development flow](docs/development-flow.md) to take an Issue
through merge. Use the [review guidelines](docs/review-guidelines.md) to
evaluate a pull request. [AGENTS.md](AGENTS.md) summarizes the workflow for
contributors and ProjectWeave.
