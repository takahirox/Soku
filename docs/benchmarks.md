# Browser inference benchmarks

Series 2 · 2026-12-21T06:57:44.428Z · [Raw JSON](evidence/compare/2026-12-21T06-57-44.428Z.json) · [History](evidence/compare/) · [Reproduce or refresh](comparing.md)

Measured Soku revision `2e49d19e88771a4ab91b109b4bc2a1d5ba8460e1`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.108.

**Only Soku and wllama share identical weights** (GGUF Q4_0, 408.9 MiB).
WebLLM (MLC q4f16_1, 265.1 MiB) and Transformers.js (ONNX q4, 749.7 MiB)
differ in precision, layout and outputs. Compare applications on this Mac.
These timings cannot isolate kernel performance.

## Warm generation on Apple WebGPU

Eight trials per row across two isolated loads in opposite order, two warmups
per fixture per load. Medians [min–max]. Counts are prompt → generated IDs.
Above 1× means faster than Soku (ID rate divided by Soku rate, or Soku total
divided by engine total). See the [configuration audit and repeats](comparing.md#series-2-results).

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 22.7 [21.8–22.8] | 22.7 [21.8–22.8] | 296.5 [287.3–306.8] | 1.00× | 76.5 [74.0–78.5] | 1.00× |
| 42 → 17 | wllama | N/A | 58.3 [55.4–58.9] | N/A | N/A | 132.1 [128.8–160.1] | 0.58× |
| 42 → 17 | WebLLM | 17.8 [17.3–18.3] | 17.8 [17.3–18.3] | 214.1 [197.4–225.1] | 0.72× | 92.7 [88.6–99.2] | 0.82× |
| 42 → 17 | Transformers.js | 37.9 [37.5–38.4] | 64.5 [62.1–66.9] | 77.5 [74.1–82.3] | 0.26× | 244.5 [232.4–254.5] | 0.31× |
| 225 → 17 | Soku | 117.0 [115.3–118.3] | 117.0 [115.3–118.3] | 187.8 [181.4–199.2] | 1.00× | 202.5 [195.6–206.1] | 1.00× |
| 225 → 17 | wllama | N/A | 89.1 [88.3–99.2] | N/A | N/A | 162.9 [161.4–172.8] | 1.24× |
| 225 → 17 | WebLLM | 36.9 [36.8–37.4] | 36.9 [36.8–37.4] | 169.1 [160.4–171.9] | 0.90× | 131.5 [130.0–137.2] | 1.54× |
| 225 → 17 | Transformers.js | 93.8 [91.1–100.5] | 107.9 [104.7–124.9] | 75.7 [45.6–79.0] | 0.40× | 305.5 [293.8–451.8] | 0.66× |
| 42 → 49 | Soku | 22.4 [21.9–23.1] | 22.4 [21.9–23.1] | 276.4 [271.4–287.4] | 1.00× | 196.1 [189.1–199.9] | 1.00× |
| 42 → 49 | wllama | N/A | 58.1 [55.5–59.2] | N/A | N/A | 286.6 [284.1–329.5] | 0.68× |
| 42 → 49 | WebLLM | 17.7 [17.4–18.2] | 17.7 [17.4–18.2] | 213.1 [194.1–219.4] | 0.77× | 243.2 [236.3–265.3] | 0.81× |
| 42 → 49 | Transformers.js | 37.6 [37.3–38.7] | 63.8 [62.0–65.2] | 77.8 [77.0–79.3] | 0.28× | 654.3 [644.0–661.4] | 0.30× |

Requests include chat formatting, tokenization, streaming detokenization and
completion. ID decode spans the first through last observed sampled ID.
First text means the first nonempty stream output. wllama buffers text and
exposes no timed IDs in normal streaming, so its ID rate and ratio are N/A.
Each GGUF output matches exactly, including a separate wllama ID replay.

## Native counters and GPU activity

Native timers use [different boundaries](comparing.md#measurement). Do not
compare their rates directly. Median queue submissions and read mappings
are cumulative through first ID and through completion. A missing split
means there was no reliable ID event. Counts alone cannot explain latency.

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 22.5 [21.7–22.6] | 296.4 [287.2–306.8] | 2 | 18 | 1 | 17 |
| 42 → 17 | wllama | 49.4 [49.3–50.0] | 203.1 [149.1–204.3] | N/A | 171.5 | N/A | 18 |
| 42 → 17 | WebLLM | 17.7 [17.2–18.2] | 216.3 [199.8–226.2] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 116.7 [115.0–118.0] | 187.8 [181.3–199.2] | 8 | 24 | 1 | 17 |
| 225 → 17 | wllama | 82.1 [81.9–91.8] | 202.8 [201.2–205.8] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 36.8 [36.7–37.3] | 170.3 [162.5–173.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 22.2 [21.7–22.8] | 276.4 [271.4–287.4] | 2 | 50 | 1 | 49 |
| 42 → 49 | wllama | 49.7 [49.4–49.9] | 204.7 [173.9–206.0] | N/A | 491 | N/A | 50 |
| 42 → 49 | WebLLM | 17.6 [17.4–18.1] | 215.0 [197.2–220.7] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-0.5B-Instruct and local startup

| Engine | Version | Format | Model revision | Model MiB | Import ms | Load ms | Ready ms |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.0 | 846.6 | 848.6 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 5.7 | 697.4 | 703.1 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 37.0 | 702.2 | 739.2 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 17.2 | 2003.8 | 2021.0 |

First initialization per engine from verified local files, excluding Internet
downloads. Model sizes count GGUF, MLC weight shards or ONNX graph and weights.
Process memory, JS heap and measured VRAM are N/A. Raw Soku GPU buffer bytes
are requested allocations.

Batch one, greedy settings, no prompt reuse or drafting. Soku uses production
defaults. wllama uses eight threads, FlashAttention off and 25/25 layers on
WebGPU. WebLLM uses seeded near-greedy sampling. Transformers.js uses ONNX
Runtime Web 1.31.0-dev.20260914-8d85527a0 with sampling disabled.
All included runs submit work to Apple Metal. Individual operations can run
on CPU. The raw files include settings, device logs, IDs and SHA-256 digests.
