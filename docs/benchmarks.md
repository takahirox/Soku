# Browser inference benchmarks

Series 2 · 2026-12-21T05:36:12.737Z · [Raw JSON](evidence/compare/2026-12-21T05-36-12.737Z.json) · [History](evidence/compare/) · [Reproduce or refresh](comparing.md)

Measured Soku revision `fc239ef65397db5f7be431c0d431491217edac56`.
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
| 42 → 17 | Soku | 94.6 [93.3–97.6] | 94.6 [93.3–97.6] | 301.1 [290.2–308.8] | 1.00× | 147.7 [145.7–152.8] | 1.00× |
| 42 → 17 | wllama | N/A | 59.3 [57.9–64.7] | N/A | N/A | 136.4 [131.5–168.9] | 1.08× |
| 42 → 17 | WebLLM | 17.7 [17.5–18.1] | 17.7 [17.5–18.1] | 212.5 [193.5–219.9] | 0.71× | 93.0 [90.4–100.4] | 1.59× |
| 42 → 17 | Transformers.js | 37.8 [37.4–38.9] | 64.2 [63.4–72.4] | 77.4 [47.0–80.0] | 0.26× | 245.3 [237.6–378.0] | 0.60× |
| 225 → 17 | Soku | 117.4 [116.2–122.0] | 117.5 [116.2–122.0] | 186.9 [182.1–192.7] | 1.00× | 203.1 [199.2–209.8] | 1.00× |
| 225 → 17 | wllama | N/A | 94.7 [89.6–116.9] | N/A | N/A | 169.8 [162.2–195.0] | 1.20× |
| 225 → 17 | WebLLM | 37.3 [37.0–37.7] | 37.3 [37.0–37.7] | 160.0 [151.4–169.5] | 0.86× | 137.2 [131.4–143.3] | 1.48× |
| 225 → 17 | Transformers.js | 91.9 [90.9–93.9] | 105.9 [104.4–108.9] | 77.3 [73.5–79.9] | 0.41× | 299.0 [292.1–311.8] | 0.68× |
| 42 → 49 | Soku | 94.8 [94.1–99.7] | 94.8 [94.1–99.7] | 282.1 [268.2–287.2] | 1.00× | 264.9 [261.7–278.4] | 1.00× |
| 42 → 49 | wllama | N/A | 59.3 [55.0–65.0] | N/A | N/A | 293.6 [280.0–337.8] | 0.90× |
| 42 → 49 | WebLLM | 17.8 [17.5–18.4] | 17.8 [17.5–18.4] | 208.1 [188.8–218.1] | 0.74× | 248.6 [237.6–272.3] | 1.07× |
| 42 → 49 | Transformers.js | 37.7 [37.3–38.7] | 63.5 [61.6–64.6] | 78.3 [65.1–79.8] | 0.28× | 650.9 [640.5–775.8] | 0.41× |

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
| 42 → 17 | Soku | 94.4 [93.1–97.4] | 301.0 [290.2–308.8] | 42 | 58 | 1 | 17 |
| 42 → 17 | wllama | 50.6 [49.3–53.7] | 197.1 [138.9–205.5] | N/A | 172 | N/A | 18 |
| 42 → 17 | WebLLM | 17.6 [17.4–18.0] | 214.3 [194.7–221.3] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 117.1 [115.9–121.8] | 186.9 [182.1–192.7] | 8 | 24 | 1 | 17 |
| 225 → 17 | wllama | 84.7 [82.3–108.5] | 199.1 [185.5–205.9] | N/A | 172 | N/A | 18 |
| 225 → 17 | WebLLM | 37.2 [36.9–37.6] | 161.5 [152.8–170.6] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 94.6 [93.9–99.5] | 282.1 [268.2–287.2] | 42 | 90 | 1 | 49 |
| 42 → 49 | wllama | 51.2 [49.3–54.9] | 201.0 [172.5–208.8] | N/A | 491.5 | N/A | 50 |
| 42 → 49 | WebLLM | 17.7 [17.4–18.3] | 210.0 [190.3–219.8] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-0.5B-Instruct and local startup

| Engine | Version | Format | Model revision | Model MiB | Import ms | Load ms | Ready ms |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.5 | 852.9 | 855.3 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 4.0 | 904.0 | 908.0 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 37.6 | 702.2 | 739.8 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 17.8 | 2231.1 | 2248.9 |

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
