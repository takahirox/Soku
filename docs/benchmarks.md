# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-25T16-29-58.223Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `5469d8a6c9e306aba1424598ae337b642c826cb5`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 269.0 [260.9–288.3] | 181.2 [167.4–202.8] | 73.9 [66.6–76.0] | N/A |
| 1.5B | 108.4 [105.7–121.1] | 120.1 [113.7–127.9] | N/A | N/A |
| 3B | 69.7 [66.5–73.2] | 65.9 [63.2–72.5] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.48×, 1.5B 0.90×, 3B 1.06×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.64×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 3.32× | 3.32× | 0.40× | 2.61× |
| 1.5B | 42 → 17 | wllama | N/A | 2.55× | N/A | 2.15× |
| 1.5B | 42 → 17 | WebLLM | 2.20× | 2.20× | 0.66× | 1.62× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 3.10× | 3.10× | 0.50× | 2.38× |
| 1.5B | 225 → 17 | wllama | N/A | 2.95× | N/A | 2.43× |
| 1.5B | 225 → 17 | WebLLM | 2.64× | 2.64× | 0.55× | 2.03× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 3.33× | 3.33× | 0.41× | 2.46× |
| 1.5B | 42 → 49 | wllama | N/A | 2.53× | N/A | 1.85× |
| 1.5B | 42 → 49 | WebLLM | 2.18× | 2.18× | 0.63× | 1.62× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 4.92× | 4.92× | 0.26× | 4.03× |
| 3B | 42 → 17 | wllama | N/A | 4.74× | N/A | 3.75× |
| 3B | 42 → 17 | WebLLM | 4.35× | 4.35× | 0.36× | 3.01× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 4.97× | 4.97× | 0.33× | 3.74× |
| 3B | 225 → 17 | wllama | N/A | 6.61× | N/A | 5.05× |
| 3B | 225 → 17 | WebLLM | 6.52× | 6.52× | 0.30× | 4.15× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 4.96× | 4.96× | 0.27× | 3.78× |
| 3B | 42 → 49 | wllama | N/A | 4.52× | N/A | 3.09× |
| 3B | 42 → 49 | WebLLM | 4.58× | 4.58× | 0.35× | 2.99× |
| 3B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |

## How to read the measurements

Medians [min–max] from eight trials per workload over two isolated loads in reverse order,
with two warmups per fixture per load. Each request starts fresh at batch one, context budget
512 and repetition penalty one. Soku runs production greedy decoding. wllama uses eight
threads, full layer offload, f16 KV and FlashAttention off. WebLLM uses near-greedy
sampling with top-p 0.00001 and seed 42. Transformers.js uses greedy ONNX Runtime Web 1.31.0-dev.20260914-8d85527a0.

First ID and first visible text include formatting and tokenization. Total includes stream completion.
Within each model, decode vs Soku is engine rate / Soku rate and total speed is Soku time / engine time.
Above 1× in those columns favors the other engine. Native counters use [different boundaries](comparing.md#measurement).
Queue submissions and read mappings are cumulative medians through first ID and completion.
All included requests used Apple Metal. Some operations may run on CPU.

Startup covers two local loads, excluding downloads. Model MiB counts GGUF, MLC weight shards or ONNX graph
and weights. GPU bytes sum observed WebGPU buffer requests through initialization, including temporary
buffers. Lazy allocations may come later. Measured VRAM, heap and process memory are N/A.
Raw records contain exact IDs, configurations, logs, timestamps and artifact SHA-256.

## Qwen2.5-0.5B-Instruct

2026-12-25T16:27:25.607Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.0 [2.7–3.4] | 749.7 [687.7–811.8] | 752.8 [690.3–815.2] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 4.3 [2.9–5.7] | 791.9 [704.1–879.8] | 796.2 [707.0–885.5] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 45.1 [40.1–50.0] | 784.3 [709.9–858.8] | 829.4 [750.0–908.8] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 17.5 [15.6–19.4] | 2508.5 [2446.0–2571.0] | 2526.0 [2465.4–2586.6] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 11.0 [10.8–11.2] | 11.0 [10.8–11.2] | 269.0 [260.9–288.3] | 1.00× | 70.5 [66.3–72.5] | 1.00× |
| 42 → 17 | wllama | N/A | 60.7 [58.9–62.5] | N/A | N/A | 137.5 [136.3–157.1] | 0.51× |
| 42 → 17 | WebLLM | 18.4 [18.2–19.1] | 18.4 [18.2–19.1] | 181.2 [167.4–202.8] | 0.67× | 107.0 [97.1–114.5] | 0.66× |
| 42 → 17 | Transformers.js | 39.0 [37.6–40.5] | 66.1 [64.4–70.9] | 73.9 [66.6–76.0] | 0.27× | 256.0 [248.3–281.1] | 0.28× |
| 225 → 17 | Soku | 49.0 [48.2–49.8] | 49.0 [48.2–49.8] | 173.7 [170.9–180.3] | 1.00× | 141.2 [137.1–143.2] | 1.00× |
| 225 → 17 | wllama | N/A | 93.9 [90.0–98.3] | N/A | N/A | 171.3 [167.0–176.1] | 0.82× |
| 225 → 17 | WebLLM | 37.8 [37.7–38.8] | 37.8 [37.7–38.8] | 146.4 [136.5–155.1] | 0.84× | 147.2 [141.0–156.1] | 0.96× |
| 225 → 17 | Transformers.js | 95.1 [92.2–106.5] | 123.6 [118.1–155.4] | 72.1 [40.3–77.7] | 0.42× | 318.0 [298.3–504.1] | 0.44× |
| 42 → 49 | Soku | 11.0 [10.8–11.2] | 11.0 [10.8–11.2] | 256.2 [249.5–269.6] | 1.00× | 198.4 [188.9–203.5] | 1.00× |
| 42 → 49 | wllama | N/A | 58.4 [56.2–62.5] | N/A | N/A | 307.1 [289.6–340.2] | 0.65× |
| 42 → 49 | WebLLM | 18.4 [18.1–19.3] | 18.4 [18.1–19.3] | 182.3 [163.7–188.7] | 0.71× | 281.7 [272.5–312.6] | 0.70× |
| 42 → 49 | Transformers.js | 39.1 [38.3–43.0] | 67.2 [64.7–73.2] | 71.1 [62.3–78.1] | 0.28× | 714.7 [653.5–808.8] | 0.28× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.8 [10.6–10.9] | 269.0 [260.9–288.3] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 51.5 [49.7–53.0] | 194.2 [156.2–199.9] | N/A | 172 | N/A | 18 |
| 42 → 17 | WebLLM | 18.3 [18.0–18.9] | 184.0 [170.2–205.9] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 48.4 [47.6–49.2] | 173.7 [170.9–180.3] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 84.0 [82.4–88.1] | 193.2 [182.9–199.0] | N/A | 172 | N/A | 18 |
| 225 → 17 | WebLLM | 37.7 [37.6–38.7] | 148.3 [138.2–157.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.7 [10.6–10.9] | 256.1 [249.5–269.6] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 51.5 [49.7–52.9] | 189.0 [167.9–202.1] | N/A | 490 | N/A | 49 |
| 42 → 49 | WebLLM | 18.2 [18.0–19.2] | 185.5 [166.6–191.9] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-25T16:28:20.163Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.4 [3.1–3.6] | 1575.9 [1482.5–1669.3] | 1579.3 [1485.7–1672.9] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 6.8 [3.3–10.4] | 1548.7 [1370.9–1726.5] | 1555.6 [1374.2–1736.9] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 43.2 [41.2–45.2] | 1513.6 [1431.0–1596.2] | 1556.7 [1476.1–1637.4] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 15.8 [14.9–16.8] | 3642.3 [3298.4–3986.1] | 3658.1 [3313.3–4002.9] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 36.6 [31.6–37.8] | 36.6 [31.6–37.8] | 108.4 [105.7–121.1] | 1.00× | 184.3 [163.8–189.2] | 1.00× |
| 42 → 17 | wllama | N/A | 154.5 [138.0–171.4] | N/A | N/A | 295.5 [264.2–319.6] | 0.62× |
| 42 → 17 | WebLLM | 40.4 [38.3–43.8] | 40.4 [38.3–43.8] | 120.1 [113.7–127.9] | 1.11× | 173.8 [163.4–183.9] | 1.06× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 152.0 [132.2–159.5] | 152.0 [132.2–159.5] | 87.0 [83.3–96.0] | 1.00× | 335.9 [298.9–351.6] | 1.00× |
| 225 → 17 | wllama | N/A | 277.1 [262.5–299.5] | N/A | N/A | 416.4 [394.8–483.4] | 0.81× |
| 225 → 17 | WebLLM | 99.9 [94.1–113.7] | 99.9 [94.1–113.7] | 80.5 [73.7–84.5] | 0.92× | 298.2 [283.7–329.3] | 1.13× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 36.6 [31.6–37.9] | 36.6 [31.6–37.9] | 106.3 [103.3–122.3] | 1.00× | 488.0 [424.0–502.7] | 1.00× |
| 42 → 49 | wllama | N/A | 148.0 [135.1–178.5] | N/A | N/A | 569.3 [529.6–657.3] | 0.86× |
| 42 → 49 | WebLLM | 40.0 [37.4–45.7] | 40.0 [37.4–45.7] | 115.6 [97.4–123.3] | 1.09× | 455.4 [427.8–538.7] | 1.07× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 36.4 [31.4–37.6] | 108.4 [105.7–121.1] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 135.2 [123.6–145.2] | 106.2 [97.0–119.4] | N/A | 205 | N/A | 18 |
| 42 → 17 | WebLLM | 40.3 [38.2–43.7] | 121.2 [114.7–129.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 151.4 [131.7–158.8] | 87.0 [83.3–96.0] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 262.2 [248.1–286.3] | 107.5 [82.0–113.2] | N/A | 205 | N/A | 17 |
| 225 → 17 | WebLLM | 99.7 [93.9–113.6] | 81.0 [74.2–85.0] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 36.3 [31.3–37.6] | 106.3 [103.3–122.3] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 134.7 [125.7–157.4] | 111.7 [98.0–119.0] | N/A | 589.5 | N/A | 50 |
| 42 → 49 | WebLLM | 39.9 [37.3–45.6] | 116.7 [98.5–124.5] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-25T16:29:58.223Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.4 [2.9–4.0] | 3112.1 [2903.6–3320.6] | 3115.5 [2906.6–3324.5] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 5.7 [3.2–8.2] | 3197.2 [2885.2–3509.2] | 3203.0 [2888.5–3517.5] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 77.0 [64.5–89.6] | 3620.4 [3279.9–3961.0] | 3697.5 [3369.4–4025.5] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 54.3 [52.0–57.0] | 54.3 [52.0–57.0] | 69.7 [66.5–73.2] | 1.00× | 284.1 [270.5–297.5] | 1.00× |
| 42 → 17 | wllama | N/A | 287.8 [256.5–318.4] | N/A | N/A | 516.4 [476.1–546.1] | 0.55× |
| 42 → 17 | WebLLM | 80.0 [74.1–84.9] | 80.0 [74.1–84.9] | 65.9 [63.2–72.5] | 0.95× | 322.1 [294.9–338.1] | 0.88× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 243.8 [234.3–257.9] | 243.8 [234.3–257.9] | 56.5 [54.4–58.9] | 1.00× | 528.5 [505.8–550.4] | 1.00× |
| 225 → 17 | wllama | N/A | 621.0 [587.4–665.8] | N/A | N/A | 864.3 [831.3–930.6] | 0.61× |
| 225 → 17 | WebLLM | 246.7 [226.7–272.2] | 246.7 [226.7–272.3] | 44.2 [40.9–48.3] | 0.78× | 611.1 [561.0–657.5] | 0.86× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 54.5 [52.8–56.5] | 54.5 [52.8–56.5] | 68.9 [66.3–71.3] | 1.00× | 750.3 [725.9–780.1] | 1.00× |
| 42 → 49 | wllama | N/A | 264.3 [250.7–304.2] | N/A | N/A | 949.1 [907.0–998.5] | 0.79× |
| 42 → 49 | WebLLM | 84.2 [78.8–91.7] | 84.2 [78.8–91.7] | 63.4 [58.9–65.9] | 0.92× | 843.4 [810.8–906.3] | 0.89× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 54.0 [51.8–56.8] | 69.7 [66.5–73.2] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 257.3 [227.8–290.0] | 66.4 [64.0–70.8] | N/A | 257 | N/A | 18 |
| 42 → 17 | WebLLM | 79.8 [74.0–84.7] | 66.3 [63.7–73.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 242.9 [233.7–257.2] | 56.5 [54.4–58.9] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 589.2 [565.6–637.1] | 59.1 [54.0–62.9] | N/A | 256.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 246.6 [226.6–272.0] | 44.4 [41.2–48.5] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 54.3 [52.5–56.1] | 68.9 [66.3–71.3] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 248.8 [235.2–276.7] | 68.7 [66.7–72.5] | N/A | 735 | N/A | 49 |
| 42 → 49 | WebLLM | 84.0 [78.6–91.5] | 63.9 [59.4–66.3] | 8 | 392 | 1 | 49 |
