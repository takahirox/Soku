# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-23T02-51-01.523Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `7f4699c3acfe4eb3d3b8ed721a176270a7bb4db9`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 263.7 [237.6–290.5] | 149.8 [144.1–155.2] | 62.1 [53.3–74.7] | N/A |
| 1.5B | 103.9 [98.6–113.1] | 93.3 [89.7–109.2] | N/A | N/A |
| 3B | 71.7 [63.4–73.6] | 59.5 [34.4–71.9] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.76×, 1.5B 1.11×, 3B 1.21×.

Soku ID rate divided by Transformers.js rate was 0.5B 4.25×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 3.26× | 3.26× | 0.39× | 2.67× |
| 1.5B | 42 → 17 | wllama | N/A | 2.37× | N/A | 1.99× |
| 1.5B | 42 → 17 | WebLLM | 2.28× | 2.28× | 0.62× | 1.71× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 3.02× | 3.02× | 0.47× | 2.48× |
| 1.5B | 225 → 17 | wllama | N/A | 2.88× | N/A | 2.34× |
| 1.5B | 225 → 17 | WebLLM | 2.99× | 2.99× | 0.52× | 2.13× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 3.26× | 3.26× | 0.40× | 2.53× |
| 1.5B | 42 → 49 | wllama | N/A | 2.44× | N/A | 1.78× |
| 1.5B | 42 → 49 | WebLLM | 2.42× | 2.42× | 0.62× | 1.65× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 5.66× | 5.66× | 0.27× | 4.04× |
| 3B | 42 → 17 | wllama | N/A | 5.35× | N/A | 4.34× |
| 3B | 42 → 17 | WebLLM | 5.38× | 5.38× | 0.40× | 3.14× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 5.68× | 5.68× | 0.34× | 4.05× |
| 3B | 225 → 17 | wllama | N/A | 7.48× | N/A | 5.62× |
| 3B | 225 → 17 | WebLLM | 8.84× | 8.84× | 0.28× | 4.75× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 5.56× | 5.56× | 0.28× | 3.69× |
| 3B | 42 → 49 | wllama | N/A | 5.29× | N/A | 3.65× |
| 3B | 42 → 49 | WebLLM | 5.80× | 5.80× | 0.37× | 3.00× |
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

2026-12-23T02:48:12.018Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 5.2 [2.4–8.0] | 930.2 [674.9–1185.5] | 935.4 [677.3–1193.5] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 5.4 [5.0–5.9] | 1022.9 [985.0–1060.9] | 1028.4 [990.0–1066.8] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 47.6 [39.6–55.6] | 928.2 [725.6–1130.8] | 975.8 [765.2–1186.4] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 24.8 [22.4–27.3] | 2963.2 [2264.3–3662.1] | 2988.0 [2286.7–3689.3] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 13.5 [13.0–14.5] | 13.6 [13.0–14.5] | 263.7 [237.6–290.5] | 1.00× | 74.4 [68.2–81.9] | 1.00× |
| 42 → 17 | wllama | N/A | 71.4 [61.4–75.3] | N/A | N/A | 161.2 [155.6–173.7] | 0.46× |
| 42 → 17 | WebLLM | 20.3 [20.0–32.3] | 20.3 [20.0–32.3] | 149.8 [144.1–155.2] | 0.57× | 127.4 [123.4–139.6] | 0.58× |
| 42 → 17 | Transformers.js | 41.4 [38.3–51.3] | 74.1 [65.6–85.7] | 62.1 [53.3–74.7] | 0.24× | 301.4 [252.5–342.5] | 0.25× |
| 225 → 17 | Soku | 61.4 [59.8–66.3] | 61.4 [59.8–66.3] | 174.4 [159.0–184.8] | 1.00× | 153.2 [146.4–166.9] | 1.00× |
| 225 → 17 | wllama | N/A | 104.1 [101.1–115.4] | N/A | N/A | 203.9 [193.8–251.7] | 0.75× |
| 225 → 17 | WebLLM | 40.1 [39.2–62.8] | 40.1 [39.2–62.9] | 123.2 [118.4–131.3] | 0.71× | 174.0 [161.0–192.8] | 0.88× |
| 225 → 17 | Transformers.js | 100.7 [93.9–126.6] | 134.9 [121.5–163.8] | 61.2 [53.7–73.9] | 0.35× | 363.1 [310.7–419.1] | 0.42× |
| 42 → 49 | Soku | 13.7 [12.7–14.7] | 13.7 [12.7–14.7] | 253.3 [225.0–274.8] | 1.00× | 204.2 [187.9–228.0] | 1.00× |
| 42 → 49 | wllama | N/A | 68.0 [65.7–75.4] | N/A | N/A | 370.7 [349.7–392.3] | 0.55× |
| 42 → 49 | WebLLM | 20.5 [19.7–20.8] | 20.5 [19.7–20.8] | 144.6 [128.7–148.1] | 0.57× | 352.5 [343.9–393.8] | 0.58× |
| 42 → 49 | Transformers.js | 42.0 [38.7–46.7] | 77.6 [65.1–79.5] | 60.0 [45.0–73.0] | 0.24× | 841.3 [696.7–1109.7] | 0.24× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 13.3 [12.8–14.2] | 263.6 [237.6–290.5] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 58.6 [53.7–62.5] | 161.8 [146.5–171.9] | N/A | 171 | N/A | 18 |
| 42 → 17 | WebLLM | 20.2 [19.9–32.2] | 151.4 [146.5–157.1] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 60.7 [59.3–65.4] | 174.4 [159.0–184.8] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 95.2 [91.1–102.2] | 151.5 [101.7–165.6] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 39.9 [39.0–62.7] | 124.6 [119.8–133.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 13.4 [12.5–14.3] | 253.3 [225.0–274.8] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 58.1 [54.2–62.5] | 154.7 [148.1–167.6] | N/A | 490.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 20.3 [19.5–20.6] | 146.3 [130.6–150.2] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-23T02:49:17.299Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.5 [2.3–4.6] | 1809.7 [1456.4–2163.0] | 1813.1 [1458.7–2167.6] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 5.6 [5.4–5.8] | 1736.7 [1572.1–1901.3] | 1742.3 [1577.5–1907.1] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 51.1 [42.7–59.6] | 1854.9 [1835.8–1874.0] | 1906.0 [1878.5–1933.6] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 16.6 [15.5–17.7] | 3155.7 [2737.1–3574.3] | 3172.4 [2752.7–3592.1] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 44.2 [41.7–47.7] | 44.2 [41.7–47.7] | 103.9 [98.6–113.1] | 1.00× | 198.4 [183.2–209.9] | 1.00× |
| 42 → 17 | wllama | N/A | 169.4 [154.7–186.5] | N/A | N/A | 320.1 [308.8–353.1] | 0.62× |
| 42 → 17 | WebLLM | 46.3 [44.8–51.6] | 46.4 [44.8–51.6] | 93.3 [89.7–109.2] | 0.90× | 218.2 [191.5–230.0] | 0.91× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 185.5 [171.9–198.2] | 185.5 [171.9–198.2] | 82.4 [80.1–88.5] | 1.00× | 379.7 [352.7–398.0] | 1.00× |
| 225 → 17 | wllama | N/A | 299.4 [287.2–322.7] | N/A | N/A | 477.3 [438.4–517.8] | 0.80× |
| 225 → 17 | WebLLM | 119.7 [102.8–123.6] | 119.7 [102.8–123.6] | 63.8 [61.7–77.1] | 0.77× | 369.9 [310.4–383.0] | 1.03× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 44.7 [41.7–47.5] | 44.7 [41.7–47.5] | 101.6 [97.2–108.5] | 1.00× | 516.9 [483.9–541.3] | 1.00× |
| 42 → 49 | wllama | N/A | 165.8 [149.2–186.1] | N/A | N/A | 661.4 [625.0–731.0] | 0.78× |
| 42 → 49 | WebLLM | 49.5 [44.1–51.8] | 49.5 [44.1–51.8] | 90.3 [84.6–107.0] | 0.89× | 580.9 [492.8–619.5] | 0.89× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 43.9 [41.5–47.4] | 103.9 [98.6–113.1] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 146.3 [134.3–161.6] | 95.4 [89.7–102.1] | N/A | 206 | N/A | 18 |
| 42 → 17 | WebLLM | 46.2 [44.7–51.5] | 94.2 [90.5–110.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 184.9 [171.4–197.5] | 82.4 [80.1–88.5] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 279.8 [273.9–308.7] | 87.1 [77.0–98.5] | N/A | 205 | N/A | 17 |
| 225 → 17 | WebLLM | 119.5 [102.7–123.5] | 64.2 [62.1–77.5] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 44.4 [41.5–47.2] | 101.6 [97.2–108.5] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 148.4 [138.2–160.7] | 94.0 [86.2–102.7] | N/A | 588 | N/A | 49 |
| 42 → 49 | WebLLM | 49.3 [44.0–51.6] | 91.3 [85.5–108.1] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-23T02:51:01.523Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 4.1 [3.0–5.3] | 4138.3 [3725.0–4551.7] | 4142.4 [3728.0–4556.9] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 7.0 [5.9–8.1] | 4075.7 [3580.6–4570.9] | 4082.7 [3588.7–4576.7] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 46.8 [41.2–52.4] | 2981.6 [2915.8–3047.4] | 3028.4 [2957.0–3099.9] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 76.7 [70.0–91.0] | 76.7 [70.0–91.0] | 71.7 [63.4–73.6] | 1.00× | 300.2 [287.4–343.3] | 1.00× |
| 42 → 17 | wllama | N/A | 382.2 [261.2–498.1] | N/A | N/A | 699.4 [481.6–935.6] | 0.43× |
| 42 → 17 | WebLLM | 109.3 [74.9–234.1] | 109.3 [74.9–234.1] | 59.5 [34.4–71.9] | 0.83× | 400.5 [300.9–640.1] | 0.75× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 348.2 [295.9–439.8] | 348.2 [295.9–439.8] | 58.8 [52.0–61.7] | 1.00× | 620.3 [555.2–747.2] | 1.00× |
| 225 → 17 | wllama | N/A | 778.3 [622.6–1088.2] | N/A | N/A | 1147.1 [873.2–1527.3] | 0.54× |
| 225 → 17 | WebLLM | 353.9 [245.4–581.1] | 353.9 [245.4–581.1] | 34.7 [20.8–45.8] | 0.59× | 827.0 [594.9–1349.1] | 0.75× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 76.1 [70.2–91.5] | 76.1 [70.2–91.5] | 70.9 [62.8–73.1] | 1.00× | 752.9 [726.9–855.2] | 1.00× |
| 42 → 49 | wllama | N/A | 359.8 [263.7–505.9] | N/A | N/A | 1351.9 [923.8–2019.1] | 0.56× |
| 42 → 49 | WebLLM | 118.8 [82.0–206.2] | 118.8 [82.0–206.2] | 52.9 [25.5–64.9] | 0.75× | 1059.1 [821.3–2090.3] | 0.71× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 76.4 [69.7–90.8] | 71.7 [63.4–73.6] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 345.1 [245.6–447.0] | 51.4 [33.3–68.0] | N/A | 256.5 | N/A | 18 |
| 42 → 17 | WebLLM | 109.1 [74.8–234.0] | 59.8 [34.5–72.3] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 347.4 [295.1–439.1] | 58.8 [52.0–61.7] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 749.6 [602.7–1047.0] | 47.3 [28.4–59.7] | N/A | 256.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 353.8 [245.3–580.9] | 34.8 [20.9–46.0] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 75.8 [69.8–91.3] | 70.9 [62.8–73.1] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 330.3 [237.5–455.6] | 52.3 [30.8–71.1] | N/A | 736.5 | N/A | 50 |
| 42 → 49 | WebLLM | 118.6 [81.9–206.0] | 53.2 [25.6–65.4] | 8 | 392 | 1 | 49 |
