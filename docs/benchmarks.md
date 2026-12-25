# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-25T10-06-03.787Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `dd20d14e497f7bbb5c12f602bf61249baf1ef7de`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 291.9 [285.2–298.6] | 208.0 [198.2–217.5] | 73.5 [59.8–77.0] | N/A |
| 1.5B | 124.7 [120.3–128.5] | 118.1 [99.1–132.3] | N/A | N/A |
| 3B | 79.9 [74.9–83.3] | 70.6 [64.8–84.3] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.40×, 1.5B 1.06×, 3B 1.13×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.97×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 2.90× | 2.90× | 0.43× | 2.44× |
| 1.5B | 42 → 17 | wllama | N/A | 2.24× | N/A | 1.89× |
| 1.5B | 42 → 17 | WebLLM | 2.14× | 2.14× | 0.57× | 1.85× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.74× | 2.74× | 0.53× | 2.20× |
| 1.5B | 225 → 17 | wllama | N/A | 2.42× | N/A | 2.11× |
| 1.5B | 225 → 17 | WebLLM | 2.45× | 2.45× | 0.51× | 2.12× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.99× | 2.99× | 0.44× | 2.32× |
| 1.5B | 42 → 49 | wllama | N/A | 2.13× | N/A | 1.76× |
| 1.5B | 42 → 49 | WebLLM | 2.15× | 2.15× | 0.57× | 1.79× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 4.14× | 4.14× | 0.27× | 3.74× |
| 3B | 42 → 17 | wllama | N/A | 3.92× | N/A | 3.19× |
| 3B | 42 → 17 | WebLLM | 4.27× | 4.27× | 0.34× | 3.25× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 4.09× | 4.09× | 0.35× | 3.29× |
| 3B | 225 → 17 | wllama | N/A | 5.71× | N/A | 4.55× |
| 3B | 225 → 17 | WebLLM | 6.09× | 6.09× | 0.30× | 4.14× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 4.09× | 4.09× | 0.29× | 3.51× |
| 3B | 42 → 49 | wllama | N/A | 4.27× | N/A | 2.99× |
| 3B | 42 → 49 | WebLLM | 4.39× | 4.39× | 0.35× | 2.97× |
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

2026-12-25T10:03:51.212Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.8 [2.6–2.9] | 638.4 [617.6–659.1] | 641.1 [620.5–661.7] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.9 [3.6–4.2] | 737.4 [729.9–744.9] | 741.3 [733.5–749.1] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 39.5 [39.4–39.7] | 716.6 [683.9–749.3] | 756.1 [723.3–789.0] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 17.5 [16.0–19.1] | 1981.9 [1960.1–2003.7] | 1999.5 [1979.2–2019.7] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.9 [10.1–11.3] | 10.9 [10.1–11.3] | 291.9 [285.2–298.6] | 1.00× | 65.7 [63.7–67.3] | 1.00× |
| 42 → 17 | wllama | N/A | 67.9 [63.7–70.6] | N/A | N/A | 149.9 [144.1–182.8] | 0.44× |
| 42 → 17 | WebLLM | 19.1 [18.2–19.7] | 19.1 [18.2–19.7] | 208.0 [198.2–217.5] | 0.71× | 96.0 [91.8–100.1] | 0.68× |
| 42 → 17 | Transformers.js | 38.8 [37.4–43.8] | 66.6 [63.7–75.4] | 73.5 [59.8–77.0] | 0.25× | 256.7 [245.4–308.2] | 0.26× |
| 225 → 17 | Soku | 48.4 [47.2–50.1] | 48.4 [47.2–50.1] | 184.7 [181.7–189.6] | 1.00× | 135.0 [131.6–138.2] | 1.00× |
| 225 → 17 | wllama | N/A | 110.2 [105.2–111.4] | N/A | N/A | 194.0 [187.5–205.4] | 0.70× |
| 225 → 17 | WebLLM | 39.8 [38.5–42.4] | 39.8 [38.5–42.4] | 159.0 [152.1–162.8] | 0.86× | 140.3 [136.8–147.6] | 0.96× |
| 225 → 17 | Transformers.js | 94.7 [92.6–105.8] | 123.8 [118.1–154.4] | 65.7 [37.6–75.5] | 0.36× | 341.7 [304.7–531.8] | 0.40× |
| 42 → 49 | Soku | 10.6 [10.2–11.3] | 10.6 [10.2–11.3] | 277.1 [269.8–283.5] | 1.00× | 183.8 [179.6–188.8] | 1.00× |
| 42 → 49 | wllama | N/A | 67.9 [65.4–70.3] | N/A | N/A | 324.4 [318.9–363.6] | 0.57× |
| 42 → 49 | WebLLM | 18.9 [18.1–19.8] | 18.9 [18.1–19.8] | 200.1 [196.3–207.6] | 0.72× | 258.9 [249.4–264.4] | 0.71× |
| 42 → 49 | Transformers.js | 38.8 [37.6–41.8] | 66.5 [63.9–76.4] | 74.0 [59.1–75.5] | 0.27× | 687.5 [673.7–852.7] | 0.27× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.7 [9.9–11.1] | 291.9 [285.2–298.6] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 58.3 [57.3–60.3] | 182.2 [135.4–185.5] | N/A | 171.5 | N/A | 18 |
| 42 → 17 | WebLLM | 19.0 [18.1–19.6] | 209.2 [200.0–218.9] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 47.8 [46.7–49.6] | 184.7 [181.7–189.5] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 99.4 [97.2–102.4] | 178.2 [152.2–181.4] | N/A | 171.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 39.7 [38.4–42.3] | 160.0 [153.3–163.9] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.4 [9.9–11.1] | 277.0 [269.8–283.5] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 59.2 [57.0–60.6] | 182.5 [160.4–185.9] | N/A | 491.5 | N/A | 50 |
| 42 → 49 | WebLLM | 18.8 [18.0–19.8] | 201.9 [198.3–209.7] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-25T10:04:41.224Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.5 [2.4–2.5] | 1351.4 [1325.3–1377.6] | 1353.9 [1327.7–1380.0] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.3 [3.2–3.3] | 1258.3 [1243.4–1273.2] | 1261.6 [1246.6–1276.5] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 49.5 [39.9–59.1] | 1526.4 [1218.4–1834.5] | 1576.0 [1258.3–1893.6] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 17.8 [17.4–18.3] | 2384.6 [2340.3–2428.8] | 2402.4 [2358.6–2446.2] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 31.6 [30.1–33.0] | 31.6 [30.1–33.0] | 124.7 [120.3–128.5] | 1.00× | 160.0 [154.6–165.8] | 1.00× |
| 42 → 17 | wllama | N/A | 151.9 [123.7–177.5] | N/A | N/A | 283.8 [241.6–326.9] | 0.56× |
| 42 → 17 | WebLLM | 40.8 [36.8–48.3] | 40.8 [36.8–48.3] | 118.1 [99.1–132.3] | 0.95× | 177.2 [157.7–208.6] | 0.90× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 132.6 [125.2–140.4] | 132.6 [125.2–140.4] | 97.7 [93.4–100.8] | 1.00× | 297.2 [284.0–311.0] | 1.00× |
| 225 → 17 | wllama | N/A | 266.7 [227.0–333.5] | N/A | N/A | 409.0 [343.6–499.8] | 0.73× |
| 225 → 17 | WebLLM | 97.4 [91.8–118.7] | 97.4 [91.8–118.7] | 80.4 [65.7–90.2] | 0.82× | 298.1 [269.2–362.2] | 1.00× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 31.7 [30.1–33.1] | 31.7 [30.1–33.1] | 121.6 [118.0–126.8] | 1.00× | 426.5 [408.7–440.0] | 1.00× |
| 42 → 49 | wllama | N/A | 144.8 [125.2–189.0] | N/A | N/A | 570.6 [495.1–661.2] | 0.75× |
| 42 → 49 | WebLLM | 40.6 [36.8–47.1] | 40.6 [36.8–47.1] | 113.5 [100.2–126.5] | 0.93× | 464.1 [416.4–524.0] | 0.92× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 31.4 [29.8–32.8] | 124.7 [120.3–128.5] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 135.4 [114.7–159.6] | 108.4 [99.8–127.1] | N/A | 205 | N/A | 18 |
| 42 → 17 | WebLLM | 40.7 [36.7–48.2] | 118.9 [99.9–133.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 132.1 [124.7–139.9] | 97.7 [93.4–100.8] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 255.7 [217.4–321.5] | 107.0 [82.6–128.2] | N/A | 205 | N/A | 17 |
| 225 → 17 | WebLLM | 97.3 [91.8–118.6] | 80.9 [66.1–90.6] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 31.5 [29.9–32.9] | 121.6 [118.0–126.8] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 132.5 [114.6–170.4] | 111.6 [99.4–128.3] | N/A | 588.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 40.5 [36.7–47.0] | 114.3 [101.1–127.3] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-25T10:06:03.787Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.4 [2.4–2.5] | 2414.6 [2339.4–2489.8] | 2417.0 [2341.8–2492.2] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 4.2 [3.4–5.0] | 2666.9 [2476.0–2857.8] | 2671.1 [2479.4–2862.8] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 41.6 [40.2–43.1] | 2738.0 [2721.6–2754.4] | 2779.7 [2764.7–2794.6] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 45.1 [42.2–50.2] | 45.1 [42.2–50.2] | 79.9 [74.9–83.3] | 1.00× | 245.6 [234.4–263.9] | 1.00× |
| 42 → 17 | wllama | N/A | 266.3 [254.4–307.4] | N/A | N/A | 478.6 [462.1–539.1] | 0.51× |
| 42 → 17 | WebLLM | 81.6 [64.6–89.9] | 81.6 [64.6–89.9] | 70.6 [64.8–84.3] | 0.88× | 312.4 [254.4–329.5] | 0.79× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 197.7 [186.5–231.1] | 197.7 [186.5–231.1] | 65.0 [59.5–67.8] | 1.00× | 443.9 [422.4–500.0] | 1.00× |
| 225 → 17 | wllama | N/A | 629.5 [583.7–705.9] | N/A | N/A | 883.5 [820.6–962.3] | 0.50× |
| 225 → 17 | WebLLM | 242.5 [201.0–266.6] | 242.5 [201.0–266.6] | 48.3 [44.5–53.7] | 0.74× | 581.0 [505.7–613.4] | 0.76× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 43.3 [42.2–50.1] | 43.3 [42.2–50.1] | 79.9 [73.9–81.8] | 1.00× | 644.5 [628.8–699.3] | 1.00× |
| 42 → 49 | wllama | N/A | 290.0 [255.7–315.4] | N/A | N/A | 970.8 [920.8–1019.1] | 0.66× |
| 42 → 49 | WebLLM | 83.1 [64.1–91.0] | 83.1 [64.1–91.0] | 70.5 [62.1–80.5] | 0.88× | 768.7 [660.8–852.4] | 0.84× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 44.8 [42.0–50.0] | 79.9 [74.9–83.3] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 244.4 [226.9–280.1] | 69.1 [64.6–71.9] | N/A | 256 | N/A | 18 |
| 42 → 17 | WebLLM | 81.4 [64.5–89.8] | 71.0 [65.3–84.9] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 197.1 [185.9–230.5] | 65.0 [59.5–67.8] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 604.2 [564.1–677.2] | 59.8 [56.7–63.1] | N/A | 256 | N/A | 17 |
| 225 → 17 | WebLLM | 242.3 [200.8–266.5] | 48.5 [44.7–53.9] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 43.1 [41.9–49.8] | 79.9 [73.9–81.8] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 260.4 [239.9–290.0] | 68.8 [66.4–70.6] | N/A | 737 | N/A | 50 |
| 42 → 49 | WebLLM | 83.0 [64.0–90.9] | 70.9 [62.6–81.0] | 8 | 392 | 1 | 49 |
