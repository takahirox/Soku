# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-23T06-05-24.973Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `8729fd975511bb322f222f913d3e7c7ce084cf13`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 300.2 [293.1–306.4] | 185.2 [138.6–223.3] | 75.5 [52.5–80.3] | N/A |
| 1.5B | 111.6 [102.6–118.4] | 105.6 [89.3–128.2] | N/A | N/A |
| 3B | 78.0 [60.2–84.4] | 76.4 [66.0–89.9] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.62×, 1.5B 1.06×, 3B 1.02×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.98×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 3.61× | 3.61× | 0.37× | 2.83× |
| 1.5B | 42 → 17 | wllama | N/A | 2.58× | N/A | 2.13× |
| 1.5B | 42 → 17 | WebLLM | 2.62× | 2.62× | 0.57× | 1.92× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 3.26× | 3.26× | 0.47× | 2.54× |
| 1.5B | 225 → 17 | wllama | N/A | 2.99× | N/A | 2.37× |
| 1.5B | 225 → 17 | WebLLM | 3.32× | 3.32× | 0.46× | 2.45× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 3.57× | 3.57× | 0.39× | 2.64× |
| 1.5B | 42 → 49 | wllama | N/A | 2.60× | N/A | 1.80× |
| 1.5B | 42 → 49 | WebLLM | 2.57× | 2.57× | 0.56× | 1.80× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 6.03× | 6.03× | 0.26× | 4.19× |
| 3B | 42 → 17 | wllama | N/A | 4.23× | N/A | 3.14× |
| 3B | 42 → 17 | WebLLM | 4.15× | 4.15× | 0.41× | 2.76× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 6.12× | 6.12× | 0.33× | 4.15× |
| 3B | 225 → 17 | wllama | N/A | 5.67× | N/A | 4.00× |
| 3B | 225 → 17 | WebLLM | 6.06× | 6.06× | 0.34× | 3.73× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 6.03× | 6.03× | 0.27× | 3.88× |
| 3B | 42 → 49 | wllama | N/A | 4.11× | N/A | 2.62× |
| 3B | 42 → 49 | WebLLM | 4.22× | 4.22× | 0.40× | 2.59× |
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

2026-12-23T06:03:00.578Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.3 [2.2–2.5] | 628.2 [623.5–632.8] | 630.5 [625.7–635.3] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 6.6 [4.1–9.1] | 967.7 [702.9–1232.5] | 974.3 [707.0–1241.6] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 107.6 [36.2–179.0] | 986.4 [617.4–1355.3] | 1094.0 [653.6–1534.4] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 16.0 [15.6–16.5] | 1889.2 [1822.4–1956.1] | 1905.3 [1838.0–1972.6] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.2 [10.0–10.8] | 10.3 [10.0–10.8] | 300.2 [293.1–306.4] | 1.00× | 63.7 [62.3–65.3] | 1.00× |
| 42 → 17 | wllama | N/A | 61.7 [58.7–73.3] | N/A | N/A | 147.3 [133.4–175.6] | 0.43× |
| 42 → 17 | WebLLM | 18.7 [17.8–20.6] | 18.7 [17.8–20.6] | 185.2 [138.6–223.3] | 0.62× | 105.8 [89.4–136.1] | 0.60× |
| 42 → 17 | Transformers.js | 39.1 [37.9–43.0] | 65.9 [63.2–81.7] | 75.5 [52.5–80.3] | 0.25× | 250.9 [237.4–348.0] | 0.25× |
| 225 → 17 | Soku | 47.5 [46.3–48.1] | 47.5 [46.3–48.1] | 188.6 [186.2–192.5] | 1.00× | 132.5 [129.6–133.6] | 1.00× |
| 225 → 17 | wllama | N/A | 99.8 [89.9–106.8] | N/A | N/A | 194.4 [167.9–209.5] | 0.68× |
| 225 → 17 | WebLLM | 38.1 [37.0–54.7] | 38.1 [37.0–54.7] | 147.6 [101.7–172.6] | 0.78× | 148.0 [129.7–196.5] | 0.90× |
| 225 → 17 | Transformers.js | 94.9 [92.5–117.9] | 123.8 [120.6–158.4] | 71.9 [32.6–78.9] | 0.38× | 318.0 [296.6–608.5] | 0.42× |
| 42 → 49 | Soku | 10.2 [10.0–10.7] | 10.2 [10.0–10.7] | 283.9 [278.4–287.9] | 1.00× | 179.3 [176.8–182.8] | 1.00× |
| 42 → 49 | wllama | N/A | 61.4 [55.9–72.0] | N/A | N/A | 331.8 [290.6–425.7] | 0.54× |
| 42 → 49 | WebLLM | 18.8 [17.5–20.5] | 18.8 [17.5–20.5] | 185.0 [138.0–216.5] | 0.65× | 282.8 [239.3–368.4] | 0.63× |
| 42 → 49 | Transformers.js | 38.3 [37.8–42.7] | 65.0 [62.6–80.5] | 75.2 [51.6–78.3] | 0.26× | 676.7 [651.0–973.3] | 0.26× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.0 [9.8–10.6] | 300.1 [293.1–306.5] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 52.6 [49.5–58.9] | 175.8 [146.0–200.2] | N/A | 171 | N/A | 18 |
| 42 → 17 | WebLLM | 18.6 [17.7–20.4] | 186.9 [140.7–224.5] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 47.0 [45.9–47.5] | 188.6 [186.2–192.5] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 89.5 [82.2–96.2] | 155.9 [145.1–201.2] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 38.0 [36.9–54.5] | 149.2 [102.7–173.5] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.0 [9.9–10.5] | 283.9 [278.4–287.9] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 52.8 [49.5–59.2] | 176.4 [131.3–202.2] | N/A | 491 | N/A | 49.5 |
| 42 → 49 | WebLLM | 18.7 [17.4–20.4] | 187.3 [140.4–217.7] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-23T06:03:55.466Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.6 [2.4–2.7] | 1421.4 [1360.9–1482.0] | 1424.0 [1363.6–1484.4] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 4.7 [4.0–5.4] | 1504.0 [1474.9–1533.0] | 1508.7 [1478.9–1538.4] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 51.3 [40.8–61.8] | 1768.0 [1391.9–2144.1] | 1819.3 [1432.7–2205.9] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 16.8 [16.5–17.1] | 2524.5 [2229.9–2819.1] | 2541.3 [2246.4–2836.3] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 37.0 [33.5–40.2] | 37.0 [33.5–40.2] | 111.6 [102.6–118.4] | 1.00× | 180.3 [168.6–196.2] | 1.00× |
| 42 → 17 | wllama | N/A | 159.4 [142.5–184.7] | N/A | N/A | 314.1 [273.4–348.3] | 0.57× |
| 42 → 17 | WebLLM | 48.9 [37.3–52.2] | 48.9 [37.3–52.2] | 105.6 [89.3–128.2] | 0.95× | 203.1 [162.2–230.5] | 0.89× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 154.6 [146.9–170.6] | 154.6 [146.9–170.6] | 88.0 [80.6–91.6] | 1.00× | 336.5 [321.6–369.2] | 1.00× |
| 225 → 17 | wllama | N/A | 298.2 [280.6–338.1] | N/A | N/A | 461.2 [418.4–523.0] | 0.73× |
| 225 → 17 | WebLLM | 126.5 [95.0–134.6] | 126.5 [95.0–134.6] | 67.7 [59.2–83.9] | 0.77× | 362.1 [285.6–403.5] | 0.93× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 36.4 [34.1–40.8] | 36.4 [34.1–40.8] | 109.8 [97.8–115.6] | 1.00× | 473.7 [449.4–531.6] | 1.00× |
| 42 → 49 | wllama | N/A | 159.6 [144.2–198.1] | N/A | N/A | 597.1 [559.8–739.0] | 0.79× |
| 42 → 49 | WebLLM | 48.5 [39.6–54.9] | 48.5 [39.6–54.9] | 104.5 [87.4–114.4] | 0.95× | 507.9 [459.3–604.2] | 0.93× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 36.8 [33.2–40.0] | 111.6 [102.6–118.4] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 139.3 [132.9–165.9] | 102.1 [82.5–114.4] | N/A | 205 | N/A | 18 |
| 42 → 17 | WebLLM | 48.8 [37.2–52.1] | 106.3 [90.0–129.3] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 154.1 [146.4–170.0] | 88.0 [80.6–91.6] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 286.9 [269.8–323.9] | 91.2 [80.9–108.6] | N/A | 205 | N/A | 17 |
| 225 → 17 | WebLLM | 126.3 [94.9–134.5] | 68.1 [59.5–84.4] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 36.2 [33.9–40.6] | 109.8 [97.8–115.6] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 147.2 [132.9–166.5] | 107.3 [86.1–113.3] | N/A | 588.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 48.4 [39.5–54.8] | 105.4 [88.1–115.3] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-23T06:05:24.973Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.1 [2.4–3.7] | 2614.3 [2329.8–2898.8] | 2617.4 [2332.2–2902.5] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.3 [3.2–3.3] | 2463.6 [2440.7–2486.4] | 2466.8 [2443.9–2489.7] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 36.9 [36.3–37.6] | 2359.4 [2269.6–2449.1] | 2396.3 [2305.9–2486.7] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 61.8 [54.4–83.5] | 61.8 [54.4–83.5] | 78.0 [60.2–84.4] | 1.00× | 267.2 [244.0–349.2] | 1.00× |
| 42 → 17 | wllama | N/A | 260.6 [246.5–298.8] | N/A | N/A | 462.3 [438.2–536.5] | 0.58× |
| 42 → 17 | WebLLM | 77.5 [63.5–94.2] | 77.5 [63.5–94.2] | 76.4 [66.0–89.9] | 0.98× | 291.6 [241.9–336.8] | 0.92× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 290.9 [245.3–367.4] | 290.9 [245.3–367.4] | 62.0 [53.3–68.4] | 1.00× | 549.7 [479.3–667.6] | 1.00× |
| 225 → 17 | wllama | N/A | 565.9 [554.8–611.6] | N/A | N/A | 777.3 [768.1–849.4] | 0.71× |
| 225 → 17 | WebLLM | 231.2 [178.7–296.2] | 231.2 [178.7–296.2] | 50.6 [40.3–64.3] | 0.82× | 552.3 [427.5–688.6] | 1.00× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 61.5 [54.0–83.7] | 61.5 [54.0–83.7] | 75.9 [60.7–82.8] | 1.00× | 695.1 [634.1–874.8] | 1.00× |
| 42 → 49 | wllama | N/A | 252.5 [235.3–267.5] | N/A | N/A | 869.6 [828.9–912.3] | 0.80× |
| 42 → 49 | WebLLM | 79.5 [63.3–101.2] | 79.5 [63.3–101.2] | 74.4 [61.2–87.1] | 0.98× | 731.3 [614.6–884.9] | 0.95× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 61.6 [54.2–83.1] | 78.0 [60.2–84.4] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 237.8 [226.1–270.5] | 74.5 [63.1–78.2] | N/A | 257 | N/A | 18 |
| 42 → 17 | WebLLM | 77.4 [63.4–94.1] | 76.8 [66.2–90.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 290.4 [244.7–366.6] | 62.0 [53.3–68.3] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 546.6 [530.3–586.1] | 69.3 [62.9–71.7] | N/A | 256.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 231.1 [178.6–296.1] | 50.8 [40.4–64.4] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 61.3 [53.8–83.4] | 75.9 [60.7–82.8] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 237.1 [222.0–243.9] | 76.3 [72.9–79.2] | N/A | 735 | N/A | 49 |
| 42 → 49 | WebLLM | 79.4 [63.2–101.0] | 74.8 [61.5–87.4] | 8 | 392 | 1 | 49 |
