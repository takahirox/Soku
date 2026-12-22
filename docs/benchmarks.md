# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-22T06-21-31.200Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `6d7f09d175130279e44f5d1e8e58700422656869`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 291.2 [284.4–300.7] | 213.2 [200.6–221.1] | 77.9 [48.1–78.4] | N/A |
| 1.5B | 120.6 [107.4–131.7] | 122.5 [107.4–136.3] | N/A | N/A |
| 3B | 75.3 [64.3–80.9] | 84.8 [77.4–88.2] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.37×, 1.5B 0.98×, 3B 0.89×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.74×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 3.22× | 3.22× | 0.41× | 2.64× |
| 1.5B | 42 → 17 | wllama | N/A | 2.63× | N/A | 2.08× |
| 1.5B | 42 → 17 | WebLLM | 2.41× | 2.41× | 0.57× | 1.87× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 3.19× | 3.19× | 0.52× | 2.67× |
| 1.5B | 225 → 17 | wllama | N/A | 3.13× | N/A | 2.61× |
| 1.5B | 225 → 17 | WebLLM | 2.85× | 2.85× | 0.46× | 2.37× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 3.30× | 3.30× | 0.43× | 2.45× |
| 1.5B | 42 → 49 | wllama | N/A | 2.68× | N/A | 1.92× |
| 1.5B | 42 → 49 | WebLLM | 2.53× | 2.53× | 0.56× | 1.83× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 6.80× | 6.80× | 0.26× | 4.71× |
| 3B | 42 → 17 | wllama | N/A | 4.37× | N/A | 3.37× |
| 3B | 42 → 17 | WebLLM | 3.84× | 3.84× | 0.40× | 2.77× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 7.12× | 7.12× | 0.33× | 5.49× |
| 3B | 225 → 17 | wllama | N/A | 6.70× | N/A | 4.98× |
| 3B | 225 → 17 | WebLLM | 5.27× | 5.27× | 0.33× | 3.63× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 6.67× | 6.67× | 0.28× | 3.98× |
| 3B | 42 → 49 | wllama | N/A | 4.53× | N/A | 2.98× |
| 3B | 42 → 49 | WebLLM | 3.89× | 3.89× | 0.38× | 2.75× |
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

2026-12-22T06:19:14.061Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.5 [2.2–2.8] | 666.0 [635.1–696.9] | 668.5 [637.3–699.7] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.5 [3.1–3.8] | 682.6 [667.0–698.3] | 686.1 [670.8–701.4] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 35.9 [35.2–36.5] | 662.0 [639.4–684.6] | 697.9 [675.9–719.8] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 16.8 [16.1–17.5] | 1951.1 [1926.1–1976.1] | 1967.9 [1943.6–1992.2] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 23.3 [21.9–23.9] | 23.3 [21.9–23.9] | 291.2 [284.4–300.7] | 1.00× | 78.6 [75.1–79.2] | 1.00× |
| 42 → 17 | wllama | N/A | 63.1 [56.1–68.8] | N/A | N/A | 147.0 [131.5–151.9] | 0.54× |
| 42 → 17 | WebLLM | 17.8 [17.5–18.3] | 17.8 [17.5–18.3] | 213.2 [200.6–221.1] | 0.73× | 92.9 [90.2–97.6] | 0.85× |
| 42 → 17 | Transformers.js | 38.4 [37.4–38.9] | 64.2 [63.4–72.9] | 77.9 [48.1–78.4] | 0.27× | 244.0 [241.8–371.2] | 0.32× |
| 225 → 17 | Soku | 122.3 [117.1–128.0] | 122.3 [117.1–128.0] | 181.6 [176.1–188.3] | 1.00× | 210.0 [202.1–218.5] | 1.00× |
| 225 → 17 | wllama | N/A | 98.0 [89.3–109.9] | N/A | N/A | 178.2 [164.9–208.3] | 1.18× |
| 225 → 17 | WebLLM | 37.1 [36.9–37.6] | 37.1 [36.9–37.6] | 171.6 [165.4–174.4] | 0.94× | 130.6 [128.8–134.1] | 1.61× |
| 225 → 17 | Transformers.js | 93.3 [91.1–99.0] | 120.5 [118.3–144.4] | 76.2 [48.5–77.8] | 0.42× | 303.1 [298.0–429.2] | 0.69× |
| 42 → 49 | Soku | 23.3 [22.1–24.5] | 23.3 [22.1–24.5] | 274.2 [270.1–281.5] | 1.00× | 197.9 [192.8–202.1] | 1.00× |
| 42 → 49 | wllama | N/A | 61.3 [55.6–69.2] | N/A | N/A | 316.9 [288.5–330.0] | 0.62× |
| 42 → 49 | WebLLM | 17.6 [17.5–17.7] | 17.6 [17.5–17.7] | 212.3 [209.6–217.5] | 0.77× | 243.6 [238.2–246.7] | 0.81× |
| 42 → 49 | Transformers.js | 38.0 [37.1–39.0] | 64.0 [62.9–65.3] | 77.8 [76.4–81.0] | 0.28× | 654.7 [632.0–666.9] | 0.30× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 23.0 [21.7–23.7] | 291.1 [284.4–300.7] | 2 | 18 | 1 | 17 |
| 42 → 17 | wllama | 53.9 [49.7–59.3] | 186.8 [168.6–203.9] | N/A | 172 | N/A | 18 |
| 42 → 17 | WebLLM | 17.7 [17.5–18.2] | 215.1 [203.1–222.7] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 121.8 [116.6–127.5] | 181.6 [176.0–188.3] | 8 | 24 | 1 | 17 |
| 225 → 17 | wllama | 89.1 [82.2–102.0] | 189.5 [144.6–203.9] | N/A | 171.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 37.0 [36.8–37.5] | 172.8 [166.8–175.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 23.1 [21.9–24.3] | 274.2 [270.1–281.4] | 2 | 50 | 1 | 49 |
| 42 → 49 | wllama | 54.0 [49.5–59.6] | 186.0 [180.0–203.3] | N/A | 490.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 17.5 [17.4–17.6] | 214.7 [212.2–219.0] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-22T06:20:03.239Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.6 [2.6–2.7] | 1412.0 [1393.9–1430.1] | 1414.6 [1396.6–1432.7] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.4 [3.2–3.6] | 1374.2 [1320.3–1428.0] | 1377.6 [1323.5–1431.6] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 39.3 [37.9–40.8] | 1338.2 [1267.0–1409.3] | 1377.5 [1304.9–1450.1] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 16.4 [15.2–17.5] | 2528.9 [2518.9–2538.9] | 2545.2 [2536.4–2554.1] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 75.0 [67.4–89.8] | 75.0 [67.4–89.8] | 120.6 [107.4–131.7] | 1.00× | 207.7 [188.9–238.8] | 1.00× |
| 42 → 17 | wllama | N/A | 166.2 [150.5–191.3] | N/A | N/A | 305.9 [282.2–346.9] | 0.68× |
| 42 → 17 | WebLLM | 42.9 [37.1–51.3] | 42.9 [37.1–51.3] | 122.5 [107.4–136.3] | 1.02× | 174.0 [154.8–200.3] | 1.19× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 390.4 [345.7–450.9] | 390.4 [345.7–450.9] | 94.8 [85.5–101.0] | 1.00× | 561.3 [505.1–638.1] | 1.00× |
| 225 → 17 | wllama | N/A | 306.2 [283.0–345.7] | N/A | N/A | 464.2 [435.3–518.6] | 1.21× |
| 225 → 17 | WebLLM | 105.8 [93.5–131.7] | 105.8 [93.5–131.7] | 78.7 [67.6–89.7] | 0.83× | 309.4 [272.0–368.4] | 1.81× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 76.9 [67.9–87.9] | 76.9 [67.9–87.9] | 117.9 [110.4–128.2] | 1.00× | 485.1 [442.5–522.7] | 1.00× |
| 42 → 49 | wllama | N/A | 164.3 [146.2–196.0] | N/A | N/A | 609.0 [552.0–705.4] | 0.80× |
| 42 → 49 | WebLLM | 44.6 [37.3–51.1] | 44.6 [37.3–51.1] | 118.7 [101.7–129.5] | 1.01× | 446.2 [408.1–523.1] | 1.09× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 74.8 [67.2–89.6] | 120.6 [107.4–131.7] | 2 | 18 | 1 | 17 |
| 42 → 17 | wllama | 149.1 [135.3–172.4] | 107.0 [96.1–113.6] | N/A | 205.5 | N/A | 18 |
| 42 → 17 | WebLLM | 42.8 [37.0–51.2] | 123.2 [107.9–137.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 389.9 [345.2–450.4] | 94.8 [85.4–101.0] | 8 | 24 | 1 | 17 |
| 225 → 17 | wllama | 291.9 [272.1–327.6] | 95.0 [86.9–106.4] | N/A | 206 | N/A | 18 |
| 225 → 17 | WebLLM | 105.7 [93.4–131.6] | 79.0 [67.9–90.0] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 76.7 [67.7–87.7] | 117.9 [110.4–128.2] | 2 | 50 | 1 | 49 |
| 42 → 49 | wllama | 148.9 [136.5–177.1] | 105.2 [92.2–115.7] | N/A | 589.5 | N/A | 50 |
| 42 → 49 | WebLLM | 44.5 [37.2–51.0] | 119.5 [102.4–130.4] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-22T06:21:31.200Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.2 [2.0–2.5] | 2460.7 [2420.3–2501.2] | 2463.0 [2422.2–2503.7] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.1 [3.1–3.1] | 2420.7 [2400.1–2441.3] | 2423.8 [2403.3–2444.4] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 38.3 [38.1–38.6] | 2414.1 [2293.6–2534.6] | 2452.5 [2332.2–2572.7] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 158.2 [145.8–203.9] | 158.2 [145.8–203.9] | 75.3 [64.3–80.9] | 1.00× | 370.7 [347.3–449.0] | 1.00× |
| 42 → 17 | wllama | N/A | 276.1 [228.1–305.3] | N/A | N/A | 495.8 [405.5–537.7] | 0.75× |
| 42 → 17 | WebLLM | 68.3 [63.8–78.4] | 68.3 [63.9–78.4] | 84.8 [77.4–88.2] | 1.13× | 257.2 [245.4–285.1] | 1.44× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 871.1 [745.3–1091.9] | 871.1 [745.3–1091.9] | 59.6 [51.0–65.1] | 1.00× | 1152.6 [1002.4–1405.6] | 1.00× |
| 225 → 17 | wllama | N/A | 656.1 [463.6–796.0] | N/A | N/A | 888.1 [649.5–1132.6] | 1.30× |
| 225 → 17 | WebLLM | 195.4 [182.1–229.2] | 195.4 [182.1–229.2] | 57.4 [52.4–61.9] | 0.96× | 474.1 [440.5–532.5] | 2.43× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 155.3 [147.1–216.9] | 155.3 [147.1–216.9] | 75.8 [62.8–78.0] | 1.00× | 787.7 [765.3–981.1] | 1.00× |
| 42 → 49 | wllama | N/A | 277.5 [218.6–366.4] | N/A | N/A | 944.9 [788.5–1195.7] | 0.83× |
| 42 → 49 | WebLLM | 68.4 [63.8–79.1] | 68.4 [63.8–79.1] | 79.9 [72.9–85.1] | 1.05× | 669.5 [627.8–737.8] | 1.18× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 158.0 [145.6–203.6] | 75.3 [64.3–80.9] | 2 | 18 | 1 | 17 |
| 42 → 17 | wllama | 255.5 [206.3–288.7] | 69.6 [62.2–84.3] | N/A | 256 | N/A | 18 |
| 42 → 17 | WebLLM | 68.2 [63.7–78.3] | 85.0 [77.7–88.4] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 870.5 [744.7–1091.0] | 59.6 [51.0–65.1] | 8 | 24 | 1 | 17 |
| 225 → 17 | wllama | 638.2 [449.5–767.8] | 64.3 [44.2–80.7] | N/A | 256 | N/A | 17 |
| 225 → 17 | WebLLM | 195.3 [182.0–229.1] | 57.6 [52.5–62.0] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 155.1 [146.9–216.5] | 75.8 [62.8–78.0] | 2 | 50 | 1 | 49 |
| 42 → 49 | wllama | 258.0 [205.4–330.5] | 69.5 [56.6–83.1] | N/A | 736 | N/A | 49.5 |
| 42 → 49 | WebLLM | 68.3 [63.8–79.1] | 80.1 [73.3–85.4] | 8 | 392 | 1 | 49 |
