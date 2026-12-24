# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-24T15-18-32.829Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `04f2d3b32294ad1a6089a06e96d9c3bd851e6ee1`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 277.2 [268.5–287.9] | 211.0 [200.9–218.6] | 74.1 [48.5–77.5] | N/A |
| 1.5B | 127.8 [124.8–132.5] | 127.3 [101.6–131.9] | N/A | N/A |
| 3B | 80.7 [76.5–85.0] | 85.0 [83.9–87.5] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.31×, 1.5B 1.00×, 3B 0.95×.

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
| 1.5B | 42 → 17 | Soku | 2.86× | 2.86× | 0.46× | 2.28× |
| 1.5B | 42 → 17 | wllama | N/A | 2.23× | N/A | 1.89× |
| 1.5B | 42 → 17 | WebLLM | 2.18× | 2.18× | 0.60× | 1.76× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.58× | 2.58× | 0.55× | 2.09× |
| 1.5B | 225 → 17 | wllama | N/A | 2.60× | N/A | 2.14× |
| 1.5B | 225 → 17 | WebLLM | 2.66× | 2.66× | 0.49× | 2.21× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.86× | 2.86× | 0.48× | 2.14× |
| 1.5B | 42 → 49 | wllama | N/A | 2.19× | N/A | 1.75× |
| 1.5B | 42 → 49 | WebLLM | 2.23× | 2.23× | 0.58× | 1.77× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 4.98× | 4.98× | 0.29× | 3.68× |
| 3B | 42 → 17 | wllama | N/A | 4.03× | N/A | 3.16× |
| 3B | 42 → 17 | WebLLM | 3.57× | 3.57× | 0.40× | 2.70× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 4.76× | 4.76× | 0.36× | 3.46× |
| 3B | 225 → 17 | wllama | N/A | 6.01× | N/A | 4.59× |
| 3B | 225 → 17 | WebLLM | 4.79× | 4.79× | 0.37× | 3.30× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 5.04× | 5.04× | 0.30× | 3.46× |
| 3B | 42 → 49 | wllama | N/A | 3.88× | N/A | 2.82× |
| 3B | 42 → 49 | WebLLM | 3.59× | 3.59× | 0.41× | 2.51× |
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

2026-12-24T15:16:22.456Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.7 [2.4–3.0] | 634.9 [596.2–673.6] | 637.6 [598.7–676.6] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 4.1 [3.3–5.0] | 693.9 [690.8–697.0] | 698.0 [694.0–702.1] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 43.3 [38.2–48.4] | 685.8 [657.2–714.4] | 729.1 [695.5–762.8] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 16.3 [15.6–16.9] | 1789.2 [1784.2–1794.2] | 1805.4 [1801.1–1809.8] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.5 [10.1–10.9] | 10.5 [10.1–10.9] | 277.2 [268.5–287.9] | 1.00× | 68.1 [65.7–70.5] | 1.00× |
| 42 → 17 | wllama | N/A | 59.3 [56.4–60.8] | N/A | N/A | 137.2 [133.8–180.5] | 0.50× |
| 42 → 17 | WebLLM | 17.9 [17.7–18.3] | 17.9 [17.7–18.3] | 211.0 [200.9–218.6] | 0.76× | 93.8 [91.1–98.0] | 0.73× |
| 42 → 17 | Transformers.js | 38.0 [37.5–47.4] | 65.6 [63.7–160.8] | 74.1 [48.5–77.5] | 0.27× | 254.0 [244.0–367.9] | 0.27× |
| 225 → 17 | Soku | 48.1 [47.2–48.7] | 48.1 [47.2–48.7] | 183.2 [179.8–191.9] | 1.00× | 135.4 [130.6–137.5] | 1.00× |
| 225 → 17 | wllama | N/A | 91.7 [88.6–101.5] | N/A | N/A | 168.9 [164.4–197.1] | 0.80× |
| 225 → 17 | WebLLM | 37.2 [37.0–37.5] | 37.2 [37.0–37.5] | 169.2 [156.4–171.6] | 0.92× | 131.9 [130.3–139.6] | 1.03× |
| 225 → 17 | Transformers.js | 91.3 [89.4–92.8] | 118.8 [116.6–120.5] | 75.0 [72.6–77.0] | 0.41× | 305.9 [299.4–312.1] | 0.44× |
| 42 → 49 | Soku | 10.4 [10.2–11.4] | 10.4 [10.2–11.4] | 266.1 [262.4–281.4] | 1.00× | 190.8 [180.8–194.4] | 1.00× |
| 42 → 49 | wllama | N/A | 59.8 [56.8–60.1] | N/A | N/A | 296.0 [291.1–302.4] | 0.64× |
| 42 → 49 | WebLLM | 17.9 [17.7–18.1] | 17.9 [17.7–18.1] | 204.5 [197.8–212.3] | 0.77× | 252.7 [243.8–260.7] | 0.76× |
| 42 → 49 | Transformers.js | 37.7 [37.0–38.5] | 64.0 [61.3–65.7] | 74.6 [73.3–76.3] | 0.28× | 681.9 [666.7–692.0] | 0.28× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.3 [9.9–10.7] | 277.2 [268.5–287.9] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 50.0 [49.5–50.9] | 191.9 [126.0–194.3] | N/A | 171 | N/A | 18 |
| 42 → 17 | WebLLM | 17.8 [17.6–18.2] | 212.7 [203.7–219.7] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 47.6 [46.7–48.2] | 183.2 [179.8–191.9] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 82.5 [82.2–94.0] | 195.2 [145.5–199.9] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 37.2 [37.0–37.4] | 169.7 [158.3–172.3] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.2 [10.0–11.2] | 266.1 [262.4–281.4] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 50.1 [49.8–51.0] | 198.0 [193.6–200.7] | N/A | 492 | N/A | 50 |
| 42 → 49 | WebLLM | 17.8 [17.6–18.0] | 206.8 [200.7–213.7] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-24T15:17:11.286Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.6 [2.5–2.6] | 1381.4 [1346.2–1416.7] | 1384.0 [1348.8–1419.2] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.6 [3.2–4.0] | 1418.1 [1294.6–1541.7] | 1421.7 [1297.8–1545.7] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 39.6 [37.4–41.8] | 1361.3 [1311.3–1411.3] | 1400.9 [1353.1–1448.6] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 19.5 [19.2–19.8] | 2576.4 [2430.2–2722.7] | 2595.9 [2450.0–2741.9] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 30.1 [29.8–30.8] | 30.1 [29.8–30.8] | 127.8 [124.8–132.5] | 1.00× | 155.4 [150.6–159.1] | 1.00× |
| 42 → 17 | wllama | N/A | 132.0 [129.8–147.6] | N/A | N/A | 259.4 [246.2–275.2] | 0.60× |
| 42 → 17 | WebLLM | 39.1 [37.2–43.3] | 39.1 [37.2–43.3] | 127.3 [101.6–131.9] | 1.00× | 164.8 [158.6–198.7] | 0.94× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 124.3 [123.1–125.4] | 124.3 [123.1–125.4] | 100.7 [98.1–102.7] | 1.00× | 283.0 [279.5–288.3] | 1.00× |
| 225 → 17 | wllama | N/A | 238.0 [228.1–272.6] | N/A | N/A | 361.4 [343.3–410.2] | 0.78× |
| 225 → 17 | WebLLM | 99.1 [92.1–112.2] | 99.1 [92.1–112.2] | 83.7 [74.8–90.4] | 0.83× | 291.0 [269.2–325.6] | 0.97× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 29.8 [29.3–30.5] | 29.8 [29.3–30.5] | 126.7 [120.4–129.6] | 1.00× | 408.5 [399.6–428.4] | 1.00× |
| 42 → 49 | wllama | N/A | 131.1 [123.3–147.2] | N/A | N/A | 517.7 [509.6–541.3] | 0.79× |
| 42 → 49 | WebLLM | 39.7 [36.7–44.5] | 39.7 [36.7–44.5] | 117.9 [105.6–128.3] | 0.93× | 447.0 [411.0–499.1] | 0.91× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 29.8 [29.5–30.6] | 127.8 [124.8–132.4] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 116.8 [114.6–129.4] | 120.6 [113.4–128.7] | N/A | 206 | N/A | 18 |
| 42 → 17 | WebLLM | 39.0 [37.1–43.2] | 128.2 [102.5–132.6] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 123.7 [122.5–124.8] | 100.7 [98.1–102.7] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 226.1 [218.4–256.0] | 120.3 [99.3–129.7] | N/A | 205.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 99.0 [92.0–112.1] | 84.1 [75.3–90.6] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 29.6 [29.1–30.2] | 126.7 [120.4–129.6] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 117.1 [114.7–130.6] | 120.7 [117.4–123.8] | N/A | 588 | N/A | 49 |
| 42 → 49 | WebLLM | 39.6 [36.6–44.4] | 118.7 [106.7–129.0] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-24T15:18:32.829Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.8 [2.8–2.9] | 2451.3 [2428.2–2474.5] | 2454.2 [2430.9–2477.4] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 5.2 [3.1–7.2] | 3806.1 [2340.2–5272.0] | 3811.2 [2343.3–5279.2] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 37.3 [36.7–37.9] | 2361.1 [2336.8–2385.4] | 2398.4 [2374.7–2422.1] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 52.4 [51.9–55.3] | 52.4 [51.9–55.3] | 80.7 [76.5–85.0] | 1.00× | 250.7 [240.2–264.6] | 1.00× |
| 42 → 17 | wllama | N/A | 238.5 [219.2–270.0] | N/A | N/A | 433.0 [397.0–494.4] | 0.58× |
| 42 → 17 | WebLLM | 64.0 [63.7–66.9] | 64.0 [63.7–66.9] | 85.0 [83.9–87.5] | 1.05× | 253.0 [246.7–255.1] | 0.99× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 229.1 [227.6–237.0] | 229.1 [227.6–237.0] | 66.7 [63.1–69.3] | 1.00× | 469.0 [458.4–490.4] | 1.00× |
| 225 → 17 | wllama | N/A | 551.0 [470.9–597.1] | N/A | N/A | 775.2 [661.0–827.1] | 0.61× |
| 225 → 17 | WebLLM | 178.5 [177.6–185.3] | 178.5 [177.6–185.3] | 62.5 [57.3–63.8] | 0.94× | 434.7 [428.5–464.4] | 1.08× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 52.4 [51.5–55.6] | 52.4 [51.5–55.6] | 78.9 [75.0–83.2] | 1.00× | 661.2 [629.1–695.8] | 1.00× |
| 42 → 49 | wllama | N/A | 232.2 [219.7–272.1] | N/A | N/A | 834.8 [780.1–939.6] | 0.79× |
| 42 → 49 | WebLLM | 64.1 [63.8–65.4] | 64.1 [63.8–65.4] | 84.2 [81.6–86.0] | 1.07× | 634.4 [621.6–653.8] | 1.04× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 52.1 [51.7–55.0] | 80.7 [76.5–85.0] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 215.7 [206.0–240.7] | 78.4 [66.8–84.2] | N/A | 256 | N/A | 18 |
| 42 → 17 | WebLLM | 63.9 [63.6–66.8] | 85.3 [84.3–88.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 228.5 [227.1–236.2] | 66.7 [63.1–69.3] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 531.9 [456.1–579.2] | 68.6 [64.9–78.8] | N/A | 256 | N/A | 17 |
| 225 → 17 | WebLLM | 178.4 [177.5–185.2] | 62.7 [57.5–64.0] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 52.1 [51.3–55.3] | 78.9 [75.0–83.2] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 215.9 [206.4–242.7] | 77.7 [70.4–83.7] | N/A | 735.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 64.0 [63.7–65.4] | 84.5 [82.2–86.4] | 8 | 392 | 1 | 49 |
