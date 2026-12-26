# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-26T09-18-05.853Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `f3e0b824cd5acbef221cfb466763c3b167006315`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 279.9 [275.6–299.7] | 213.2 [201.0–217.3] | 75.1 [74.1–77.2] | N/A |
| 1.5B | 159.8 [157.9–166.2] | 132.9 [127.3–138.0] | N/A | N/A |
| 3B | 99.4 [97.9–103.7] | 87.8 [86.4–88.7] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.31×, 1.5B 1.20×, 3B 1.13×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.72×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 2.71× | 2.71× | 0.57× | 1.90× |
| 1.5B | 42 → 17 | wllama | N/A | 2.22× | N/A | 1.87× |
| 1.5B | 42 → 17 | WebLLM | 2.11× | 2.11× | 0.62× | 1.70× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.57× | 2.57× | 0.65× | 1.90× |
| 1.5B | 225 → 17 | wllama | N/A | 2.48× | N/A | 2.08× |
| 1.5B | 225 → 17 | WebLLM | 2.47× | 2.47× | 0.53× | 2.04× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.70× | 2.70× | 0.59× | 1.76× |
| 1.5B | 42 → 49 | wllama | N/A | 2.22× | N/A | 1.74× |
| 1.5B | 42 → 49 | WebLLM | 2.11× | 2.11× | 0.60× | 1.70× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 3.77× | 3.77× | 0.36× | 2.96× |
| 3B | 42 → 17 | wllama | N/A | 3.84× | N/A | 3.04× |
| 3B | 42 → 17 | WebLLM | 3.60× | 3.60× | 0.41× | 2.65× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 3.78× | 3.78× | 0.42× | 2.86× |
| 3B | 225 → 17 | wllama | N/A | 4.91× | N/A | 3.78× |
| 3B | 225 → 17 | WebLLM | 4.79× | 4.79× | 0.37× | 3.29× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 3.78× | 3.78× | 0.37× | 2.79× |
| 3B | 42 → 49 | wllama | N/A | 3.98× | N/A | 2.76× |
| 3B | 42 → 49 | WebLLM | 3.62× | 3.62× | 0.40× | 2.59× |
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

2026-12-26T09:16:01.510Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.9 [2.8–3.0] | 638.2 [624.8–651.6] | 641.1 [627.8–654.3] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.8 [3.2–4.4] | 700.8 [694.1–707.6] | 704.7 [698.5–710.8] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 38.0 [37.9–38.2] | 682.9 [661.1–704.6] | 720.9 [699.3–742.5] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 15.3 [15.3–15.3] | 1833.3 [1780.7–1885.9] | 1848.6 [1796.0–1901.2] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.4 [10.1–10.5] | 10.4 [10.1–10.5] | 279.9 [275.6–299.7] | 1.00× | 67.6 [63.6–68.5] | 1.00× |
| 42 → 17 | wllama | N/A | 59.1 [55.9–60.5] | N/A | N/A | 134.7 [130.0–169.6] | 0.50× |
| 42 → 17 | WebLLM | 17.8 [17.5–18.3] | 17.8 [17.5–18.3] | 213.2 [201.0–217.3] | 0.76× | 92.9 [91.5–97.2] | 0.73× |
| 42 → 17 | Transformers.js | 37.9 [37.3–38.3] | 64.7 [63.8–66.6] | 75.1 [74.1–77.2] | 0.27× | 250.7 [245.0–254.5] | 0.27× |
| 225 → 17 | Soku | 48.0 [47.3–48.7] | 48.0 [47.3–48.7] | 184.9 [181.9–192.2] | 1.00× | 135.0 [131.2–135.3] | 1.00× |
| 225 → 17 | wllama | N/A | 92.2 [88.5–96.6] | N/A | N/A | 169.0 [161.7–171.8] | 0.80× |
| 225 → 17 | WebLLM | 37.2 [37.1–37.5] | 37.2 [37.1–37.5] | 169.6 [164.2–172.9] | 0.92× | 131.5 [129.8–134.6] | 1.03× |
| 225 → 17 | Transformers.js | 91.3 [89.9–92.3] | 119.0 [116.6–128.6] | 74.6 [44.8–76.2] | 0.40× | 306.1 [299.9–448.4] | 0.44× |
| 42 → 49 | Soku | 10.4 [10.2–10.5] | 10.4 [10.2–10.5] | 265.5 [264.7–274.6] | 1.00× | 191.2 [185.0–191.8] | 1.00× |
| 42 → 49 | wllama | N/A | 57.8 [55.7–60.1] | N/A | N/A | 293.2 [288.1–297.4] | 0.65× |
| 42 → 49 | WebLLM | 17.7 [17.6–17.8] | 17.7 [17.6–17.8] | 212.1 [209.5–216.1] | 0.80× | 244.0 [239.8–246.8] | 0.78× |
| 42 → 49 | Transformers.js | 37.4 [37.1–37.9] | 63.9 [62.6–64.7] | 75.8 [74.3–77.5] | 0.29× | 671.0 [657.0–683.6] | 0.28× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.3 [9.9–10.4] | 279.9 [275.6–299.7] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 50.0 [49.4–50.7] | 196.1 [137.0–201.0] | N/A | 171.5 | N/A | 18 |
| 42 → 17 | WebLLM | 17.7 [17.4–18.2] | 214.1 [201.8–218.3] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 47.6 [46.8–48.2] | 184.9 [181.9–192.2] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 82.7 [82.0–85.9] | 196.2 [190.9–204.5] | N/A | 171.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 37.2 [37.0–37.4] | 170.1 [164.9–173.5] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.3 [10.1–10.4] | 265.5 [264.7–274.6] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 50.1 [49.7–50.5] | 200.1 [194.8–202.0] | N/A | 490.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 17.7 [17.5–17.8] | 213.1 [210.6–217.6] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-26T09:16:48.986Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.6 [2.6–2.6] | 1371.3 [1371.0–1371.6] | 1373.9 [1373.6–1374.1] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.5 [3.2–3.8] | 1271.1 [1259.0–1283.3] | 1274.6 [1262.8–1286.5] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 37.5 [36.1–39.0] | 1282.7 [1201.2–1364.2] | 1320.2 [1237.3–1403.1] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 15.7 [15.2–16.2] | 2337.2 [2322.8–2351.6] | 2352.9 [2338.0–2367.8] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.2 [27.8–28.4] | 28.2 [27.8–28.4] | 159.8 [157.9–166.2] | 1.00× | 128.3 [124.0–129.6] | 1.00× |
| 42 → 17 | wllama | N/A | 131.5 [129.9–145.1] | N/A | N/A | 252.0 [250.1–263.3] | 0.51× |
| 42 → 17 | WebLLM | 37.6 [37.1–37.9] | 37.6 [37.1–37.9] | 132.9 [127.3–138.0] | 0.83× | 158.0 [153.3–163.3] | 0.81× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 123.3 [122.0–123.5] | 123.3 [122.0–123.5] | 120.3 [119.5–121.5] | 1.00× | 256.1 [253.7–257.4] | 1.00× |
| 225 → 17 | wllama | N/A | 228.3 [227.3–234.3] | N/A | N/A | 351.6 [346.6–370.9] | 0.73× |
| 225 → 17 | WebLLM | 91.9 [91.6–92.5] | 91.9 [91.6–92.5] | 90.3 [87.7–91.9] | 0.75× | 268.9 [266.2–274.3] | 0.95× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 28.2 [27.9–29.0] | 28.2 [27.9–29.0] | 155.4 [154.2–158.9] | 1.00× | 337.1 [329.9–339.5] | 1.00× |
| 42 → 49 | wllama | N/A | 128.1 [124.4–131.8] | N/A | N/A | 509.6 [499.6–528.2] | 0.66× |
| 42 → 49 | WebLLM | 37.4 [36.9–38.4] | 37.4 [36.9–38.4] | 127.0 [120.1–130.3] | 0.82× | 415.5 [406.0–436.7] | 0.81× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.0 [27.5–28.2] | 159.8 [157.9–166.2] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 115.5 [114.8–128.4] | 124.3 [122.0–125.7] | N/A | 205 | N/A | 18 |
| 42 → 17 | WebLLM | 37.5 [37.0–37.8] | 133.4 [127.9–138.3] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 122.8 [121.5–123.1] | 120.3 [119.5–121.5] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 218.1 [217.6–218.5] | 123.8 [110.3–127.6] | N/A | 205 | N/A | 17 |
| 225 → 17 | WebLLM | 91.8 [91.5–92.4] | 90.6 [88.0–92.1] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 28.0 [27.7–28.7] | 155.4 [154.2–158.9] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 115.6 [115.1–115.8] | 123.6 [117.4–127.7] | N/A | 589 | N/A | 49.5 |
| 42 → 49 | WebLLM | 37.3 [36.9–38.3] | 127.4 [120.6–130.7] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-26T09:18:05.853Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.7 [2.6–2.7] | 2375.3 [2321.1–2429.4] | 2377.9 [2323.7–2432.1] | 2,038,274,312 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.2 [3.1–3.3] | 2445.1 [2444.5–2445.7] | 2448.3 [2447.8–2448.8] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 37.9 [37.4–38.4] | 2341.6 [2327.2–2356.0] | 2379.5 [2365.6–2393.4] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 39.3 [39.0–39.8] | 39.3 [39.0–39.9] | 99.4 [97.9–103.7] | 1.00× | 200.4 [193.5–203.2] | 1.00× |
| 42 → 17 | wllama | N/A | 226.9 [218.4–229.9] | N/A | N/A | 409.2 [398.7–422.2] | 0.49× |
| 42 → 17 | WebLLM | 64.0 [63.5–64.6] | 64.0 [63.5–64.6] | 87.8 [86.4–88.7] | 0.88× | 246.3 [244.0–249.5] | 0.81× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 181.7 [180.5–182.2] | 181.7 [180.5–182.2] | 78.1 [77.9–78.8] | 1.00× | 386.3 [384.8–387.1] | 1.00× |
| 225 → 17 | wllama | N/A | 452.6 [448.0–460.4] | N/A | N/A | 638.3 [629.7–653.4] | 0.61× |
| 225 → 17 | WebLLM | 178.2 [177.7–179.0] | 178.2 [177.7–179.0] | 62.7 [62.3–63.1] | 0.80× | 433.2 [431.8–435.3] | 0.89× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 39.4 [38.6–39.7] | 39.4 [38.6–39.7] | 97.3 [96.7–99.0] | 1.00× | 533.0 [523.7–535.6] | 1.00× |
| 42 → 49 | wllama | N/A | 229.9 [221.5–231.6] | N/A | N/A | 810.5 [795.3–817.9] | 0.66× |
| 42 → 49 | WebLLM | 64.1 [64.1–64.3] | 64.1 [64.1–64.3] | 84.5 [84.2–85.3] | 0.87× | 632.1 [627.0–633.9] | 0.84× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 39.0 [38.8–39.6] | 99.4 [97.9–103.7] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 206.5 [204.9–208.0] | 82.2 [77.4–83.6] | N/A | 256 | N/A | 18 |
| 42 → 17 | WebLLM | 63.9 [63.5–64.5] | 88.0 [86.5–89.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 181.1 [179.9–181.7] | 78.1 [77.9–78.8] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 436.7 [434.0–445.5] | 81.0 [77.5–83.2] | N/A | 256 | N/A | 17 |
| 225 → 17 | WebLLM | 178.1 [177.6–178.9] | 62.8 [62.4–63.3] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 39.2 [38.4–39.5] | 97.3 [96.7–99.0] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 207.1 [205.4–208.4] | 81.0 [79.7–82.7] | N/A | 737 | N/A | 50 |
| 42 → 49 | WebLLM | 64.0 [64.0–64.2] | 84.8 [84.5–85.5] | 8 | 392 | 1 | 49 |
