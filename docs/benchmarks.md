# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-23T09-28-32.073Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `9f2bf8b4290441e553e03e3b6907d3c60e32dbdf`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 281.2 [273.6–302.7] | 207.8 [188.8–213.0] | 73.5 [43.1–76.0] | N/A |
| 1.5B | 120.7 [102.2–132.8] | 124.1 [92.3–132.0] | N/A | N/A |
| 3B | 72.9 [61.8–82.5] | 71.2 [57.0–84.2] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.35×, 1.5B 0.97×, 3B 1.02×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.82×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 3.03× | 3.03× | 0.43× | 2.46× |
| 1.5B | 42 → 17 | wllama | N/A | 2.30× | N/A | 1.94× |
| 1.5B | 42 → 17 | WebLLM | 2.16× | 2.16× | 0.60× | 1.79× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.89× | 2.89× | 0.53× | 2.26× |
| 1.5B | 225 → 17 | wllama | N/A | 2.80× | N/A | 2.31× |
| 1.5B | 225 → 17 | WebLLM | 2.59× | 2.59× | 0.51× | 2.13× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 3.02× | 3.02× | 0.44× | 2.35× |
| 1.5B | 42 → 49 | wllama | N/A | 2.27× | N/A | 1.74× |
| 1.5B | 42 → 49 | WebLLM | 2.25× | 2.25× | 0.58× | 1.75× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 5.96× | 5.96× | 0.26× | 4.23× |
| 3B | 42 → 17 | wllama | N/A | 4.06× | N/A | 3.22× |
| 3B | 42 → 17 | WebLLM | 4.77× | 4.77× | 0.34× | 3.27× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 5.90× | 5.90× | 0.32× | 4.12× |
| 3B | 225 → 17 | wllama | N/A | 5.71× | N/A | 4.29× |
| 3B | 225 → 17 | WebLLM | 7.36× | 7.36× | 0.28× | 4.62× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 6.17× | 6.17× | 0.26× | 3.96× |
| 3B | 42 → 49 | wllama | N/A | 4.01× | N/A | 2.80× |
| 3B | 42 → 49 | WebLLM | 5.00× | 5.00× | 0.33× | 3.20× |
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

2026-12-23T09:26:13.135Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.9 [2.7–3.0] | 749.5 [709.9–789.2] | 752.4 [712.6–792.2] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.9 [3.7–4.2] | 846.6 [795.0–898.2] | 850.5 [798.6–902.4] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 39.0 [38.2–39.8] | 733.9 [699.5–768.2] | 772.9 [737.8–808.0] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 15.8 [15.7–15.9] | 2049.7 [1899.2–2200.2] | 2065.5 [1914.9–2216.1] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 11.1 [10.4–11.4] | 11.1 [10.4–11.4] | 281.2 [273.6–302.7] | 1.00× | 67.7 [63.5–69.7] | 1.00× |
| 42 → 17 | wllama | N/A | 63.9 [60.1–67.3] | N/A | N/A | 142.9 [137.1–162.3] | 0.47× |
| 42 → 17 | WebLLM | 17.9 [17.6–18.3] | 17.9 [17.6–18.4] | 207.8 [188.8–213.0] | 0.74× | 95.0 [92.7–103.0] | 0.71× |
| 42 → 17 | Transformers.js | 38.1 [37.6–38.8] | 66.3 [63.9–75.6] | 73.5 [43.1–76.0] | 0.26× | 256.2 [248.2–409.4] | 0.26× |
| 225 → 17 | Soku | 49.0 [48.1–51.1] | 49.0 [48.1–51.1] | 180.1 [175.7–186.1] | 1.00× | 138.1 [134.3–142.2] | 1.00× |
| 225 → 17 | wllama | N/A | 99.0 [93.6–109.9] | N/A | N/A | 183.1 [171.2–208.8] | 0.75× |
| 225 → 17 | WebLLM | 37.4 [37.0–38.5] | 37.4 [37.0–38.5] | 159.5 [145.4–167.5] | 0.89× | 137.7 [132.7–148.6] | 1.00× |
| 225 → 17 | Transformers.js | 92.8 [91.4–94.2] | 119.9 [118.5–122.9] | 74.1 [73.2–77.2] | 0.41× | 308.7 [300.9–311.8] | 0.45× |
| 42 → 49 | Soku | 11.0 [10.3–11.5] | 11.0 [10.3–11.5] | 269.2 [256.0–284.1] | 1.00× | 189.4 [179.4–199.0] | 1.00× |
| 42 → 49 | wllama | N/A | 62.0 [57.3–65.8] | N/A | N/A | 310.1 [305.1–316.7] | 0.61× |
| 42 → 49 | WebLLM | 18.0 [17.7–18.5] | 18.0 [17.7–18.5] | 203.3 [178.5–213.4] | 0.76× | 254.1 [242.7–287.2] | 0.75× |
| 42 → 49 | Transformers.js | 38.1 [37.2–38.6] | 65.3 [63.4–66.6] | 74.2 [72.0–75.6] | 0.28× | 685.1 [673.1–705.2] | 0.28× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.9 [10.2–11.1] | 281.2 [273.6–302.8] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 54.4 [50.8–57.2] | 187.3 [154.0–193.6] | N/A | 171.5 | N/A | 18 |
| 42 → 17 | WebLLM | 17.8 [17.5–18.2] | 210.3 [191.3–215.4] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 48.4 [47.5–50.4] | 180.1 [175.7–186.1] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 90.5 [84.0–101.0] | 183.4 [136.5–194.8] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 37.3 [36.9–38.4] | 161.3 [147.2–168.7] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.8 [10.0–11.2] | 269.2 [256.0–284.1] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 54.6 [50.0–57.4] | 187.9 [185.2–192.1] | N/A | 490 | N/A | 49 |
| 42 → 49 | WebLLM | 17.9 [17.5–18.4] | 206.3 [181.5–215.3] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-23T09:27:03.859Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.4 [2.2–2.5] | 1616.2 [1312.8–1919.6] | 1618.6 [1315.0–1922.1] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.2 [3.2–3.2] | 1339.4 [1332.6–1346.2] | 1342.6 [1335.8–1349.4] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 39.7 [39.0–40.4] | 1365.4 [1326.6–1404.2] | 1405.1 [1366.9–1443.2] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 17.2 [16.8–17.7] | 3171.3 [2349.5–3993.1] | 3188.5 [2367.2–4009.9] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 33.7 [29.4–39.4] | 33.7 [29.4–39.4] | 120.7 [102.2–132.8] | 1.00× | 166.9 [149.9–195.9] | 1.00× |
| 42 → 17 | wllama | N/A | 146.9 [130.9–168.1] | N/A | N/A | 277.4 [249.8–310.0] | 0.60× |
| 42 → 17 | WebLLM | 38.7 [37.3–51.1] | 38.7 [37.3–51.1] | 124.1 [92.3–132.0] | 1.03× | 169.7 [158.6–224.4] | 0.98× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 141.8 [123.3–171.8] | 141.8 [123.3–171.8] | 94.8 [80.4–103.5] | 1.00× | 311.9 [278.1–370.5] | 1.00× |
| 225 → 17 | wllama | N/A | 277.6 [239.3–299.3] | N/A | N/A | 423.0 [364.1–441.4] | 0.74× |
| 225 → 17 | WebLLM | 96.9 [92.0–123.0] | 96.9 [92.0–123.0] | 81.7 [63.3–89.5] | 0.86× | 292.7 [271.4–375.8] | 1.07× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 33.3 [29.4–40.3] | 33.3 [29.4–40.3] | 117.3 [101.7–129.1] | 1.00× | 444.6 [401.3–511.0] | 1.00× |
| 42 → 49 | wllama | N/A | 140.6 [135.4–152.8] | N/A | N/A | 540.3 [528.8–580.2] | 0.82× |
| 42 → 49 | WebLLM | 40.4 [37.3–50.2] | 40.4 [37.3–50.2] | 118.4 [89.7–126.3] | 1.01× | 446.0 [417.3–585.5] | 1.00× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 33.4 [29.2–39.2] | 120.7 [102.2–132.8] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 130.9 [116.4–150.7] | 115.4 [105.6–126.0] | N/A | 205.5 | N/A | 18 |
| 42 → 17 | WebLLM | 38.6 [37.2–51.0] | 125.1 [93.2–132.8] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 141.2 [122.7–171.3] | 94.8 [80.4–103.5] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 264.5 [228.3–288.9] | 107.6 [97.6–119.9] | N/A | 205 | N/A | 17 |
| 225 → 17 | WebLLM | 96.8 [91.9–122.9] | 82.1 [63.8–89.8] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 33.1 [29.2–40.1] | 117.3 [101.7–129.1] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 127.1 [121.6–138.6] | 116.2 [108.8–121.1] | N/A | 588 | N/A | 49 |
| 42 → 49 | WebLLM | 40.3 [37.3–50.0] | 119.5 [90.7–127.3] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-23T09:28:32.073Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.4 [2.2–2.5] | 2448.1 [2376.3–2519.8] | 2450.4 [2378.8–2522.0] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.5 [3.3–3.7] | 2705.0 [2372.4–3037.5] | 2708.4 [2375.7–3041.1] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 48.7 [37.1–60.4] | 2678.1 [2405.0–2951.2] | 2726.9 [2442.1–3011.6] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 66.1 [52.2–79.8] | 66.1 [52.2–79.8] | 72.9 [61.8–82.5] | 1.00× | 286.4 [246.2–338.8] | 1.00× |
| 42 → 17 | wllama | N/A | 259.5 [218.2–312.8] | N/A | N/A | 460.8 [393.6–536.6] | 0.62× |
| 42 → 17 | WebLLM | 85.5 [66.7–104.8] | 85.5 [66.7–104.8] | 71.2 [57.0–84.2] | 0.98× | 310.6 [257.4–385.4] | 0.92× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 288.9 [230.1–357.7] | 289.0 [230.1–357.7] | 57.3 [51.7–65.9] | 1.00× | 568.4 [472.9–666.9] | 1.00× |
| 225 → 17 | wllama | N/A | 565.5 [455.0–664.2] | N/A | N/A | 785.1 [632.0–921.0] | 0.72× |
| 225 → 17 | WebLLM | 275.0 [190.3–300.6] | 275.0 [190.3–300.6] | 44.1 [36.7–58.8] | 0.77× | 636.2 [462.4–736.8] | 0.89× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 68.1 [52.7–77.3] | 68.1 [52.7–77.3] | 70.8 [64.1–79.2] | 1.00× | 749.7 [658.6–822.5] | 1.00× |
| 42 → 49 | wllama | N/A | 248.6 [218.2–299.4] | N/A | N/A | 868.9 [780.5–989.5] | 0.86× |
| 42 → 49 | WebLLM | 89.8 [68.1–101.1] | 89.8 [68.1–101.1] | 66.8 [59.1–79.9] | 0.94× | 814.3 [668.8–901.3] | 0.92× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 65.9 [52.0–79.6] | 72.9 [61.8–82.5] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 240.6 [205.6–286.3] | 75.0 [63.2–85.3] | N/A | 257 | N/A | 18 |
| 42 → 17 | WebLLM | 85.4 [66.5–104.6] | 71.6 [57.3–84.7] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 288.4 [229.6–357.0] | 57.3 [51.7–65.9] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 539.4 [434.2–643.9] | 68.8 [58.1–84.6] | N/A | 257 | N/A | 18 |
| 225 → 17 | WebLLM | 274.8 [190.2–300.4] | 44.3 [36.8–59.1] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 67.8 [52.5–77.0] | 70.8 [64.1–79.2] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 229.8 [205.5–271.9] | 75.6 [68.0–84.9] | N/A | 735.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 89.7 [67.9–101.0] | 67.2 [59.6–80.4] | 8 | 392 | 1 | 49 |
