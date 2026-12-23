# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-23T07-17-34.733Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `9da5db84c4ab0f355f1a784475c98ff226e43b38`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 263.9 [225.5–287.9] | 171.8 [148.2–205.0] | 64.0 [48.1–68.5] | N/A |
| 1.5B | 111.8 [96.4–116.1] | 117.6 [79.8–129.7] | N/A | N/A |
| 3B | 78.6 [70.3–85.3] | 76.3 [72.0–88.2] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.54×, 1.5B 0.95×, 3B 1.03×.

Soku ID rate divided by Transformers.js rate was 0.5B 4.12×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 2.95× | 2.95× | 0.42× | 2.46× |
| 1.5B | 42 → 17 | wllama | N/A | 2.28× | N/A | 1.71× |
| 1.5B | 42 → 17 | WebLLM | 2.28× | 2.28× | 0.68× | 1.61× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.74× | 2.74× | 0.52× | 2.24× |
| 1.5B | 225 → 17 | wllama | N/A | 2.72× | N/A | 2.03× |
| 1.5B | 225 → 17 | WebLLM | 2.72× | 2.72× | 0.54× | 2.07× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.96× | 2.96× | 0.43× | 2.36× |
| 1.5B | 42 → 49 | wllama | N/A | 2.27× | N/A | 1.46× |
| 1.5B | 42 → 49 | WebLLM | 2.11× | 2.11× | 0.68× | 1.53× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 4.81× | 4.81× | 0.30× | 3.61× |
| 3B | 42 → 17 | wllama | N/A | 3.73× | N/A | 2.56× |
| 3B | 42 → 17 | WebLLM | 3.61× | 3.61× | 0.44× | 2.49× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 4.94× | 4.94× | 0.37× | 3.56× |
| 3B | 225 → 17 | wllama | N/A | 5.32× | N/A | 3.53× |
| 3B | 225 → 17 | WebLLM | 5.28× | 5.28× | 0.40× | 3.23× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 5.06× | 5.06× | 0.30× | 3.44× |
| 3B | 42 → 49 | wllama | N/A | 3.65× | N/A | 2.09× |
| 3B | 42 → 49 | WebLLM | 3.63× | 3.63× | 0.47× | 2.24× |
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

2026-12-23T07:15:06.697Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.8 [2.5–3.1] | 694.4 [687.4–701.5] | 697.2 [689.8–704.6] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 4.0 [3.7–4.2] | 723.1 [689.9–756.3] | 727.1 [694.1–760.0] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 70.8 [63.4–78.3] | 1155.6 [1149.4–1161.8] | 1226.4 [1212.7–1240.1] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 29.1 [23.5–34.8] | 2606.2 [2386.4–2825.9] | 2635.3 [2409.9–2860.7] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 12.6 [11.2–14.3] | 12.6 [11.2–14.3] | 263.9 [225.5–287.9] | 1.00× | 73.2 [66.8–85.2] | 1.00× |
| 42 → 17 | wllama | N/A | 70.2 [63.7–80.3] | N/A | N/A | 181.0 [157.6–192.0] | 0.40× |
| 42 → 17 | WebLLM | 19.5 [18.0–20.7] | 19.5 [18.0–20.7] | 171.8 [148.2–205.0] | 0.65× | 112.7 [96.1–128.8] | 0.65× |
| 42 → 17 | Transformers.js | 42.4 [40.2–47.8] | 74.0 [69.8–89.7] | 64.0 [48.1–68.5] | 0.24× | 292.4 [274.1–380.5] | 0.25× |
| 225 → 17 | Soku | 56.0 [50.4–67.0] | 56.0 [50.4–67.0] | 172.1 [149.4–183.0] | 1.00× | 149.0 [137.8–174.1] | 1.00× |
| 225 → 17 | wllama | N/A | 109.1 [94.9–126.8] | N/A | N/A | 224.6 [197.3–273.9] | 0.66× |
| 225 → 17 | WebLLM | 39.5 [38.0–66.7] | 39.5 [38.0–66.7] | 138.7 [115.7–148.7] | 0.81× | 154.8 [145.7–205.0] | 0.96× |
| 225 → 17 | Transformers.js | 109.5 [98.6–128.2] | 148.4 [128.6–168.1] | 57.1 [41.3–67.5] | 0.33× | 400.0 [336.6–502.3] | 0.37× |
| 42 → 49 | Soku | 12.4 [11.0–14.9] | 12.4 [11.0–14.9] | 256.0 [215.8–274.0] | 1.00× | 199.9 [186.3–237.3] | 1.00× |
| 42 → 49 | wllama | N/A | 74.1 [58.9–92.0] | N/A | N/A | 431.4 [353.9–495.7] | 0.46× |
| 42 → 49 | WebLLM | 19.7 [17.9–20.8] | 19.7 [17.9–20.8] | 168.7 [145.0–205.1] | 0.66× | 304.2 [251.9–351.9] | 0.66× |
| 42 → 49 | Transformers.js | 42.6 [41.8–47.6] | 74.1 [71.5–88.0] | 63.1 [46.5–68.0] | 0.25× | 803.6 [747.7–1079.7] | 0.25× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 12.3 [11.0–14.0] | 263.9 [225.5–287.9] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 56.1 [51.3–66.8] | 136.5 [130.2–159.0] | N/A | 171 | N/A | 18 |
| 42 → 17 | WebLLM | 19.4 [17.9–20.6] | 173.1 [150.3–206.9] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 55.5 [49.8–66.0] | 172.1 [149.4–183.0] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 95.3 [85.2–114.2] | 136.7 [96.2–147.6] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 39.4 [37.9–66.5] | 139.7 [117.1–150.4] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 12.2 [10.8–14.6] | 256.1 [215.8–274.0] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 57.1 [51.2–69.8] | 131.3 [110.2–159.1] | N/A | 491.5 | N/A | 50 |
| 42 → 49 | WebLLM | 19.5 [17.8–20.7] | 170.4 [147.4–207.6] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-23T07:16:09.074Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 4.1 [2.4–5.8] | 1552.3 [1387.1–1717.5] | 1556.4 [1389.5–1723.3] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.2 [3.2–3.3] | 1276.9 [1271.1–1282.8] | 1280.2 [1274.4–1286.0] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 41.0 [38.2–43.8] | 1360.3 [1349.9–1370.8] | 1401.3 [1388.1–1414.5] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 15.7 [15.6–15.9] | 2367.3 [2234.5–2500.0] | 2383.0 [2250.1–2515.9] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 37.1 [33.6–43.7] | 37.1 [33.6–43.7] | 111.8 [96.4–116.1] | 1.00× | 180.3 [171.4–209.7] | 1.00× |
| 42 → 17 | wllama | N/A | 159.9 [150.1–176.2] | N/A | N/A | 309.9 [282.7–322.7] | 0.58× |
| 42 → 17 | WebLLM | 44.5 [37.5–57.9] | 44.5 [37.5–57.9] | 117.6 [79.8–129.7] | 1.05× | 181.1 [162.2–254.4] | 1.00× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 153.7 [145.7–185.4] | 153.7 [145.7–185.4] | 89.0 [75.7–91.5] | 1.00× | 333.1 [320.6–396.9] | 1.00× |
| 225 → 17 | wllama | N/A | 296.6 [282.4–314.1] | N/A | N/A | 456.2 [428.0–467.0] | 0.73× |
| 225 → 17 | WebLLM | 107.4 [95.7–143.6] | 107.4 [95.7–143.6] | 75.1 [58.0–84.7] | 0.84× | 319.9 [285.0–413.9] | 1.04× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 36.7 [35.2–43.7] | 36.7 [35.2–43.7] | 110.5 [93.5–112.7] | 1.00× | 471.0 [461.3–556.9] | 1.00× |
| 42 → 49 | wllama | N/A | 168.1 [147.4–176.4] | N/A | N/A | 631.8 [563.0–704.9] | 0.75× |
| 42 → 49 | WebLLM | 41.5 [37.5–59.5] | 41.5 [37.5–59.5] | 114.1 [83.1–123.9] | 1.03× | 465.7 [426.2–637.5] | 1.01× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 36.9 [33.4–43.4] | 111.8 [96.4–116.1] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 142.7 [131.2–158.1] | 102.7 [96.7–112.5] | N/A | 205 | N/A | 18 |
| 42 → 17 | WebLLM | 44.4 [37.4–57.7] | 118.4 [80.5–130.3] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 153.1 [145.1–184.8] | 89.0 [75.7–91.5] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 278.3 [268.1–296.2] | 97.6 [84.9–102.7] | N/A | 205.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 107.3 [95.5–143.5] | 75.5 [58.4–85.1] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 36.5 [35.0–43.4] | 110.5 [93.5–112.7] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 149.4 [135.8–158.3] | 101.2 [87.3–113.2] | N/A | 590 | N/A | 50 |
| 42 → 49 | WebLLM | 41.5 [37.3–59.4] | 114.8 [83.7–124.6] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-23T07:17:34.733Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.2 [2.1–2.3] | 2427.6 [2345.9–2509.3] | 2429.8 [2348.2–2511.4] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 4.5 [4.4–4.6] | 2948.1 [2812.0–3084.3] | 2952.6 [2816.4–3088.9] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 39.0 [38.3–39.6] | 2244.0 [2104.6–2383.4] | 2283.0 [2142.9–2423.1] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 60.4 [54.1–69.6] | 60.4 [54.1–69.6] | 78.6 [70.3–85.3] | 1.00× | 264.0 [241.7–297.1] | 1.00× |
| 42 → 17 | wllama | N/A | 262.0 [247.7–292.0] | N/A | N/A | 463.0 [442.2–504.5] | 0.57× |
| 42 → 17 | WebLLM | 70.5 [64.4–84.7] | 70.5 [64.4–84.7] | 76.3 [72.0–88.2] | 0.97× | 280.7 [245.9–306.8] | 0.94× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 277.0 [242.9–364.2] | 277.0 [242.9–364.2] | 63.0 [50.7–66.5] | 1.00× | 530.4 [483.6–679.8] | 1.00× |
| 225 → 17 | wllama | N/A | 580.5 [562.6–632.7] | N/A | N/A | 793.0 [778.3–877.5] | 0.67× |
| 225 → 17 | WebLLM | 208.7 [179.4–253.6] | 208.7 [179.4–253.6] | 55.6 [47.6–63.5] | 0.88× | 500.0 [431.5–589.8] | 1.06× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 62.8 [53.9–72.5] | 62.8 [53.9–72.5] | 76.8 [65.9–82.0] | 1.00× | 688.1 [639.0–801.4] | 1.00× |
| 42 → 49 | wllama | N/A | 270.5 [236.5–296.1] | N/A | N/A | 901.2 [828.3–958.4] | 0.76× |
| 42 → 49 | WebLLM | 71.3 [64.4–86.6] | 71.3 [64.4–86.6] | 78.9 [70.1–84.9] | 1.03× | 682.6 [630.5–771.0] | 1.01× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 60.2 [53.9–69.4] | 78.6 [70.3–85.3] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 240.2 [233.9–267.2] | 74.8 [70.4–78.4] | N/A | 256.5 | N/A | 18 |
| 42 → 17 | WebLLM | 70.5 [64.4–84.6] | 76.7 [72.4–88.4] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 276.4 [242.4–363.5] | 63.0 [50.7–66.5] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 564.6 [539.4–606.7] | 69.4 [61.2–72.0] | N/A | 256.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 208.6 [179.3–253.5] | 55.8 [47.8–63.6] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 62.5 [53.7–72.3] | 76.8 [65.9–82.0] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 250.5 [223.3–271.5] | 75.2 [70.9–79.4] | N/A | 736 | N/A | 49.5 |
| 42 → 49 | WebLLM | 71.2 [64.3–86.5] | 79.2 [70.5–85.4] | 8 | 392 | 1 | 49 |
