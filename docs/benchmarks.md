# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-26T04-39-56.606Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `d7d2a12d6002617ad696357813d0c34d58682e56`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 286.2 [277.4–295.0] | 216.6 [199.8–221.5] | 74.6 [72.7–77.1] | N/A |
| 1.5B | 160.8 [157.7–166.9] | 127.5 [107.0–134.0] | N/A | N/A |
| 3B | 99.7 [98.0–102.1] | 87.0 [77.8–87.5] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.32×, 1.5B 1.26×, 3B 1.15×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.84×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 2.65× | 2.65× | 0.56× | 1.92× |
| 1.5B | 42 → 17 | wllama | N/A | 2.22× | N/A | 1.97× |
| 1.5B | 42 → 17 | WebLLM | 2.11× | 2.11× | 0.59× | 1.78× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.56× | 2.56× | 0.65× | 1.91× |
| 1.5B | 225 → 17 | wllama | N/A | 2.49× | N/A | 2.10× |
| 1.5B | 225 → 17 | WebLLM | 2.47× | 2.47× | 0.54× | 2.02× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.66× | 2.66× | 0.59× | 1.75× |
| 1.5B | 42 → 49 | wllama | N/A | 2.18× | N/A | 1.72× |
| 1.5B | 42 → 49 | WebLLM | 2.10× | 2.10× | 0.61× | 1.68× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 3.80× | 3.80× | 0.35× | 3.01× |
| 3B | 42 → 17 | wllama | N/A | 3.79× | N/A | 3.02× |
| 3B | 42 → 17 | WebLLM | 3.61× | 3.61× | 0.40× | 2.71× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 3.86× | 3.86× | 0.42× | 2.89× |
| 3B | 225 → 17 | wllama | N/A | 4.96× | N/A | 3.83× |
| 3B | 225 → 17 | WebLLM | 4.82× | 4.82× | 0.38× | 3.22× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 3.78× | 3.78× | 0.37× | 2.79× |
| 3B | 42 → 49 | wllama | N/A | 3.98× | N/A | 2.74× |
| 3B | 42 → 49 | WebLLM | 3.62× | 3.62× | 0.41× | 2.52× |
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

2026-12-26T04:37:50.628Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.7 [2.6–2.9] | 684.1 [676.4–691.9] | 686.9 [679.3–694.5] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.7 [3.4–4.0] | 711.0 [707.5–714.4] | 714.7 [711.5–717.8] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 39.3 [38.8–39.9] | 663.2 [649.2–677.2] | 702.5 [689.1–716.0] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 16.6 [15.2–17.9] | 1863.5 [1838.9–1888.1] | 1880.1 [1856.8–1903.3] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.6 [10.2–11.4] | 10.6 [10.2–11.4] | 286.2 [277.4–295.0] | 1.00× | 66.7 [64.4–68.6] | 1.00× |
| 42 → 17 | wllama | N/A | 58.8 [57.3–60.1] | N/A | N/A | 134.5 [133.0–177.8] | 0.50× |
| 42 → 17 | WebLLM | 17.8 [17.6–18.0] | 17.8 [17.6–18.0] | 216.6 [199.8–221.5] | 0.76× | 91.6 [89.8–98.1] | 0.73× |
| 42 → 17 | Transformers.js | 37.8 [37.4–39.2] | 65.3 [63.0–66.7] | 74.6 [72.7–77.1] | 0.26× | 252.7 [245.3–259.3] | 0.26× |
| 225 → 17 | Soku | 48.0 [47.5–48.4] | 48.0 [47.5–48.4] | 185.3 [179.1–189.3] | 1.00× | 134.2 [132.1–137.6] | 1.00× |
| 225 → 17 | wllama | N/A | 92.7 [88.7–96.0] | N/A | N/A | 168.7 [162.1–186.8] | 0.80× |
| 225 → 17 | WebLLM | 37.4 [37.2–37.7] | 37.4 [37.2–37.7] | 163.4 [150.6–169.0] | 0.88× | 135.3 [131.9–143.7] | 0.99× |
| 225 → 17 | Transformers.js | 92.8 [91.2–100.3] | 120.8 [118.1–147.0] | 73.6 [46.9–76.3] | 0.40× | 310.1 [301.8–441.3] | 0.43× |
| 42 → 49 | Soku | 10.6 [10.2–11.1] | 10.6 [10.2–11.1] | 266.1 [261.4–279.9] | 1.00× | 191.0 [181.7–194.7] | 1.00× |
| 42 → 49 | wllama | N/A | 57.3 [56.3–60.5] | N/A | N/A | 292.7 [285.5–297.1] | 0.65× |
| 42 → 49 | WebLLM | 17.8 [17.6–18.1] | 17.8 [17.6–18.1] | 206.7 [198.8–214.5] | 0.78× | 250.1 [241.4–259.5] | 0.76× |
| 42 → 49 | Transformers.js | 37.7 [37.5–65.4] | 65.1 [63.8–149.2] | 74.7 [69.4–75.3] | 0.28× | 680.0 [675.8–757.6] | 0.28× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.4 [10.0–11.1] | 286.2 [277.4–295.0] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 50.1 [49.5–50.8] | 196.3 [129.9–203.7] | N/A | 171.5 | N/A | 18 |
| 42 → 17 | WebLLM | 17.7 [17.5–17.9] | 217.5 [202.7–222.9] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 47.5 [46.9–47.7] | 185.3 [179.1–189.3] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 82.9 [82.1–88.5] | 198.2 [161.1–203.4] | N/A | 171.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 37.3 [37.1–37.5] | 164.7 [152.3–169.8] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.4 [10.0–10.8] | 266.1 [261.4–279.9] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 50.5 [49.3–50.8] | 200.1 [195.3–204.7] | N/A | 490.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 17.8 [17.5–18.0] | 208.9 [201.9–216.3] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-26T04:38:38.719Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.8 [2.6–3.1] | 1348.7 [1292.0–1405.5] | 1351.6 [1295.0–1408.1] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 5.0 [3.6–6.4] | 1310.4 [1276.5–1344.3] | 1315.4 [1280.1–1350.6] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 37.6 [37.2–38.1] | 1370.7 [1344.2–1397.3] | 1408.4 [1381.4–1435.4] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 16.2 [15.8–16.6] | 2461.1 [2380.1–2542.1] | 2477.3 [2396.7–2557.9] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.1 [28.0–28.7] | 28.1 [28.0–28.7] | 160.8 [157.7–166.9] | 1.00× | 127.8 [124.0–129.5] | 1.00× |
| 42 → 17 | wllama | N/A | 130.8 [124.8–132.9] | N/A | N/A | 265.3 [242.5–271.2] | 0.48× |
| 42 → 17 | WebLLM | 37.6 [37.2–37.7] | 37.6 [37.2–37.7] | 127.5 [107.0–134.0] | 0.79× | 162.9 [156.9–187.3] | 0.78× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 123.1 [122.2–124.1] | 123.1 [122.2–124.1] | 120.3 [119.4–121.0] | 1.00× | 256.0 [255.0–257.3] | 1.00× |
| 225 → 17 | wllama | N/A | 231.1 [227.0–236.4] | N/A | N/A | 353.6 [345.8–374.8] | 0.72× |
| 225 → 17 | WebLLM | 92.3 [92.1–93.0] | 92.4 [92.1–93.0] | 88.4 [80.6–89.6] | 0.73× | 273.3 [270.7–291.5] | 0.94× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 28.1 [27.8–28.3] | 28.1 [27.8–28.3] | 157.2 [154.6–157.8] | 1.00× | 333.5 [332.0–338.7] | 1.00× |
| 42 → 49 | wllama | N/A | 125.1 [124.3–132.6] | N/A | N/A | 503.7 [493.0–514.2] | 0.66× |
| 42 → 49 | WebLLM | 37.4 [36.9–38.3] | 37.4 [36.9–38.3] | 125.7 [123.1–128.2] | 0.80× | 419.4 [411.4–427.7] | 0.80× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 27.9 [27.8–28.5] | 160.8 [157.7–166.9] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 115.7 [115.2–116.3] | 112.1 [107.4–127.1] | N/A | 205 | N/A | 18 |
| 42 → 17 | WebLLM | 37.5 [37.1–37.6] | 127.9 [107.8–134.6] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 122.5 [121.7–123.3] | 120.3 [119.4–121.0] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 218.7 [217.7–219.6] | 125.0 [103.2–126.5] | N/A | 205.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 92.3 [92.0–92.9] | 89.0 [80.9–90.1] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 27.9 [27.6–28.1] | 157.2 [154.6–157.8] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 115.6 [115.2–116.1] | 124.6 [123.2–127.4] | N/A | 588 | N/A | 49 |
| 42 → 49 | WebLLM | 37.3 [36.8–38.2] | 126.7 [123.8–129.0] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-26T04:39:56.606Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.5 [2.5–2.6] | 2620.6 [2485.6–2755.6] | 2623.2 [2488.1–2758.2] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.3 [3.3–3.4] | 2442.8 [2423.0–2462.7] | 2446.2 [2426.4–2466.0] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 40.4 [38.4–42.4] | 2482.3 [2409.5–2555.1] | 2522.7 [2451.8–2593.5] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 40.2 [40.0–40.6] | 40.2 [40.0–40.6] | 99.7 [98.0–102.1] | 1.00× | 200.8 [197.3–203.9] | 1.00× |
| 42 → 17 | wllama | N/A | 222.9 [219.4–229.7] | N/A | N/A | 406.1 [400.1–413.6] | 0.49× |
| 42 → 17 | WebLLM | 64.3 [63.8–64.7] | 64.3 [63.8–64.7] | 87.0 [77.8–87.5] | 0.87× | 248.5 [247.0–270.2] | 0.81× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 185.1 [184.3–186.1] | 185.1 [184.3–186.1] | 78.8 [78.0–81.3] | 1.00× | 388.5 [381.7–389.8] | 1.00× |
| 225 → 17 | wllama | N/A | 459.7 [447.8–477.2] | N/A | N/A | 646.9 [629.4–665.5] | 0.60× |
| 225 → 17 | WebLLM | 180.2 [178.7–181.4] | 180.2 [178.7–181.4] | 62.8 [59.5–63.5] | 0.80× | 435.6 [432.1–448.5] | 0.89× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 40.0 [39.6–40.3] | 40.0 [39.6–40.3] | 97.3 [96.3–98.7] | 1.00× | 533.6 [526.2–538.2] | 1.00× |
| 42 → 49 | wllama | N/A | 228.1 [219.1–229.4] | N/A | N/A | 801.2 [776.0–812.4] | 0.67× |
| 42 → 49 | WebLLM | 64.5 [64.1–65.4] | 64.5 [64.1–65.4] | 84.9 [84.0–85.7] | 0.87× | 629.8 [624.4–636.6] | 0.85× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 40.0 [39.8–40.4] | 99.7 [98.0–102.1] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 206.0 [205.3–207.1] | 82.8 [77.1–84.5] | N/A | 255.5 | N/A | 17.5 |
| 42 → 17 | WebLLM | 64.2 [63.7–64.6] | 87.5 [78.2–88.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 184.5 [183.7–185.4] | 78.8 [78.0–81.2] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 444.8 [434.3–455.0] | 81.3 [78.6–82.9] | N/A | 256 | N/A | 17 |
| 225 → 17 | WebLLM | 180.1 [178.6–181.3] | 63.0 [59.8–63.8] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 39.7 [39.4–40.1] | 97.3 [96.3–98.7] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 206.5 [205.8–207.2] | 81.9 [80.4–84.4] | N/A | 736.5 | N/A | 50 |
| 42 → 49 | WebLLM | 64.4 [64.0–65.3] | 85.4 [84.6–86.2] | 8 | 392 | 1 | 49 |
