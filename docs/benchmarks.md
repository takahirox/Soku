# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-24T09-11-24.440Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `a179e762f8ffb9cdfeaeb5d665eeacc64b2d9534`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 278.2 [273.9–290.2] | 219.0 [216.0–224.4] | 74.6 [72.2–75.8] | N/A |
| 1.5B | 128.1 [125.0–132.3] | 132.2 [128.4–135.8] | N/A | N/A |
| 3B | 81.4 [81.0–82.6] | 87.2 [86.7–87.7] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.27×, 1.5B 0.97×, 3B 0.93×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.73×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 2.81× | 2.81× | 0.46× | 2.28× |
| 1.5B | 42 → 17 | wllama | N/A | 2.20× | N/A | 1.85× |
| 1.5B | 42 → 17 | WebLLM | 2.11× | 2.11× | 0.60× | 1.75× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.57× | 2.57× | 0.55× | 2.09× |
| 1.5B | 225 → 17 | wllama | N/A | 2.54× | N/A | 2.09× |
| 1.5B | 225 → 17 | WebLLM | 2.48× | 2.48× | 0.53× | 2.06× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.82× | 2.82× | 0.47× | 2.18× |
| 1.5B | 42 → 49 | wllama | N/A | 2.23× | N/A | 1.72× |
| 1.5B | 42 → 49 | WebLLM | 2.12× | 2.12× | 0.59× | 1.73× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 4.95× | 4.95× | 0.29× | 3.66× |
| 3B | 42 → 17 | wllama | N/A | 3.85× | N/A | 3.01× |
| 3B | 42 → 17 | WebLLM | 3.62× | 3.62× | 0.40× | 2.73× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 4.75× | 4.75× | 0.36× | 3.47× |
| 3B | 225 → 17 | wllama | N/A | 5.05× | N/A | 3.85× |
| 3B | 225 → 17 | WebLLM | 4.79× | 4.79× | 0.37× | 3.30× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 4.99× | 4.99× | 0.30× | 3.47× |
| 3B | 42 → 49 | wllama | N/A | 3.77× | N/A | 2.70× |
| 3B | 42 → 49 | WebLLM | 3.62× | 3.62× | 0.39× | 2.63× |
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

2026-12-24T09:09:20.187Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.4 [2.4–2.5] | 630.4 [622.5–638.3] | 632.8 [625.0–640.7] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.2 [3.2–3.2] | 697.0 [694.4–699.6] | 700.2 [697.6–702.8] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 39.1 [39.0–39.1] | 665.3 [659.4–671.2] | 704.4 [698.5–710.2] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 17.3 [15.6–19.1] | 1694.0 [1664.2–1723.8] | 1711.3 [1683.3–1739.4] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.6 [10.3–10.9] | 10.6 [10.3–10.9] | 278.2 [273.9–290.2] | 1.00× | 68.0 [65.8–69.2] | 1.00× |
| 42 → 17 | wllama | N/A | 58.9 [55.5–59.8] | N/A | N/A | 135.2 [129.2–171.4] | 0.50× |
| 42 → 17 | WebLLM | 17.7 [17.6–18.1] | 17.7 [17.6–18.1] | 219.0 [216.0–224.4] | 0.79× | 90.7 [89.1–91.8] | 0.75× |
| 42 → 17 | Transformers.js | 37.5 [36.8–38.0] | 64.0 [63.4–65.8] | 74.6 [72.2–75.8] | 0.27× | 252.2 [248.8–259.5] | 0.27× |
| 225 → 17 | Soku | 48.4 [47.5–48.8] | 48.4 [47.5–48.8] | 184.2 [180.0–194.0] | 1.00× | 135.3 [130.2–137.5] | 1.00× |
| 225 → 17 | wllama | N/A | 89.5 [88.1–92.8] | N/A | N/A | 165.7 [163.1–169.0] | 0.82× |
| 225 → 17 | WebLLM | 37.2 [37.0–37.3] | 37.2 [37.0–37.3] | 170.1 [163.6–175.7] | 0.92× | 131.2 [128.1–134.9] | 1.03× |
| 225 → 17 | Transformers.js | 91.1 [89.9–146.1] | 118.9 [115.5–181.1] | 73.5 [47.9–75.2] | 0.40× | 308.9 [303.4–429.5] | 0.44× |
| 42 → 49 | Soku | 10.5 [10.3–10.8] | 10.5 [10.3–10.8] | 269.6 [266.2–271.0] | 1.00× | 188.6 [187.6–190.8] | 1.00× |
| 42 → 49 | wllama | N/A | 58.9 [56.0–60.8] | N/A | N/A | 295.5 [288.3–330.1] | 0.64× |
| 42 → 49 | WebLLM | 17.7 [17.5–17.9] | 17.7 [17.5–17.9] | 214.7 [212.0–217.4] | 0.80× | 241.2 [238.5–244.3] | 0.78× |
| 42 → 49 | Transformers.js | 37.6 [37.3–37.9] | 64.4 [63.2–64.9] | 75.1 [74.0–76.8] | 0.28× | 676.7 [663.4–686.0] | 0.28× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.4 [10.0–10.7] | 278.2 [273.9–290.2] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 49.8 [49.6–50.1] | 195.6 [136.3–203.2] | N/A | 171 | N/A | 18 |
| 42 → 17 | WebLLM | 17.6 [17.6–18.0] | 220.1 [217.1–225.4] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 47.8 [47.0–48.3] | 184.2 [179.9–194.0] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 82.6 [82.2–83.0] | 196.4 [192.3–202.6] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 37.1 [36.9–37.2] | 170.8 [164.3–176.4] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.4 [10.1–10.6] | 269.6 [266.2–271.0] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 49.9 [49.5–50.4] | 198.5 [173.7–204.0] | N/A | 491.5 | N/A | 50 |
| 42 → 49 | WebLLM | 17.6 [17.4–17.8] | 215.8 [213.1–218.8] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-24T09:10:07.221Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.3 [2.3–2.3] | 1327.7 [1293.3–1362.2] | 1330.0 [1295.6–1364.5] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.1 [3.1–3.1] | 1280.1 [1265.2–1295.1] | 1283.2 [1268.3–1298.2] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 38.7 [37.7–39.6] | 1173.5 [1142.2–1204.7] | 1212.2 [1179.9–1244.4] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 18.6 [17.6–19.6] | 2186.8 [2182.9–2190.8] | 2205.5 [2200.5–2210.4] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 29.9 [29.4–30.7] | 29.9 [29.4–30.7] | 128.1 [125.0–132.3] | 1.00× | 155.2 [150.4–158.2] | 1.00× |
| 42 → 17 | wllama | N/A | 129.6 [124.3–132.1] | N/A | N/A | 249.5 [243.0–266.9] | 0.62× |
| 42 → 17 | WebLLM | 37.2 [36.8–49.6] | 37.2 [36.8–49.6] | 132.2 [128.4–135.8] | 1.03× | 158.9 [154.9–169.9] | 0.98× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 124.4 [123.6–125.7] | 124.4 [123.6–125.7] | 101.2 [99.1–103.4] | 1.00× | 282.6 [278.5–287.0] | 1.00× |
| 225 → 17 | wllama | N/A | 227.6 [226.4–234.1] | N/A | N/A | 346.6 [345.6–380.7] | 0.82× |
| 225 → 17 | WebLLM | 92.3 [91.9–92.7] | 92.3 [91.9–92.7] | 89.6 [87.0–90.8] | 0.89× | 270.5 [268.5–276.5] | 1.04× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 29.7 [29.3–30.0] | 29.7 [29.3–30.0] | 126.0 [122.1–128.9] | 1.00× | 410.7 [401.8–423.0] | 1.00× |
| 42 → 49 | wllama | N/A | 131.6 [124.4–139.6] | N/A | N/A | 508.1 [499.3–529.2] | 0.81× |
| 42 → 49 | WebLLM | 37.4 [37.0–37.9] | 37.4 [37.0–37.9] | 126.4 [118.7–128.0] | 1.00× | 417.0 [412.5–442.0] | 0.98× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 29.7 [29.2–30.5] | 128.1 [125.0–132.3] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 115.7 [114.8–115.9] | 125.8 [111.8–127.3] | N/A | 205 | N/A | 18 |
| 42 → 17 | WebLLM | 37.2 [36.7–49.5] | 133.0 [128.7–136.2] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 123.9 [123.1–125.1] | 101.1 [99.1–103.4] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 217.9 [217.6–218.2] | 125.7 [103.2–126.8] | N/A | 205 | N/A | 17 |
| 225 → 17 | WebLLM | 92.2 [91.8–92.7] | 90.1 [87.2–91.0] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 29.5 [29.1–29.8] | 126.0 [122.1–128.9] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 115.5 [115.2–122.9] | 124.8 [118.1–127.2] | N/A | 589 | N/A | 50 |
| 42 → 49 | WebLLM | 37.3 [36.9–37.8] | 127.0 [119.1–128.8] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-24T09:11:24.440Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.3 [2.3–2.4] | 2334.3 [2296.7–2371.9] | 2336.6 [2299.0–2374.1] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.2 [3.2–3.2] | 2489.2 [2483.6–2494.9] | 2492.4 [2486.7–2498.1] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 37.1 [36.1–38.1] | 2316.2 [2311.1–2321.2] | 2353.3 [2349.3–2357.4] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 52.6 [51.8–52.9] | 52.6 [51.8–52.9] | 81.4 [81.0–82.6] | 1.00× | 248.9 [246.2–250.2] | 1.00× |
| 42 → 17 | wllama | N/A | 226.7 [219.3–233.5] | N/A | N/A | 406.5 [398.0–417.9] | 0.61× |
| 42 → 17 | WebLLM | 64.1 [63.8–64.3] | 64.1 [63.8–64.3] | 87.2 [86.7–87.7] | 1.07× | 247.5 [246.6–248.5] | 1.01× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 229.8 [228.9–229.9] | 229.8 [228.9–230.0] | 66.8 [66.5–67.8] | 1.00× | 469.1 [465.4–470.4] | 1.00× |
| 225 → 17 | wllama | N/A | 452.3 [448.2–461.0] | N/A | N/A | 638.2 [625.4–643.5] | 0.74× |
| 225 → 17 | WebLLM | 178.1 [177.4–178.5] | 178.1 [177.4–178.5] | 62.6 [62.2–63.2] | 0.94× | 433.2 [431.2–435.3] | 1.08× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 52.6 [52.3–53.0] | 52.6 [52.3–53.0] | 79.8 [79.7–80.1] | 1.00× | 653.7 [651.7–655.1] | 1.00× |
| 42 → 49 | wllama | N/A | 222.2 [218.8–237.2] | N/A | N/A | 797.2 [777.2–819.2] | 0.82× |
| 42 → 49 | WebLLM | 63.9 [63.7–64.3] | 63.9 [63.7–64.3] | 84.2 [83.8–85.5] | 1.05× | 634.0 [625.5–636.9] | 1.03× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 52.4 [51.6–52.7] | 81.4 [81.0–82.6] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 206.0 [204.9–211.0] | 82.8 [78.9–84.8] | N/A | 256.5 | N/A | 18 |
| 42 → 17 | WebLLM | 64.0 [63.8–64.2] | 87.4 [86.9–88.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 229.3 [228.4–229.4] | 66.8 [66.5–67.8] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 434.6 [433.9–438.7] | 81.6 [79.6–84.6] | N/A | 256.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 178.0 [177.3–178.4] | 62.7 [62.3–63.4] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 52.4 [52.1–52.7] | 79.8 [79.7–80.1] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 206.2 [204.9–213.7] | 81.4 [79.7–85.0] | N/A | 735.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 63.8 [63.6–64.2] | 84.4 [84.1–85.7] | 8 | 392 | 1 | 49 |
