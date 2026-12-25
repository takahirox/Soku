# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-25T04-28-34.031Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `ba873dbb2109fb09950a2f5464fda6b3d6227ec1`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 286.0 [275.0–297.0] | 215.2 [208.3–219.4] | 76.7 [76.2–79.0] | N/A |
| 1.5B | 126.1 [124.4–128.2] | 129.1 [122.8–131.0] | N/A | N/A |
| 3B | 81.5 [80.4–83.4] | 86.7 [84.4–88.6] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.33×, 1.5B 0.98×, 3B 0.94×.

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
| 1.5B | 42 → 17 | Soku | 2.90× | 2.90× | 0.44× | 2.36× |
| 1.5B | 42 → 17 | wllama | N/A | 2.21× | N/A | 1.88× |
| 1.5B | 42 → 17 | WebLLM | 2.12× | 2.12× | 0.60× | 1.76× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.58× | 2.58× | 0.54× | 2.11× |
| 1.5B | 225 → 17 | wllama | N/A | 2.54× | N/A | 2.14× |
| 1.5B | 225 → 17 | WebLLM | 2.48× | 2.48× | 0.53× | 2.05× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.91× | 2.91× | 0.45× | 2.25× |
| 1.5B | 42 → 49 | wllama | N/A | 2.25× | N/A | 1.75× |
| 1.5B | 42 → 49 | WebLLM | 2.11× | 2.11× | 0.60× | 1.70× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 4.52× | 4.52× | 0.28× | 3.66× |
| 3B | 42 → 17 | wllama | N/A | 3.97× | N/A | 3.18× |
| 3B | 42 → 17 | WebLLM | 3.61× | 3.61× | 0.40× | 2.70× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 4.20× | 4.20× | 0.36× | 3.28× |
| 3B | 225 → 17 | wllama | N/A | 5.59× | N/A | 4.30× |
| 3B | 225 → 17 | WebLLM | 4.82× | 4.82× | 0.38× | 3.26× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 4.54× | 4.54× | 0.29× | 3.51× |
| 3B | 42 → 49 | wllama | N/A | 4.12× | N/A | 2.85× |
| 3B | 42 → 49 | WebLLM | 3.61× | 3.61× | 0.40× | 2.56× |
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

2026-12-25T04:26:27.948Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.4 [2.3–2.5] | 616.5 [608.2–624.8] | 619.0 [610.6–627.3] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.3 [3.2–3.5] | 686.9 [679.0–694.8] | 690.2 [682.4–698.0] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 37.3 [37.2–37.3] | 639.6 [638.0–641.2] | 676.9 [675.3–678.5] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 15.5 [15.3–15.8] | 1737.2 [1668.6–1805.7] | 1752.7 [1684.0–1821.4] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.3 [10.2–10.6] | 10.3 [10.2–10.6] | 286.0 [275.0–297.0] | 1.00× | 66.4 [64.1–68.7] | 1.00× |
| 42 → 17 | wllama | N/A | 59.3 [56.2–60.6] | N/A | N/A | 134.4 [131.1–138.0] | 0.49× |
| 42 → 17 | WebLLM | 17.8 [17.5–18.0] | 17.8 [17.5–18.0] | 215.2 [208.3–219.4] | 0.75× | 92.1 [90.7–94.9] | 0.72× |
| 42 → 17 | Transformers.js | 37.4 [36.7–38.0] | 64.3 [61.8–65.9] | 76.7 [76.2–79.0] | 0.27× | 246.3 [239.4–247.8] | 0.27× |
| 225 → 17 | Soku | 48.2 [47.3–48.9] | 48.2 [47.3–48.9] | 184.8 [181.1–194.4] | 1.00× | 134.6 [129.6–137.2] | 1.00× |
| 225 → 17 | wllama | N/A | 92.9 [89.2–98.3] | N/A | N/A | 168.4 [162.3–173.9] | 0.80× |
| 225 → 17 | WebLLM | 37.3 [36.9–37.7] | 37.3 [36.9–37.7] | 166.3 [155.1–170.2] | 0.90× | 133.6 [131.1–140.9] | 1.01× |
| 225 → 17 | Transformers.js | 91.7 [90.0–93.1] | 119.3 [115.4–120.6] | 76.8 [72.8–79.7] | 0.42× | 300.9 [290.9–311.8] | 0.45× |
| 42 → 49 | Soku | 10.3 [10.1–10.6] | 10.3 [10.1–10.6] | 274.2 [260.8–283.5] | 1.00× | 185.3 [179.6–194.3] | 1.00× |
| 42 → 49 | wllama | N/A | 57.8 [55.9–59.6] | N/A | N/A | 295.8 [289.4–324.3] | 0.63× |
| 42 → 49 | WebLLM | 17.8 [17.5–18.9] | 17.8 [17.5–18.9] | 208.0 [196.6–213.2] | 0.76× | 249.0 [242.7–261.8] | 0.74× |
| 42 → 49 | Transformers.js | 37.3 [36.7–37.7] | 63.0 [62.1–65.2] | 76.6 [63.1–78.4] | 0.28× | 664.3 [649.1–797.5] | 0.28× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.2 [10.0–10.4] | 286.0 [275.1–297.0] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 49.9 [49.5–50.5] | 198.2 [193.1–207.4] | N/A | 172 | N/A | 18 |
| 42 → 17 | WebLLM | 17.7 [17.5–17.9] | 216.6 [211.2–220.3] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 47.7 [46.8–48.3] | 184.8 [181.1–194.4] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 82.6 [82.2–90.2] | 198.5 [194.6–204.2] | N/A | 171.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 37.2 [36.9–37.6] | 168.0 [155.6–171.3] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.2 [9.9–10.4] | 274.2 [260.8–283.5] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 50.0 [49.4–50.7] | 198.6 [175.7–203.7] | N/A | 490.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 17.7 [17.4–18.8] | 210.2 [199.7–214.3] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-25T04:27:15.130Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.5 [2.5–2.5] | 1414.8 [1403.4–1426.2] | 1417.3 [1405.9–1428.8] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.4 [3.3–3.6] | 1290.0 [1270.4–1309.5] | 1293.4 [1274.0–1312.8] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 39.0 [38.8–39.2] | 1267.2 [1240.0–1294.4] | 1306.1 [1279.2–1333.1] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 16.1 [15.1–17.1] | 2430.0 [2418.0–2442.1] | 2446.1 [2433.1–2459.2] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 30.0 [29.8–30.3] | 30.0 [29.8–30.3] | 126.1 [124.4–128.2] | 1.00× | 156.8 [154.8–158.4] | 1.00× |
| 42 → 17 | wllama | N/A | 130.8 [124.3–133.0] | N/A | N/A | 252.1 [245.1–267.1] | 0.62× |
| 42 → 17 | WebLLM | 37.6 [37.2–38.0] | 37.6 [37.2–38.0] | 129.1 [122.8–131.0] | 1.02× | 161.7 [159.6–168.0] | 0.97× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 124.3 [123.9–125.2] | 124.3 [123.9–125.2] | 100.3 [98.6–101.5] | 1.00× | 283.8 [282.3–286.5] | 1.00× |
| 225 → 17 | wllama | N/A | 235.8 [227.8–245.9] | N/A | N/A | 360.4 [347.0–386.7] | 0.79× |
| 225 → 17 | WebLLM | 92.3 [92.0–92.5] | 92.3 [92.0–92.6] | 88.0 [85.2–89.2] | 0.88× | 274.1 [271.8–280.3] | 1.04× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 30.0 [29.8–30.1] | 30.0 [29.8–30.1] | 124.2 [122.9–126.6] | 1.00× | 416.5 [409.4–420.2] | 1.00× |
| 42 → 49 | wllama | N/A | 130.2 [123.7–147.9] | N/A | N/A | 517.4 [496.4–536.1] | 0.80× |
| 42 → 49 | WebLLM | 37.6 [37.2–38.0] | 37.6 [37.2–38.0] | 124.3 [116.8–129.3] | 1.00× | 423.9 [408.5–448.4] | 0.98× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 29.8 [29.6–30.1] | 126.1 [124.4–128.2] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 115.3 [114.7–116.1] | 123.0 [109.8–124.9] | N/A | 205.5 | N/A | 18 |
| 42 → 17 | WebLLM | 37.5 [37.1–37.9] | 130.1 [124.0–132.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 123.7 [123.4–124.7] | 100.3 [98.6–101.5] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 222.0 [217.4–235.2] | 122.3 [106.1–125.5] | N/A | 205 | N/A | 17 |
| 225 → 17 | WebLLM | 92.2 [91.9–92.4] | 88.5 [85.8–89.6] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 29.8 [29.5–29.9] | 124.2 [122.9–126.6] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 115.2 [114.8–132.5] | 122.7 [115.8–126.0] | N/A | 589 | N/A | 50 |
| 42 → 49 | WebLLM | 37.5 [37.1–37.8] | 125.4 [117.8–129.8] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-25T04:28:34.031Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.6 [2.5–2.6] | 2402.7 [2386.6–2418.7] | 2405.2 [2389.2–2421.3] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.0 [3.0–3.0] | 2423.8 [2407.2–2440.4] | 2426.8 [2410.2–2443.4] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 38.9 [37.9–39.9] | 2344.1 [2340.8–2347.5] | 2383.0 [2380.6–2385.4] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 46.7 [46.6–47.2] | 46.7 [46.6–47.2] | 81.5 [80.4–83.4] | 1.00× | 243.0 [238.4–245.8] | 1.00× |
| 42 → 17 | wllama | N/A | 235.2 [217.3–285.8] | N/A | N/A | 426.8 [394.7–506.7] | 0.57× |
| 42 → 17 | WebLLM | 64.1 [63.9–67.9] | 64.1 [63.9–67.9] | 86.7 [84.4–88.6] | 1.06× | 248.6 [244.5–257.4] | 0.98× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 202.7 [201.1–205.3] | 202.7 [201.1–205.3] | 66.8 [65.9–67.2] | 1.00× | 442.1 [440.7–446.6] | 1.00× |
| 225 → 17 | wllama | N/A | 519.5 [464.3–587.6] | N/A | N/A | 724.0 [646.7–822.4] | 0.61× |
| 225 → 17 | WebLLM | 179.8 [178.3–210.2] | 179.8 [178.3–210.2] | 62.6 [52.5–63.6] | 0.94× | 435.1 [429.9–512.0] | 1.02× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 46.7 [46.0–47.6] | 46.7 [46.0–47.6] | 79.6 [79.0–82.0] | 1.00× | 649.9 [632.2–654.3] | 1.00× |
| 42 → 49 | wllama | N/A | 238.3 [217.4–281.7] | N/A | N/A | 844.4 [793.9–941.3] | 0.77× |
| 42 → 49 | WebLLM | 64.5 [63.7–74.0] | 64.5 [63.7–74.0] | 83.8 [79.5–84.8] | 1.05× | 637.0 [630.1–677.6] | 1.02× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 46.5 [46.3–47.0] | 81.5 [80.4–83.4] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 216.9 [204.8–260.4] | 78.7 [67.7–84.6] | N/A | 256.5 | N/A | 18 |
| 42 → 17 | WebLLM | 64.0 [63.8–67.8] | 87.0 [84.6–88.9] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 202.1 [200.5–204.7] | 66.8 [65.9–67.2] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 495.1 [449.2–569.5] | 73.4 [63.6–81.7] | N/A | 256.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 179.7 [178.2–210.1] | 62.7 [52.6–63.7] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 46.5 [45.8–47.3] | 79.6 [79.0–82.0] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 219.8 [204.2–256.2] | 76.9 [71.2–82.2] | N/A | 735.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 64.4 [63.6–74.0] | 84.1 [79.7–85.0] | 8 | 392 | 1 | 49 |
