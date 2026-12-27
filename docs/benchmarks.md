# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-27T07-43-00.402Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `995543c352b564478b64715d455e0531f3723b90`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 280.5 [269.8–306.0] | 217.3 [200.6–225.3] | 76.7 [45.5–79.0] | N/A |
| 1.5B | 161.1 [157.0–170.2] | 133.1 [110.7–136.2] | N/A | N/A |
| 3B | 100.7 [100.2–104.4] | 89.0 [86.8–89.9] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.29×, 1.5B 1.21×, 3B 1.13×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.65×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 2.70× | 2.70× | 0.57× | 1.89× |
| 1.5B | 42 → 17 | wllama | N/A | 2.23× | N/A | 1.86× |
| 1.5B | 42 → 17 | WebLLM | 2.11× | 2.11× | 0.61× | 1.73× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.53× | 2.53× | 0.67× | 1.87× |
| 1.5B | 225 → 17 | wllama | N/A | 2.52× | N/A | 2.10× |
| 1.5B | 225 → 17 | WebLLM | 2.48× | 2.48× | 0.54× | 2.03× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.64× | 2.65× | 0.60× | 1.72× |
| 1.5B | 42 → 49 | wllama | N/A | 2.11× | N/A | 1.69× |
| 1.5B | 42 → 49 | WebLLM | 2.11× | 2.11× | 0.62× | 1.66× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 3.78× | 3.78× | 0.36× | 2.94× |
| 3B | 42 → 17 | wllama | N/A | 3.85× | N/A | 3.03× |
| 3B | 42 → 17 | WebLLM | 3.62× | 3.62× | 0.41× | 2.67× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 3.50× | 3.50× | 0.44× | 2.72× |
| 3B | 225 → 17 | wllama | N/A | 4.91× | N/A | 3.80× |
| 3B | 225 → 17 | WebLLM | 4.82× | 4.82× | 0.38× | 3.25× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 3.74× | 3.74× | 0.38× | 2.69× |
| 3B | 42 → 49 | wllama | N/A | 3.88× | N/A | 2.68× |
| 3B | 42 → 49 | WebLLM | 3.59× | 3.59× | 0.41× | 2.53× |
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

2026-12-27T07:40:58.259Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.0 [2.5–3.4] | 625.7 [621.7–629.7] | 628.7 [625.1–632.2] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.8 [3.1–4.6] | 676.0 [660.7–691.3] | 679.8 [665.3–694.3] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 38.7 [38.3–39.1] | 636.3 [627.6–645.1] | 675.0 [665.9–684.2] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 16.3 [15.5–17.2] | 1697.2 [1689.0–1705.4] | 1713.5 [1704.4–1722.6] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.4 [10.1–10.8] | 10.4 [10.1–10.8] | 280.5 [269.8–306.0] | 1.00× | 67.4 [62.4–70.1] | 1.00× |
| 42 → 17 | wllama | N/A | 59.1 [56.3–60.9] | N/A | N/A | 134.6 [131.2–147.9] | 0.50× |
| 42 → 17 | WebLLM | 17.7 [17.6–18.0] | 17.7 [17.6–18.0] | 217.3 [200.6–225.3] | 0.77× | 91.3 [88.9–97.5] | 0.74× |
| 42 → 17 | Transformers.js | 37.5 [37.1–38.2] | 64.2 [62.7–65.5] | 76.7 [45.5–79.0] | 0.27× | 246.1 [241.0–389.3] | 0.27× |
| 225 → 17 | Soku | 48.6 [46.4–49.2] | 48.6 [46.4–49.2] | 181.9 [181.1–191.3] | 1.00× | 136.4 [130.1–137.5] | 1.00× |
| 225 → 17 | wllama | N/A | 92.6 [90.7–95.2] | N/A | N/A | 168.1 [166.9–171.2] | 0.81× |
| 225 → 17 | WebLLM | 37.1 [37.0–37.3] | 37.1 [37.0–37.3] | 168.2 [163.6–174.2] | 0.92× | 132.2 [128.9–134.8] | 1.03× |
| 225 → 17 | Transformers.js | 90.8 [90.3–92.3] | 117.6 [115.4–119.8] | 77.1 [76.0–80.5] | 0.42× | 299.0 [289.7–301.1] | 0.46× |
| 42 → 49 | Soku | 10.5 [10.1–10.8] | 10.5 [10.1–10.8] | 259.6 [258.2–272.6] | 1.00× | 195.4 [186.2–196.4] | 1.00× |
| 42 → 49 | wllama | N/A | 58.8 [56.1–60.0] | N/A | N/A | 297.0 [289.3–323.5] | 0.66× |
| 42 → 49 | WebLLM | 17.8 [17.5–17.9] | 17.8 [17.5–17.9] | 210.6 [206.6–215.0] | 0.81× | 245.6 [240.8–250.1] | 0.80× |
| 42 → 49 | Transformers.js | 37.3 [37.0–37.5] | 63.3 [62.0–70.8] | 77.4 [63.4–79.4] | 0.30× | 657.8 [642.3–794.2] | 0.30× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.3 [9.9–10.5] | 280.5 [269.7–305.9] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 50.4 [49.5–50.8] | 197.8 [171.3–205.6] | N/A | 172 | N/A | 18 |
| 42 → 17 | WebLLM | 17.6 [17.5–17.9] | 218.1 [201.4–226.5] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 48.1 [46.0–48.8] | 181.9 [181.1–191.3] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 82.8 [82.1–87.8] | 195.7 [190.7–204.6] | N/A | 171.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 37.0 [36.9–37.2] | 168.7 [164.5–175.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.4 [9.9–10.6] | 259.6 [258.2–272.5] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 50.2 [49.3–50.7] | 196.9 [177.7–203.6] | N/A | 491 | N/A | 50 |
| 42 → 49 | WebLLM | 17.7 [17.5–17.8] | 211.6 [207.8–216.0] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-27T07:41:45.201Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.6 [2.6–2.7] | 1327.3 [1303.9–1350.6] | 1329.9 [1306.5–1353.3] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.0 [3.0–3.1] | 1224.9 [1191.5–1258.3] | 1227.9 [1194.6–1261.3] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 37.6 [37.5–37.7] | 1244.4 [1223.7–1265.1] | 1282.0 [1261.4–1302.6] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 16.6 [15.9–17.3] | 2178.6 [2150.9–2206.4] | 2195.3 [2166.8–2223.7] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.1 [27.6–29.1] | 28.1 [27.6–29.1] | 161.1 [157.0–170.2] | 1.00× | 127.7 [121.6–130.0] | 1.00× |
| 42 → 17 | wllama | N/A | 131.7 [123.7–133.6] | N/A | N/A | 250.4 [240.6–257.8] | 0.51× |
| 42 → 17 | WebLLM | 37.2 [36.8–37.9] | 37.2 [36.8–37.9] | 133.1 [110.7–136.2] | 0.83× | 157.5 [155.4–181.8] | 0.81× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 122.8 [122.1–123.7] | 122.8 [122.1–123.7] | 121.2 [120.6–125.1] | 1.00× | 254.9 [250.0–256.0] | 1.00× |
| 225 → 17 | wllama | N/A | 233.6 [226.9–236.0] | N/A | N/A | 353.2 [343.0–364.7] | 0.72× |
| 225 → 17 | WebLLM | 92.0 [91.7–93.1] | 92.0 [91.7–93.1] | 91.2 [88.0–94.6] | 0.75× | 268.1 [261.0–274.0] | 0.95× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 27.8 [27.7–28.2] | 27.8 [27.7–28.2] | 156.1 [155.6–160.5] | 1.00× | 335.3 [326.9–336.3] | 1.00× |
| 42 → 49 | wllama | N/A | 124.1 [123.8–131.8] | N/A | N/A | 502.2 [493.4–532.3] | 0.67× |
| 42 → 49 | WebLLM | 37.5 [36.8–38.2] | 37.5 [36.8–38.2] | 130.0 [121.4–132.5] | 0.83× | 406.9 [399.0–433.4] | 0.82× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.0 [27.5–28.9] | 161.1 [157.0–170.2] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 115.4 [115.0–115.8] | 126.3 [113.0–128.7] | N/A | 206 | N/A | 18 |
| 42 → 17 | WebLLM | 37.2 [36.8–37.9] | 133.6 [111.2–136.8] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 122.4 [121.7–123.2] | 121.2 [120.6–125.1] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 217.7 [217.1–219.3] | 125.6 [114.0–129.6] | N/A | 206 | N/A | 18 |
| 225 → 17 | WebLLM | 91.9 [91.6–93.0] | 91.4 [88.3–94.8] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 27.6 [27.5–28.0] | 156.1 [155.5–160.5] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 115.4 [114.8–115.7] | 124.3 [117.2–127.2] | N/A | 588 | N/A | 49 |
| 42 → 49 | WebLLM | 37.4 [36.7–38.1] | 130.5 [121.8–132.9] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-27T07:43:00.402Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.7 [2.6–2.8] | 2348.4 [2308.2–2388.6] | 2351.1 [2310.8–2391.4] | 2,045,581,832 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.1 [2.9–3.3] | 2398.0 [2378.2–2417.9] | 2401.2 [2381.5–2420.8] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 37.1 [36.7–37.5] | 2261.6 [2244.8–2278.5] | 2298.7 [2282.3–2315.2] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 39.4 [39.0–40.1] | 39.4 [39.0–40.1] | 100.7 [100.2–104.4] | 1.00× | 198.3 [192.3–199.3] | 1.00× |
| 42 → 17 | wllama | N/A | 227.3 [220.6–229.3] | N/A | N/A | 407.5 [400.0–412.7] | 0.49× |
| 42 → 17 | WebLLM | 64.0 [63.8–64.7] | 64.0 [63.8–64.7] | 89.0 [86.8–89.9] | 0.88× | 243.8 [241.9–248.3] | 0.81× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 169.9 [169.5–170.5] | 169.9 [169.5–170.5] | 79.6 [78.5–81.0] | 1.00× | 370.7 [367.3–373.2] | 1.00× |
| 225 → 17 | wllama | N/A | 454.3 [447.6–460.8] | N/A | N/A | 639.0 [628.8–643.7] | 0.58× |
| 225 → 17 | WebLLM | 178.8 [177.5–179.6] | 178.8 [177.5–179.6] | 64.0 [63.7–64.7] | 0.80× | 429.1 [424.8–430.0] | 0.86× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 39.3 [39.0–39.8] | 39.3 [39.0–39.8] | 98.8 [98.1–99.9] | 1.00× | 525.4 [519.3–528.9] | 1.00× |
| 42 → 49 | wllama | N/A | 227.8 [217.3–230.7] | N/A | N/A | 796.0 [781.3–806.8] | 0.66× |
| 42 → 49 | WebLLM | 63.7 [63.5–64.2] | 63.7 [63.5–64.2] | 86.2 [85.4–86.7] | 0.87× | 620.7 [618.1–625.7] | 0.85× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 39.2 [38.9–39.8] | 100.7 [100.2–104.4] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 205.9 [204.2–207.7] | 83.4 [80.6–83.8] | N/A | 256 | N/A | 18 |
| 42 → 17 | WebLLM | 63.9 [63.7–64.6] | 89.2 [87.0–90.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 169.4 [169.0–169.8] | 79.6 [78.5–81.0] | 2 | 18 | 1 | 17 |
| 225 → 17 | wllama | 436.6 [433.4–439.8] | 81.7 [79.4–83.6] | N/A | 256.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 178.7 [177.4–179.5] | 64.1 [63.8–64.8] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 39.1 [38.9–39.6] | 98.8 [98.1–100.0] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 206.4 [204.7–207.7] | 82.7 [80.8–83.3] | N/A | 736.5 | N/A | 50 |
| 42 → 49 | WebLLM | 63.6 [63.5–64.2] | 86.5 [85.7–86.8] | 8 | 392 | 1 | 49 |
