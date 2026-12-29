# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-28T10-49-42.634Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md) · [Long contexts](long-context.md)

Measured Soku revision `b4a1029b772b613cd64f2650ea2b3a2cd575a5b7`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 296.5 [292.3–303.7] | 207.1 [197.6–215.5] | 75.7 [74.1–78.0] | N/A |
| 1.5B | 162.2 [156.1–167.7] | 126.6 [123.4–129.5] | N/A | N/A |
| 3B | 99.7 [96.9–102.2] | 87.1 [80.4–87.5] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.43×, 1.5B 1.28×, 3B 1.14×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.92×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 2.65× | 2.65× | 0.55× | 1.96× |
| 1.5B | 42 → 17 | wllama | N/A | 2.22× | N/A | 1.85× |
| 1.5B | 42 → 17 | WebLLM | 2.11× | 2.11× | 0.61× | 1.72× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.56× | 2.56× | 0.64× | 1.91× |
| 1.5B | 225 → 17 | wllama | N/A | 2.50× | N/A | 1.99× |
| 1.5B | 225 → 17 | WebLLM | 2.49× | 2.49× | 0.54× | 2.03× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.63× | 2.63× | 0.57× | 1.80× |
| 1.5B | 42 → 49 | wllama | N/A | 2.11× | N/A | 1.67× |
| 1.5B | 42 → 49 | WebLLM | 2.08× | 2.08× | 0.61× | 1.66× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 3.65× | 3.65× | 0.34× | 3.09× |
| 3B | 42 → 17 | wllama | N/A | 3.85× | N/A | 2.99× |
| 3B | 42 → 17 | WebLLM | 3.58× | 3.58× | 0.42× | 2.60× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 3.36× | 3.36× | 0.42× | 2.73× |
| 3B | 225 → 17 | wllama | N/A | 4.98× | N/A | 3.58× |
| 3B | 225 → 17 | WebLLM | 4.80× | 4.80× | 0.39× | 3.19× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 3.61× | 3.61× | 0.36× | 2.87× |
| 3B | 42 → 49 | wllama | N/A | 3.84× | N/A | 2.63× |
| 3B | 42 → 49 | WebLLM | 3.56× | 3.56× | 0.42× | 2.44× |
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

2026-12-28T10:47:34.953Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.3 [3.1–3.5] | 638.9 [620.0–657.8] | 642.2 [623.1–661.3] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 4.0 [3.7–4.3] | 769.3 [736.2–802.4] | 773.3 [740.5–806.1] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 39.5 [37.3–41.7] | 683.1 [651.3–714.8] | 722.6 [693.0–752.2] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 17.5 [16.2–18.9] | 1964.7 [1914.0–2015.5] | 1982.3 [1932.8–2031.7] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.7 [10.1–10.8] | 10.7 [10.1–10.8] | 296.5 [292.3–303.7] | 1.00× | 64.7 [63.3–65.5] | 1.00× |
| 42 → 17 | wllama | N/A | 59.0 [56.1–59.7] | N/A | N/A | 136.3 [134.2–154.7] | 0.47× |
| 42 → 17 | WebLLM | 17.9 [17.6–18.3] | 17.9 [17.6–18.3] | 207.1 [197.6–215.5] | 0.70× | 95.4 [92.0–99.3] | 0.68× |
| 42 → 17 | Transformers.js | 38.1 [37.4–41.5] | 65.0 [62.6–67.7] | 75.7 [74.1–78.0] | 0.26× | 250.5 [243.2–254.5] | 0.26× |
| 225 → 17 | Soku | 47.9 [47.2–48.7] | 47.9 [47.2–48.7] | 186.0 [178.5–190.6] | 1.00× | 134.0 [131.7–138.4] | 1.00× |
| 225 → 17 | wllama | N/A | 91.4 [89.7–103.3] | N/A | N/A | 177.4 [165.8–196.6] | 0.75× |
| 225 → 17 | WebLLM | 37.3 [37.2–37.4] | 37.3 [37.2–37.4] | 163.1 [158.2–170.6] | 0.88× | 135.5 [131.0–138.4] | 0.99× |
| 225 → 17 | Transformers.js | 93.2 [92.1–98.4] | 120.8 [117.8–144.2] | 75.1 [47.5–78.5] | 0.40× | 305.8 [296.1–435.4] | 0.44× |
| 42 → 49 | Soku | 10.8 [10.2–10.9] | 10.8 [10.2–10.9] | 274.7 [271.8–286.0] | 1.00× | 185.3 [178.0–187.4] | 1.00× |
| 42 → 49 | wllama | N/A | 59.2 [56.1–59.7] | N/A | N/A | 302.7 [297.2–306.1] | 0.61× |
| 42 → 49 | WebLLM | 18.0 [17.8–18.4] | 18.0 [17.9–18.5] | 199.3 [192.9–212.7] | 0.73× | 259.0 [243.6–267.1] | 0.72× |
| 42 → 49 | Transformers.js | 38.0 [37.7–38.5] | 65.5 [63.3–73.6] | 74.8 [61.4–77.6] | 0.27× | 679.5 [657.0–820.4] | 0.27× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.5 [9.9–10.6] | 296.5 [292.3–303.6] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 49.9 [49.6–50.1] | 192.0 [170.2–196.0] | N/A | 171 | N/A | 18 |
| 42 → 17 | WebLLM | 17.8 [17.5–18.2] | 209.8 [200.3–217.6] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 47.4 [46.7–48.1] | 186.0 [178.5–190.6] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 82.6 [82.3–96.0] | 188.3 [142.9–197.0] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 37.2 [37.1–37.3] | 164.8 [160.0–171.8] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.5 [10.0–10.7] | 274.7 [271.8–286.0] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 49.8 [49.6–50.0] | 192.7 [189.9–196.9] | N/A | 492 | N/A | 50 |
| 42 → 49 | WebLLM | 17.9 [17.8–18.4] | 202.1 [195.9–215.0] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-28T10:48:24.080Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.8 [2.6–2.9] | 1405.7 [1366.4–1444.9] | 1408.4 [1369.3–1447.6] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.2 [3.1–3.4] | 1325.5 [1322.0–1329.0] | 1328.7 [1325.1–1332.3] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 39.1 [38.9–39.3] | 1428.9 [1393.2–1464.6] | 1468.0 [1432.1–1503.8] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 16.0 [15.9–16.2] | 2496.3 [2431.2–2561.4] | 2512.3 [2447.1–2577.6] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.4 [27.8–28.5] | 28.4 [27.8–28.5] | 162.2 [156.1–167.7] | 1.00× | 127.0 [123.2–130.9] | 1.00× |
| 42 → 17 | wllama | N/A | 131.1 [124.5–133.0] | N/A | N/A | 251.8 [244.1–276.8] | 0.50× |
| 42 → 17 | WebLLM | 37.8 [37.2–38.4] | 37.8 [37.2–38.4] | 126.6 [123.4–129.5] | 0.78× | 164.2 [160.9–167.8] | 0.77× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 122.5 [122.3–123.0] | 122.5 [122.3–123.0] | 119.7 [118.7–121.3] | 1.00× | 256.1 [254.3–257.5] | 1.00× |
| 225 → 17 | wllama | N/A | 229.0 [228.2–234.8] | N/A | N/A | 353.9 [347.9–373.1] | 0.72× |
| 225 → 17 | WebLLM | 92.7 [92.1–92.9] | 92.7 [92.1–92.9] | 87.9 [87.5–89.6] | 0.73× | 274.6 [270.8–275.5] | 0.93× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 28.3 [27.9–28.6] | 28.3 [27.9–28.6] | 157.0 [152.1–160.9] | 1.00× | 334.1 [326.3–344.2] | 1.00× |
| 42 → 49 | wllama | N/A | 124.9 [124.2–131.7] | N/A | N/A | 505.7 [498.4–509.9] | 0.66× |
| 42 → 49 | WebLLM | 37.5 [37.2–37.7] | 37.5 [37.2–37.7] | 122.4 [119.2–124.9] | 0.78× | 429.5 [421.4–440.2] | 0.78× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.1 [27.6–28.2] | 162.2 [156.1–167.6] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 115.6 [115.3–116.0] | 124.1 [103.3–126.0] | N/A | 206 | N/A | 18 |
| 42 → 17 | WebLLM | 37.7 [37.1–38.3] | 127.7 [124.7–130.4] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 121.9 [121.7–122.4] | 119.7 [118.7–121.3] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 219.0 [218.3–220.2] | 123.7 [109.1–125.6] | N/A | 205 | N/A | 17 |
| 225 → 17 | WebLLM | 92.6 [92.1–92.8] | 88.4 [88.1–90.0] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 28.1 [27.7–28.3] | 157.0 [152.1–160.9] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 115.9 [115.4–116.4] | 123.8 [122.0–125.6] | N/A | 588 | N/A | 49 |
| 42 → 49 | WebLLM | 37.4 [37.2–37.6] | 123.6 [120.5–126.0] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-28T10:49:42.634Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.0 [3.0–3.0] | 2579.6 [2510.3–2648.8] | 2582.6 [2513.3–2651.8] | 2,045,581,840 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.8 [3.7–3.8] | 2624.8 [2455.0–2794.5] | 2628.5 [2458.7–2798.3] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 37.4 [37.2–37.6] | 2536.4 [2461.7–2611.2] | 2573.9 [2498.9–2648.8] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 39.0 [38.9–39.4] | 39.0 [38.9–39.4] | 99.7 [96.9–102.2] | 1.00× | 199.6 [195.4–204.5] | 1.00× |
| 42 → 17 | wllama | N/A | 227.2 [221.1–232.6] | N/A | N/A | 408.1 [403.2–422.1] | 0.49× |
| 42 → 17 | WebLLM | 64.2 [63.8–64.5] | 64.2 [63.8–64.5] | 87.1 [80.4–87.5] | 0.87× | 247.8 [246.7–262.8] | 0.81× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 160.8 [160.3–161.5] | 160.8 [160.3–161.5] | 78.2 [75.9–79.1] | 1.00× | 365.7 [362.8–372.3] | 1.00× |
| 225 → 17 | wllama | N/A | 454.9 [449.1–458.2] | N/A | N/A | 634.9 [625.9–645.1] | 0.58× |
| 225 → 17 | WebLLM | 179.0 [178.1–180.3] | 179.0 [178.1–180.3] | 63.1 [59.8–63.6] | 0.81× | 432.1 [430.3–447.5] | 0.85× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 38.9 [38.8–39.1] | 38.9 [38.8–39.1] | 97.6 [94.7–99.9] | 1.00× | 530.9 [519.3–545.4] | 1.00× |
| 42 → 49 | wllama | N/A | 227.4 [219.9–230.7] | N/A | N/A | 796.0 [784.8–802.7] | 0.67× |
| 42 → 49 | WebLLM | 64.1 [63.6–64.6] | 64.1 [63.7–64.6] | 84.4 [82.6–85.5] | 0.87× | 633.0 [625.1–645.6] | 0.84× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 38.8 [38.6–39.2] | 99.7 [96.9–102.2] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 207.6 [204.6–209.7] | 81.9 [79.0–83.9] | N/A | 256 | N/A | 18 |
| 42 → 17 | WebLLM | 64.1 [63.7–64.4] | 87.6 [80.8–88.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 160.2 [159.7–160.9] | 78.2 [75.9–79.1] | 2 | 18 | 1 | 17 |
| 225 → 17 | wllama | 436.7 [434.7–441.1] | 82.8 [79.1–84.4] | N/A | 256 | N/A | 17 |
| 225 → 17 | WebLLM | 179.0 [178.0–180.2] | 63.4 [60.0–63.9] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 38.6 [38.5–38.9] | 97.6 [94.7–99.9] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 207.5 [205.1–209.8] | 82.6 [81.0–83.5] | N/A | 737 | N/A | 50 |
| 42 → 49 | WebLLM | 64.0 [63.5–64.5] | 85.0 [83.2–86.1] | 8 | 392 | 1 | 49 |
