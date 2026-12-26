# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-26T15-26-38.980Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `b57edcab5989d9704588d492c11a2bec0bf35113`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 281.5 [261.2–303.0] | 213.3 [184.2–222.4] | 75.3 [46.9–78.0] | N/A |
| 1.5B | 164.0 [159.6–168.2] | 129.5 [109.4–133.6] | N/A | N/A |
| 3B | 100.8 [97.4–102.6] | 85.8 [83.0–87.8] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.32×, 1.5B 1.27×, 3B 1.17×.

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
| 1.5B | 42 → 17 | Soku | 2.60× | 2.60× | 0.58× | 1.86× |
| 1.5B | 42 → 17 | wllama | N/A | 2.25× | N/A | 1.93× |
| 1.5B | 42 → 17 | WebLLM | 2.12× | 2.12× | 0.61× | 1.73× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.52× | 2.52× | 0.68× | 1.84× |
| 1.5B | 225 → 17 | wllama | N/A | 2.55× | N/A | 2.14× |
| 1.5B | 225 → 17 | WebLLM | 2.48× | 2.48× | 0.52× | 2.07× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.58× | 2.58× | 0.59× | 1.76× |
| 1.5B | 42 → 49 | wllama | N/A | 2.29× | N/A | 1.75× |
| 1.5B | 42 → 49 | WebLLM | 2.10× | 2.10× | 0.59× | 1.72× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 3.61× | 3.61× | 0.36× | 2.93× |
| 3B | 42 → 17 | wllama | N/A | 3.87× | N/A | 3.04× |
| 3B | 42 → 17 | WebLLM | 3.62× | 3.62× | 0.40× | 2.69× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 3.72× | 3.72× | 0.44× | 2.77× |
| 3B | 225 → 17 | wllama | N/A | 4.91× | N/A | 3.79× |
| 3B | 225 → 17 | WebLLM | 4.80× | 4.80× | 0.37× | 3.30× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 3.62× | 3.62× | 0.37× | 2.78× |
| 3B | 42 → 49 | wllama | N/A | 3.99× | N/A | 2.70× |
| 3B | 42 → 49 | WebLLM | 3.60× | 3.60× | 0.40× | 2.55× |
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

2026-12-26T15:24:31.646Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.0 [2.9–3.1] | 631.1 [626.5–635.6] | 634.1 [629.5–638.7] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 4.8 [3.1–6.6] | 936.0 [708.8–1163.2] | 940.8 [711.9–1169.8] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 37.8 [37.3–38.4] | 666.5 [658.2–674.7] | 704.3 [696.6–712.0] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 16.3 [15.8–16.7] | 2099.5 [1796.9–2402.1] | 2115.8 [1813.7–2417.9] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.9 [10.3–11.1] | 10.9 [10.3–11.1] | 281.5 [261.2–303.0] | 1.00× | 67.7 [63.1–72.4] | 1.00× |
| 42 → 17 | wllama | N/A | 58.8 [55.9–61.3] | N/A | N/A | 135.0 [130.4–148.1] | 0.50× |
| 42 → 17 | WebLLM | 17.8 [17.4–19.1] | 17.8 [17.4–19.1] | 213.3 [184.2–222.4] | 0.76× | 93.1 [89.4–106.0] | 0.73× |
| 42 → 17 | Transformers.js | 38.1 [37.3–39.1] | 64.5 [63.2–66.8] | 75.3 [46.9–78.0] | 0.27× | 251.0 [242.7–378.9] | 0.27× |
| 225 → 17 | Soku | 48.6 [47.6–48.9] | 48.6 [47.6–49.0] | 178.9 [172.3–188.1] | 1.00× | 138.1 [132.7–141.8] | 1.00× |
| 225 → 17 | wllama | N/A | 91.8 [88.6–97.8] | N/A | N/A | 168.3 [162.8–196.1] | 0.82× |
| 225 → 17 | WebLLM | 37.3 [37.0–37.9] | 37.3 [37.0–37.9] | 168.4 [144.6–174.1] | 0.94× | 132.3 [129.1–148.5] | 1.04× |
| 225 → 17 | Transformers.js | 93.0 [91.7–100.7] | 119.9 [118.1–145.9] | 75.0 [44.9–76.8] | 0.42× | 305.9 [301.0–457.4] | 0.45× |
| 42 → 49 | Soku | 10.9 [10.2–11.1] | 10.9 [10.2–11.1] | 268.7 [251.1–277.7] | 1.00× | 189.5 [183.8–202.2] | 1.00× |
| 42 → 49 | wllama | N/A | 57.1 [55.8–60.9] | N/A | N/A | 296.0 [288.9–330.3] | 0.64× |
| 42 → 49 | WebLLM | 17.8 [17.4–18.3] | 17.8 [17.4–18.3] | 209.1 [187.5–219.1] | 0.78× | 247.4 [236.5–274.1] | 0.77× |
| 42 → 49 | Transformers.js | 37.9 [37.4–39.7] | 64.1 [63.2–66.4] | 76.3 [74.5–76.9] | 0.28× | 668.3 [662.3–682.1] | 0.28× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.6 [10.1–10.9] | 281.5 [261.2–303.0] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 50.1 [49.5–51.3] | 195.7 [169.6–200.9] | N/A | 171.5 | N/A | 18 |
| 42 → 17 | WebLLM | 17.7 [17.3–19.0] | 215.9 [187.1–223.7] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 48.1 [47.1–48.4] | 178.9 [172.3–188.1] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 83.0 [82.2–90.5] | 196.0 [142.8–202.3] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 37.2 [36.9–37.8] | 169.9 [146.4–175.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.7 [10.0–10.9] | 268.7 [251.1–277.7] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 50.7 [49.7–51.2] | 196.4 [174.5–201.7] | N/A | 490 | N/A | 49 |
| 42 → 49 | WebLLM | 17.7 [17.3–18.2] | 211.5 [190.6–220.6] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-26T15:25:21.673Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.8 [2.5–3.1] | 1350.0 [1310.6–1389.4] | 1352.8 [1313.0–1392.5] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.0 [3.0–3.1] | 1311.3 [1307.7–1314.9] | 1314.3 [1310.7–1317.9] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 37.3 [37.2–37.4] | 1315.5 [1311.3–1319.7] | 1352.8 [1348.5–1357.0] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 15.2 [14.7–15.6] | 2400.5 [2379.2–2421.7] | 2415.6 [2394.9–2436.4] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.3 [27.9–28.4] | 28.3 [27.9–28.4] | 164.0 [159.6–168.2] | 1.00× | 125.9 [123.4–128.7] | 1.00× |
| 42 → 17 | wllama | N/A | 132.3 [124.0–137.8] | N/A | N/A | 260.7 [242.5–271.1] | 0.48× |
| 42 → 17 | WebLLM | 37.7 [37.0–38.0] | 37.7 [37.0–38.0] | 129.5 [109.4–133.6] | 0.79× | 161.4 [157.5–184.1] | 0.78× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 122.6 [121.7–123.2] | 122.6 [121.7–123.2] | 121.1 [118.9–123.6] | 1.00× | 254.5 [252.3–257.2] | 1.00× |
| 225 → 17 | wllama | N/A | 234.5 [228.3–244.3] | N/A | N/A | 359.6 [348.2–368.0] | 0.71× |
| 225 → 17 | WebLLM | 92.5 [92.1–93.0] | 92.5 [92.1–93.0] | 87.9 [86.4–89.5] | 0.73× | 274.2 [271.5–277.9] | 0.93× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 28.2 [27.9–28.6] | 28.2 [27.9–28.6] | 157.5 [154.2–161.4] | 1.00× | 332.7 [325.9–339.5] | 1.00× |
| 42 → 49 | wllama | N/A | 130.7 [125.5–132.7] | N/A | N/A | 517.8 [495.5–534.1] | 0.64× |
| 42 → 49 | WebLLM | 37.4 [37.0–38.5] | 37.4 [37.0–38.5] | 123.5 [117.0–128.1] | 0.78× | 426.0 [412.2–447.3] | 0.78× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.0 [27.6–28.2] | 164.0 [159.6–168.2] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 115.2 [114.7–121.4] | 121.5 [109.6–126.4] | N/A | 206 | N/A | 18 |
| 42 → 17 | WebLLM | 37.6 [36.9–37.9] | 130.3 [110.3–134.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 122.1 [121.2–122.7] | 121.1 [118.9–123.6] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 219.1 [217.7–228.3] | 121.9 [109.7–125.6] | N/A | 206 | N/A | 18 |
| 225 → 17 | WebLLM | 92.4 [92.0–92.9] | 88.4 [86.8–90.0] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 28.0 [27.7–28.4] | 157.5 [154.2–161.4] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 115.4 [115.1–118.9] | 121.7 [116.8–128.4] | N/A | 589.5 | N/A | 50 |
| 42 → 49 | WebLLM | 37.3 [36.9–38.3] | 124.5 [117.5–128.6] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-26T15:26:38.980Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.6 [2.5–2.8] | 2483.0 [2454.8–2511.3] | 2485.7 [2457.3–2514.0] | 2,038,274,312 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 5.1 [3.7–6.5] | 3123.8 [2490.6–3756.9] | 3128.9 [2494.3–3763.5] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 38.0 [37.8–38.3] | 2311.6 [2296.4–2326.8] | 2349.7 [2334.2–2365.1] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 39.2 [39.1–39.9] | 39.2 [39.1–39.9] | 100.8 [97.4–102.6] | 1.00× | 198.0 [195.2–203.6] | 1.00× |
| 42 → 17 | wllama | N/A | 227.5 [218.4–229.8] | N/A | N/A | 411.0 [408.5–422.7] | 0.48× |
| 42 → 17 | WebLLM | 64.3 [63.8–68.7] | 64.3 [63.8–68.7] | 85.8 [83.0–87.8] | 0.85× | 250.6 [246.0–259.2] | 0.79× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 181.0 [180.5–181.5] | 181.0 [180.5–181.5] | 79.2 [77.1–80.1] | 1.00× | 383.1 [380.5–389.1] | 1.00× |
| 225 → 17 | wllama | N/A | 451.0 [448.2–470.4] | N/A | N/A | 637.1 [624.9–663.0] | 0.60× |
| 225 → 17 | WebLLM | 178.8 [178.1–205.8] | 178.8 [178.1–205.8] | 61.9 [56.8–63.5] | 0.78× | 437.1 [430.0–487.4] | 0.88× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 39.6 [39.3–40.4] | 39.6 [39.3–40.4] | 98.4 [95.8–99.2] | 1.00× | 527.2 [523.1–541.7] | 1.00× |
| 42 → 49 | wllama | N/A | 227.9 [218.4–229.7] | N/A | N/A | 799.6 [792.2–806.7] | 0.66× |
| 42 → 49 | WebLLM | 64.1 [63.6–66.8] | 64.1 [63.6–66.8] | 84.7 [79.6–85.2] | 0.86× | 630.7 [627.3–668.2] | 0.84× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 39.0 [38.9–39.7] | 100.8 [97.4–102.6] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 205.4 [204.1–207.1] | 80.9 [77.6–82.9] | N/A | 256 | N/A | 18 |
| 42 → 17 | WebLLM | 64.2 [63.7–68.6] | 86.3 [83.6–88.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 180.4 [179.9–180.8] | 79.2 [77.1–80.1] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 435.5 [433.8–448.0] | 80.9 [77.9–84.5] | N/A | 256 | N/A | 17 |
| 225 → 17 | WebLLM | 178.6 [177.9–205.7] | 62.2 [57.1–63.7] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 39.4 [39.1–40.1] | 98.4 [95.8–99.2] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 205.6 [204.6–206.7] | 82.1 [80.8–82.9] | N/A | 736.5 | N/A | 50 |
| 42 → 49 | WebLLM | 64.0 [63.5–66.7] | 85.1 [80.3–85.7] | 8 | 392 | 1 | 49 |
