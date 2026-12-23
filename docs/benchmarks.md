# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-23T10-27-33.357Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `fb24b186ec25c587b2eec0c205a776ad0152b896`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 301.3 [295.8–303.4] | 214.9 [200.1–222.8] | 77.8 [74.2–82.2] | N/A |
| 1.5B | 116.0 [113.0–118.0] | 132.9 [128.6–136.3] | N/A | N/A |
| 3B | 82.6 [81.1–84.4] | 88.7 [85.9–89.5] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.40×, 1.5B 0.87×, 3B 0.93×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.87×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 3.22× | 3.22× | 0.38× | 2.71× |
| 1.5B | 42 → 17 | wllama | N/A | 2.23× | N/A | 1.97× |
| 1.5B | 42 → 17 | WebLLM | 2.10× | 2.10× | 0.62× | 1.71× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 3.07× | 3.07× | 0.48× | 2.44× |
| 1.5B | 225 → 17 | wllama | N/A | 2.63× | N/A | 2.19× |
| 1.5B | 225 → 17 | WebLLM | 2.47× | 2.47× | 0.53× | 2.06× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 3.24× | 3.24× | 0.40× | 2.56× |
| 1.5B | 42 → 49 | wllama | N/A | 2.15× | N/A | 1.68× |
| 1.5B | 42 → 49 | WebLLM | 2.09× | 2.09× | 0.59× | 1.71× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 4.95× | 4.95× | 0.27× | 3.88× |
| 3B | 42 → 17 | wllama | N/A | 3.98× | N/A | 3.19× |
| 3B | 42 → 17 | WebLLM | 3.62× | 3.62× | 0.41× | 2.66× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 4.90× | 4.90× | 0.35× | 3.61× |
| 3B | 225 → 17 | wllama | N/A | 5.85× | N/A | 4.40× |
| 3B | 225 → 17 | WebLLM | 4.83× | 4.83× | 0.37× | 3.32× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 5.02× | 5.02× | 0.28× | 3.63× |
| 3B | 42 → 49 | wllama | N/A | 3.95× | N/A | 2.80× |
| 3B | 42 → 49 | WebLLM | 3.61× | 3.62× | 0.40× | 2.56× |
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

2026-12-23T10:25:25.111Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.7 [2.6–2.8] | 735.2 [692.0–778.4] | 737.9 [694.5–781.2] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.3 [3.2–3.3] | 688.9 [677.2–700.6] | 692.2 [680.5–703.8] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 40.0 [37.3–42.8] | 697.4 [680.4–714.3] | 737.4 [717.7–757.1] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 15.4 [15.2–15.5] | 1816.7 [1805.6–1827.8] | 1832.1 [1821.1–1843.0] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.7 [10.1–10.8] | 10.7 [10.1–10.8] | 301.3 [295.8–303.4] | 1.00× | 63.8 [62.8–64.6] | 1.00× |
| 42 → 17 | wllama | N/A | 59.2 [55.3–60.4] | N/A | N/A | 134.8 [127.5–138.6] | 0.47× |
| 42 → 17 | WebLLM | 17.7 [17.4–18.0] | 17.7 [17.4–18.0] | 214.9 [200.1–222.8] | 0.71× | 92.1 [89.3–98.0] | 0.69× |
| 42 → 17 | Transformers.js | 37.6 [37.0–38.1] | 64.3 [63.4–65.7] | 77.8 [74.2–82.2] | 0.26× | 243.2 [232.7–253.9] | 0.26× |
| 225 → 17 | Soku | 47.8 [47.3–48.7] | 47.8 [47.3–48.7] | 190.8 [188.4–191.5] | 1.00× | 131.7 [131.1–133.5] | 1.00× |
| 225 → 17 | wllama | N/A | 90.1 [88.9–93.8] | N/A | N/A | 166.9 [161.2–206.8] | 0.79× |
| 225 → 17 | WebLLM | 37.3 [37.1–37.6] | 37.3 [37.1–37.6] | 170.7 [152.6–173.5] | 0.89× | 131.0 [129.3–142.4] | 1.01× |
| 225 → 17 | Transformers.js | 91.3 [90.5–92.5] | 118.0 [116.1–119.8] | 76.4 [48.5–78.4] | 0.40× | 301.1 [294.6–421.5] | 0.44× |
| 42 → 49 | Soku | 10.6 [10.1–10.9] | 10.6 [10.1–10.9] | 286.8 [281.7–288.1] | 1.00× | 178.0 [176.7–181.3] | 1.00× |
| 42 → 49 | wllama | N/A | 59.0 [55.9–60.9] | N/A | N/A | 298.1 [284.3–328.2] | 0.60× |
| 42 → 49 | WebLLM | 17.8 [17.5–18.3] | 17.8 [17.5–18.3] | 211.2 [187.9–218.1] | 0.74× | 245.1 [237.6–273.8] | 0.73× |
| 42 → 49 | Transformers.js | 37.5 [37.0–38.1] | 64.0 [61.9–72.8] | 77.2 [63.8–79.0] | 0.27× | 660.0 [645.1–790.0] | 0.27× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.5 [9.9–10.6] | 301.3 [295.8–303.4] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 50.0 [49.5–50.9] | 198.1 [191.0–207.1] | N/A | 171.5 | N/A | 18 |
| 42 → 17 | WebLLM | 17.6 [17.4–17.9] | 216.8 [202.7–223.9] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 47.2 [46.8–48.2] | 190.8 [188.3–191.4] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 82.5 [82.1–82.9] | 195.7 [134.0–206.8] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 37.2 [37.0–37.5] | 171.9 [153.9–174.5] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.4 [9.9–10.7] | 286.8 [281.7–288.1] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 49.6 [49.4–50.5] | 196.4 [174.9–207.4] | N/A | 491.5 | N/A | 50 |
| 42 → 49 | WebLLM | 17.7 [17.4–18.2] | 213.2 [189.9–219.4] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-23T10:26:12.895Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.9 [2.8–3.0] | 1629.6 [1604.3–1654.9] | 1632.5 [1607.3–1657.7] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.1 [3.0–3.1] | 1281.2 [1261.4–1300.9] | 1284.2 [1264.5–1304.0] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 37.1 [36.9–37.4] | 1325.2 [1243.6–1406.8] | 1362.4 [1280.5–1444.2] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 16.7 [16.1–17.3] | 2430.6 [2208.2–2653.0] | 2447.3 [2225.5–2669.2] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 34.3 [33.8–34.7] | 34.3 [33.8–34.7] | 116.0 [113.0–118.0] | 1.00× | 172.7 [169.3–175.9] | 1.00× |
| 42 → 17 | wllama | N/A | 132.3 [124.5–145.4] | N/A | N/A | 265.3 [247.4–274.7] | 0.65× |
| 42 → 17 | WebLLM | 37.2 [36.8–37.6] | 37.2 [36.8–37.6] | 132.9 [128.6–136.3] | 1.15× | 157.5 [155.0–161.7] | 1.10× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 146.8 [139.5–148.9] | 146.8 [139.5–148.9] | 91.5 [90.2–92.5] | 1.00× | 321.6 [316.8–324.5] | 1.00× |
| 225 → 17 | wllama | N/A | 237.1 [227.3–263.0] | N/A | N/A | 365.5 [345.1–393.9] | 0.88× |
| 225 → 17 | WebLLM | 92.2 [91.9–92.9] | 92.2 [91.9–93.0] | 89.8 [85.7–91.1] | 0.98× | 270.5 [267.8–278.8] | 1.19× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 34.3 [32.9–34.8] | 34.3 [32.9–34.8] | 114.0 [110.5–117.3] | 1.00× | 455.4 [442.0–468.8] | 1.00× |
| 42 → 49 | wllama | N/A | 126.9 [123.7–142.5] | N/A | N/A | 500.8 [487.2–544.1] | 0.91× |
| 42 → 49 | WebLLM | 37.2 [36.8–37.5] | 37.2 [36.8–37.5] | 125.4 [118.4–128.8] | 1.10× | 420.2 [409.8–442.7] | 1.08× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 34.1 [33.5–34.5] | 116.0 [113.0–118.0] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 117.0 [115.0–128.7] | 116.7 [106.7–128.8] | N/A | 206 | N/A | 18 |
| 42 → 17 | WebLLM | 37.1 [36.8–37.6] | 133.8 [129.6–136.6] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 146.2 [138.8–148.3] | 91.5 [90.2–92.5] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 221.4 [217.4–245.7] | 117.8 [110.1–127.7] | N/A | 206 | N/A | 18 |
| 225 → 17 | WebLLM | 92.1 [91.8–92.8] | 90.1 [85.9–91.5] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 34.1 [32.6–34.6] | 114.0 [110.5–117.3] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 117.4 [114.6–126.3] | 125.4 [117.0–129.2] | N/A | 588 | N/A | 49 |
| 42 → 49 | WebLLM | 37.1 [36.8–37.5] | 126.2 [119.0–129.5] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-23T10:27:33.357Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.4 [2.3–2.5] | 2491.3 [2377.0–2605.7] | 2493.7 [2379.5–2608.0] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.7 [3.1–4.4] | 3252.2 [2398.2–4106.2] | 3255.9 [2401.3–4110.6] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 38.1 [37.3–38.9] | 2511.0 [2316.2–2705.8] | 2549.2 [2353.5–2744.8] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 52.8 [51.9–54.5] | 52.8 [51.9–54.5] | 82.6 [81.1–84.4] | 1.00× | 247.7 [241.6–250.1] | 1.00× |
| 42 → 17 | wllama | N/A | 235.8 [224.8–304.9] | N/A | N/A | 430.4 [402.0–528.9] | 0.58× |
| 42 → 17 | WebLLM | 64.1 [63.9–64.4] | 64.2 [63.9–64.4] | 88.7 [85.9–89.5] | 1.07× | 244.6 [242.8–250.5] | 1.01× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 234.2 [228.7–239.9] | 234.2 [228.7–239.9] | 66.3 [65.9–69.3] | 1.00× | 476.1 [459.6–482.5] | 1.00× |
| 225 → 17 | wllama | N/A | 527.7 [447.6–621.1] | N/A | N/A | 735.1 [622.8–862.7] | 0.65× |
| 225 → 17 | WebLLM | 179.9 [179.5–183.8] | 179.9 [179.5–183.8] | 62.8 [61.6–63.9] | 0.95× | 435.0 [430.0–443.3] | 1.09× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 53.1 [52.0–54.8] | 53.1 [52.0–54.8] | 80.8 [80.2–82.4] | 1.00× | 647.1 [634.3–653.3] | 1.00× |
| 42 → 49 | wllama | N/A | 233.1 [218.3–283.1] | N/A | N/A | 833.7 [779.8–971.8] | 0.78× |
| 42 → 49 | WebLLM | 64.2 [63.8–64.5] | 64.2 [63.8–64.5] | 85.2 [82.5–86.7] | 1.05× | 628.1 [617.8–646.0] | 1.03× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 52.6 [51.7–54.2] | 82.6 [81.1–84.4] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 217.3 [205.1–277.6] | 76.8 [66.8–84.6] | N/A | 256.5 | N/A | 18 |
| 42 → 17 | WebLLM | 64.0 [63.8–64.3] | 89.0 [86.2–89.9] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 233.6 [228.1–239.4] | 66.3 [65.9–69.3] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 503.3 [433.7–595.0] | 73.3 [60.5–85.5] | N/A | 256.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 179.8 [179.4–183.7] | 63.1 [61.9–64.2] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 52.9 [51.8–54.5] | 80.8 [80.2–82.4] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 211.1 [205.7–256.4] | 78.3 [68.2–83.7] | N/A | 735.5 | N/A | 49.5 |
| 42 → 49 | WebLLM | 64.1 [63.7–64.3] | 85.6 [83.0–87.0] | 8 | 392 | 1 | 49 |
