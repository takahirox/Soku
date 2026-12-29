# Browser inference benchmarks under contention

Excluded from the idle series. See [activity and interpretation](refine.md#browser-comparison).

Series 3 · [Raw JSON](evidence/refine/contended.json.gz) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `71ab18d97f94be9eb9f96a37799f73ee5b98bb1c`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 303.4 [295.7–305.3] | 225.3 [204.3–226.0] | 77.0 [74.4–79.4] | N/A |
| 1.5B | 148.0 [52.6–154.0] | 115.5 [77.0–133.4] | N/A | N/A |
| 3B | 63.1 [25.1–105.8] | 48.0 [35.6–64.1] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.35×, 1.5B 1.28×, 3B 1.31×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.94×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 3.12× | 3.12× | 0.49× | 2.22× |
| 1.5B | 42 → 17 | wllama | N/A | 4.98× | N/A | 5.25× |
| 1.5B | 42 → 17 | WebLLM | 2.55× | 2.55× | 0.51× | 2.09× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 3.07× | 3.07× | 0.58× | 2.21× |
| 1.5B | 225 → 17 | wllama | N/A | 5.40× | N/A | 5.88× |
| 1.5B | 225 → 17 | WebLLM | 2.97× | 2.97× | 0.45× | 2.45× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 3.14× | 3.14× | 0.50× | 2.07× |
| 1.5B | 42 → 49 | wllama | N/A | 4.93× | N/A | 5.52× |
| 1.5B | 42 → 49 | WebLLM | 2.59× | 2.59× | 0.50× | 2.10× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 9.86× | 9.86× | 0.21× | 7.48× |
| 3B | 42 → 17 | wllama | N/A | 5.37× | N/A | 4.26× |
| 3B | 42 → 17 | WebLLM | 11.09× | 11.09× | 0.21× | 5.97× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 6.37× | 6.37× | 0.25× | 6.05× |
| 3B | 225 → 17 | wllama | N/A | 7.57× | N/A | 5.80× |
| 3B | 225 → 17 | WebLLM | 12.82× | 12.82× | 0.23× | 6.83× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 9.64× | 9.64× | 0.21× | 6.92× |
| 3B | 42 → 49 | wllama | N/A | 5.56× | N/A | 3.94× |
| 3B | 42 → 49 | WebLLM | 8.32× | 8.32× | 0.23× | 4.70× |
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

2026-12-29T04:35:19.037Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.9 [2.9–3.0] | 624.5 [624.5–624.6] | 627.5 [627.4–627.6] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.9 [3.7–4.1] | 690.2 [669.2–711.2] | 694.1 [673.3–714.8] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 38.7 [38.7–38.8] | 652.0 [647.9–656.0] | 690.7 [686.6–694.8] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 16.2 [15.2–17.2] | 1735.6 [1723.5–1747.6] | 1751.8 [1740.8–1762.8] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.1 [10.1–10.2] | 10.1 [10.1–10.2] | 303.4 [295.7–305.3] | 1.00× | 62.8 [62.6–64.3] | 1.00× |
| 42 → 17 | wllama | N/A | 58.8 [55.9–60.7] | N/A | N/A | 133.6 [128.8–160.6] | 0.47× |
| 42 → 17 | WebLLM | 17.4 [17.3–17.7] | 17.4 [17.3–17.7] | 225.3 [204.3–226.0] | 0.74× | 88.5 [88.2–95.8] | 0.71× |
| 42 → 17 | Transformers.js | 37.7 [37.2–97.8] | 64.2 [62.2–132.4] | 77.0 [74.4–79.4] | 0.25× | 245.7 [239.3–313.0] | 0.26× |
| 225 → 17 | Soku | 47.0 [46.8–47.5] | 47.0 [46.8–47.5] | 194.0 [182.5–197.7] | 1.00× | 129.6 [127.7–135.2] | 1.00× |
| 225 → 17 | wllama | N/A | 90.9 [89.5–93.4] | N/A | N/A | 166.8 [163.9–196.8] | 0.78× |
| 225 → 17 | WebLLM | 37.0 [36.7–37.2] | 37.0 [36.7–37.2] | 173.2 [171.1–174.4] | 0.89× | 129.6 [128.8–130.2] | 1.00× |
| 225 → 17 | Transformers.js | 92.6 [91.4–94.1] | 120.0 [119.4–123.0] | 75.1 [61.9–78.0] | 0.39× | 306.5 [299.0–350.6] | 0.42× |
| 42 → 49 | Soku | 10.1 [10.0–10.2] | 10.1 [10.0–10.2] | 288.3 [286.8–290.1] | 1.00× | 176.6 [175.6–177.5] | 1.00× |
| 42 → 49 | wllama | N/A | 56.8 [55.6–60.8] | N/A | N/A | 292.7 [282.9–625.8] | 0.60× |
| 42 → 49 | WebLLM | 17.4 [17.3–17.8] | 17.4 [17.3–17.8] | 217.3 [212.4–219.9] | 0.75× | 238.5 [235.7–243.5] | 0.74× |
| 42 → 49 | Transformers.js | 37.9 [37.5–97.1] | 65.2 [62.7–142.4] | 75.5 [74.1–77.8] | 0.26× | 674.1 [654.8–745.0] | 0.26× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 9.9 [9.9–10.0] | 303.4 [295.7–305.3] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 50.2 [49.6–51.5] | 196.3 [145.8–206.1] | N/A | 171 | N/A | 18 |
| 42 → 17 | WebLLM | 17.4 [17.2–17.7] | 226.3 [206.4–227.0] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 46.5 [46.3–47.0] | 194.0 [182.4–197.7] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 83.3 [82.5–85.9] | 193.6 [144.4–205.7] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 36.9 [36.6–37.1] | 173.8 [171.9–175.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 9.9 [9.8–10.0] | 288.3 [286.8–290.1] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 50.2 [49.7–51.4] | 200.4 [83.6–206.4] | N/A | 490 | N/A | 49 |
| 42 → 49 | WebLLM | 17.3 [17.3–17.7] | 218.9 [214.3–221.4] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-29T04:36:06.324Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.9 [2.8–3.1] | 1424.5 [1417.7–1431.4] | 1427.5 [1420.8–1434.2] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.5 [3.3–3.7] | 1367.4 [1344.4–1390.4] | 1370.9 [1347.7–1394.1] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 39.7 [38.3–41.0] | 1421.2 [1344.9–1497.5] | 1460.9 [1383.2–1538.5] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 16.4 [15.7–17.1] | 2661.0 [2458.1–2863.9] | 2677.4 [2475.2–2879.7] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 31.6 [30.6–92.3] | 31.6 [30.6–92.3] | 148.0 [52.6–154.0] | 1.00× | 139.6 [135.2–396.7] | 1.00× |
| 42 → 17 | wllama | N/A | 293.0 [141.1–363.0] | N/A | N/A | 701.1 [264.1–840.6] | 0.20× |
| 42 → 17 | WebLLM | 44.5 [37.0–52.8] | 44.5 [37.0–52.8] | 115.5 [77.0–133.4] | 0.78× | 185.2 [157.2–260.2] | 0.75× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 144.1 [134.3–387.0] | 144.1 [134.3–387.0] | 113.1 [42.1–114.8] | 1.00× | 285.9 [273.6–767.1] | 1.00× |
| 225 → 17 | wllama | N/A | 491.0 [245.7–609.2] | N/A | N/A | 981.1 [373.8–1049.1] | 0.29× |
| 225 → 17 | WebLLM | 109.9 [91.8–258.4] | 109.9 [91.8–258.4] | 78.1 [66.3–90.9] | 0.69× | 317.4 [268.3–498.5] | 0.90× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 31.8 [30.1–96.8] | 31.8 [30.1–96.8] | 143.8 [49.5–153.2] | 1.00× | 365.8 [343.6–1051.5] | 1.00× |
| 42 → 49 | wllama | N/A | 279.6 [130.7–320.5] | N/A | N/A | 1614.8 [528.8–1801.4] | 0.23× |
| 42 → 49 | WebLLM | 45.0 [36.9–132.8] | 45.0 [36.9–132.8] | 107.8 [64.7–128.5] | 0.75× | 500.8 [410.9–875.3] | 0.73× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 31.4 [30.4–92.1] | 148.0 [52.6–154.0] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 258.9 [124.2–319.2] | 36.9 [29.7–121.7] | N/A | 206 | N/A | 18 |
| 42 → 17 | WebLLM | 44.4 [36.9–52.6] | 116.4 [77.3–133.9] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 143.5 [133.7–386.4] | 113.1 [42.1–114.8] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 452.2 [234.5–562.7] | 35.4 [28.8–116.7] | N/A | 205.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 109.8 [91.7–258.3] | 78.5 [66.4–91.2] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 31.6 [29.9–96.5] | 143.8 [49.5–153.1] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 246.0 [121.0–289.7] | 35.8 [31.8–118.9] | N/A | 588 | N/A | 49 |
| 42 → 49 | WebLLM | 44.9 [36.8–132.7] | 108.5 [64.8–129.0] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-29T04:38:03.321Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 4.7 [2.8–6.7] | 2927.3 [2415.1–3439.4] | 2932.0 [2417.9–3446.1] | 2,045,581,840 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.2 [3.2–3.2] | 2602.0 [2534.5–2669.5] | 2605.2 [2537.7–2672.7] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 39.2 [38.0–40.4] | 2693.0 [2600.9–2785.2] | 2732.2 [2638.9–2825.6] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 99.9 [38.6–177.6] | 99.9 [38.6–177.6] | 63.1 [25.1–105.8] | 1.00× | 470.1 [189.8–816.1] | 1.00× |
| 42 → 17 | wllama | N/A | 315.5 [271.8–355.9] | N/A | N/A | 568.7 [485.7–697.6] | 0.83× |
| 42 → 17 | WebLLM | 193.3 [96.5–229.9] | 193.3 [96.5–229.9] | 48.0 [35.6–64.1] | 0.76× | 528.6 [346.0–662.1] | 0.89× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 299.1 [146.7–553.6] | 299.1 [146.7–553.6] | 49.1 [18.6–81.1] | 1.00× | 784.2 [344.1–1413.2] | 1.00× |
| 225 → 17 | wllama | N/A | 688.3 [600.9–852.0] | N/A | N/A | 966.9 [833.9–1591.3] | 0.81× |
| 225 → 17 | WebLLM | 474.6 [270.1–548.3] | 474.6 [270.1–548.3] | 39.8 [25.1–43.5] | 0.81× | 885.2 [637.6–1153.1] | 0.89× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 97.6 [38.8–184.6] | 97.6 [38.9–184.6] | 61.4 [21.3–101.5] | 1.00× | 1222.9 [511.6–2429.6] | 1.00× |
| 42 → 49 | wllama | N/A | 315.4 [254.5–608.7] | N/A | N/A | 1152.0 [880.0–3009.6] | 1.06× |
| 42 → 49 | WebLLM | 144.8 [91.1–210.9] | 144.8 [91.1–210.9] | 49.4 [36.6–62.3] | 0.80× | 1121.6 [861.8–1523.4] | 1.09× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 99.7 [38.3–177.3] | 63.1 [25.1–105.8] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 287.1 [249.3–325.3] | 60.3 [43.7–70.6] | N/A | 256.5 | N/A | 18 |
| 42 → 17 | WebLLM | 193.1 [96.4–229.8] | 48.2 [35.7–64.4] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 298.6 [146.1–553.0] | 49.1 [18.6–81.1] | 2 | 18 | 1 | 17 |
| 225 → 17 | wllama | 656.9 [576.0–818.2] | 54.2 [18.0–64.6] | N/A | 256 | N/A | 17 |
| 225 → 17 | WebLLM | 474.5 [269.9–548.2] | 39.9 [25.1–43.7] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 97.4 [38.6–184.3] | 61.4 [21.3–101.5] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 292.2 [240.3–544.9] | 57.4 [19.5–75.1] | N/A | 736.5 | N/A | 50 |
| 42 → 49 | WebLLM | 144.7 [91.0–210.8] | 49.5 [36.7–62.5] | 8 | 392 | 1 | 49 |
