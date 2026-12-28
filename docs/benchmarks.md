# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-28T01-59-52.546Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `c40b081c762cdaf6f94f16fcb17e07dda0fc5ebc`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 276.9 [271.4–303.9] | 215.5 [203.7–222.2] | 77.6 [75.7–81.2] | N/A |
| 1.5B | 162.7 [160.6–170.7] | 133.0 [127.5–138.8] | N/A | N/A |
| 3B | 100.2 [98.5–102.1] | 88.8 [87.6–89.9] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.28×, 1.5B 1.22×, 3B 1.13×.

Soku ID rate divided by Transformers.js rate was 0.5B 3.57×, 1.5B N/A, 3B N/A.

Ratios above 1× here favor Soku. Normal wllama streams expose text without sampled-ID timestamps.
A separate replay verifies the IDs. Its native rate cannot establish a four-way ranking.
Only Soku and wllama share identical GGUF bytes. MLC and ONNX use different layouts and
precision. The results describe these requests on this Mac and cannot isolate individual kernels.

## Scaling relative to each engine’s 0.5B run

Each cell divides the larger model median by the corresponding 0.5B median.
Higher decode means faster delivery. Higher latency means longer waits.

| Model | IDs | Engine | First ID | First text | ID decode | Total time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1.5B | 42 → 17 | Soku | 2.68× | 2.68× | 0.59× | 1.85× |
| 1.5B | 42 → 17 | wllama | N/A | 2.21× | N/A | 1.87× |
| 1.5B | 42 → 17 | WebLLM | 2.11× | 2.11× | 0.62× | 1.72× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.58× | 2.58× | 0.66× | 1.89× |
| 1.5B | 225 → 17 | wllama | N/A | 2.58× | N/A | 2.11× |
| 1.5B | 225 → 17 | WebLLM | 2.48× | 2.48× | 0.54× | 2.03× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.67× | 2.67× | 0.60× | 1.73× |
| 1.5B | 42 → 49 | wllama | N/A | 2.23× | N/A | 1.77× |
| 1.5B | 42 → 49 | WebLLM | 2.10× | 2.10× | 0.59× | 1.73× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 3.71× | 3.71× | 0.36× | 2.91× |
| 3B | 42 → 17 | wllama | N/A | 3.81× | N/A | 3.06× |
| 3B | 42 → 17 | WebLLM | 3.60× | 3.60× | 0.41× | 2.65× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 3.49× | 3.49× | 0.43× | 2.74× |
| 3B | 225 → 17 | wllama | N/A | 4.95× | N/A | 3.77× |
| 3B | 225 → 17 | WebLLM | 4.82× | 4.82× | 0.37× | 3.30× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 3.74× | 3.74× | 0.37× | 2.75× |
| 3B | 42 → 49 | wllama | N/A | 3.87× | N/A | 2.73× |
| 3B | 42 → 49 | WebLLM | 3.63× | 3.63× | 0.39× | 2.61× |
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

2026-12-28T01:57:49.283Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.9 [2.8–2.9] | 651.0 [650.5–651.5] | 653.9 [653.3–654.4] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 3.4 [3.0–3.8] | 685.9 [679.0–692.9] | 689.4 [682.8–695.9] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 38.6 [37.3–39.9] | 683.7 [675.2–692.1] | 722.2 [715.1–729.4] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 15.4 [15.3–15.6] | 1807.0 [1767.4–1846.6] | 1822.4 [1783.0–1861.8] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.5 [10.0–11.3] | 10.5 [10.0–11.3] | 276.9 [271.4–303.9] | 1.00× | 68.3 [62.6–69.4] | 1.00× |
| 42 → 17 | wllama | N/A | 59.6 [56.8–60.6] | N/A | N/A | 134.7 [131.9–177.8] | 0.51× |
| 42 → 17 | WebLLM | 17.8 [17.6–18.1] | 17.8 [17.6–18.1] | 215.5 [203.7–222.2] | 0.78× | 92.1 [89.9–96.7] | 0.74× |
| 42 → 17 | Transformers.js | 37.2 [36.8–37.5] | 63.7 [61.7–65.1] | 77.6 [75.7–81.2] | 0.28× | 243.6 [234.0–248.6] | 0.28× |
| 225 → 17 | Soku | 47.7 [47.1–48.3] | 47.7 [47.1–48.3] | 183.3 [181.0–190.9] | 1.00× | 135.3 [131.2–136.2] | 1.00× |
| 225 → 17 | wllama | N/A | 90.7 [88.4–93.6] | N/A | N/A | 167.0 [163.2–180.9] | 0.81× |
| 225 → 17 | WebLLM | 37.1 [37.0–37.4] | 37.1 [37.0–37.4] | 169.2 [162.2–173.1] | 0.92× | 131.7 [129.5–135.7] | 1.03× |
| 225 → 17 | Transformers.js | 90.7 [89.9–96.5] | 117.9 [115.4–142.7] | 76.5 [48.3–78.7] | 0.42× | 300.0 [294.0–428.0] | 0.45× |
| 42 → 49 | Soku | 10.5 [10.1–10.5] | 10.5 [10.1–10.5] | 264.6 [263.0–276.6] | 1.00× | 191.9 [184.1–193.0] | 1.00× |
| 42 → 49 | wllama | N/A | 58.6 [55.6–59.7] | N/A | N/A | 296.0 [285.7–320.4] | 0.65× |
| 42 → 49 | WebLLM | 17.7 [17.5–17.8] | 17.7 [17.5–17.8] | 213.7 [209.3–219.4] | 0.81× | 242.3 [236.5–247.0] | 0.79× |
| 42 → 49 | Transformers.js | 37.3 [36.8–37.9] | 63.2 [62.3–70.7] | 77.8 [64.0–79.5] | 0.29× | 654.7 [641.4–787.4] | 0.29× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 10.3 [9.8–11.1] | 276.9 [271.3–303.8] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 50.2 [49.8–50.9] | 200.1 [129.4–206.6] | N/A | 171 | N/A | 18 |
| 42 → 17 | WebLLM | 17.7 [17.5–18.0] | 216.4 [204.6–223.3] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 47.3 [46.6–47.8] | 183.2 [181.0–190.9] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 82.9 [82.1–83.6] | 197.1 [166.0–204.3] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 37.0 [36.9–37.4] | 169.6 [162.8–173.8] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 10.4 [10.0–10.4] | 264.6 [263.0–276.6] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 50.1 [49.4–50.9] | 197.3 [179.8–204.0] | N/A | 491.5 | N/A | 50 |
| 42 → 49 | WebLLM | 17.6 [17.4–17.7] | 214.8 [210.3–221.1] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-28T01:58:36.400Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.8 [2.8–2.8] | 1379.6 [1367.4–1391.8] | 1382.4 [1370.2–1394.6] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.2 [3.2–3.2] | 1260.5 [1254.3–1266.7] | 1263.7 [1257.5–1270.0] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 38.5 [37.2–39.8] | 1241.5 [1212.8–1270.1] | 1279.9 [1252.6–1307.2] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 15.7 [15.4–16.1] | 2307.6 [2305.2–2310.0] | 2323.4 [2320.6–2326.1] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.1 [27.7–28.3] | 28.1 [27.7–28.3] | 162.7 [160.6–170.7] | 1.00× | 126.5 [121.7–127.9] | 1.00× |
| 42 → 17 | wllama | N/A | 131.7 [125.3–135.1] | N/A | N/A | 251.8 [245.3–265.4] | 0.50× |
| 42 → 17 | WebLLM | 37.6 [36.9–38.1] | 37.6 [36.9–38.1] | 133.0 [127.5–138.8] | 0.82× | 158.2 [152.4–163.6] | 0.80× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 123.2 [122.1–123.8] | 123.2 [122.1–123.8] | 120.8 [119.5–124.8] | 1.00× | 255.4 [250.4–257.8] | 1.00× |
| 225 → 17 | wllama | N/A | 233.9 [227.5–241.8] | N/A | N/A | 352.3 [347.4–369.8] | 0.72× |
| 225 → 17 | WebLLM | 91.8 [91.6–92.8] | 91.8 [91.6–92.8] | 91.0 [88.5–95.2] | 0.75× | 267.6 [260.9–272.4] | 0.95× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 27.9 [27.7–28.2] | 27.9 [27.7–28.2] | 157.9 [155.9–161.9] | 1.00× | 331.9 [324.6–335.6] | 1.00× |
| 42 → 49 | wllama | N/A | 130.7 [124.0–142.1] | N/A | N/A | 523.6 [501.0–537.0] | 0.63× |
| 42 → 49 | WebLLM | 37.1 [36.7–37.8] | 37.1 [36.7–37.8] | 125.4 [118.9–131.4] | 0.79× | 419.8 [402.3–441.4] | 0.79× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 28.0 [27.5–28.1] | 162.7 [160.6–170.7] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 116.2 [114.7–117.8] | 123.4 [113.1–128.0] | N/A | 205.5 | N/A | 18 |
| 42 → 17 | WebLLM | 37.5 [36.8–38.0] | 133.4 [128.0–139.2] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 122.7 [121.6–123.3] | 120.8 [119.5–124.7] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 218.3 [217.9–225.5] | 125.3 [117.0–128.1] | N/A | 206 | N/A | 18 |
| 225 → 17 | WebLLM | 91.7 [91.5–92.7] | 91.2 [88.8–95.4] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 27.8 [27.5–28.1] | 157.9 [155.9–161.9] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 115.5 [114.8–125.7] | 119.8 [114.1–125.8] | N/A | 589.5 | N/A | 50 |
| 42 → 49 | WebLLM | 37.0 [36.6–37.7] | 125.9 [119.6–131.8] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-28T01:59:52.546Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.0 [2.8–3.2] | 2531.0 [2521.3–2540.7] | 2534.0 [2524.1–2543.8] | 2,045,581,840 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.4 [3.1–3.7] | 2450.3 [2443.4–2457.1] | 2453.7 [2447.1–2460.2] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 38.7 [37.6–39.7] | 2367.6 [2293.3–2441.9] | 2406.3 [2330.9–2481.6] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 38.9 [38.7–39.5] | 38.9 [38.7–39.5] | 100.2 [98.5–102.1] | 1.00× | 198.5 [195.5–201.9] | 1.00× |
| 42 → 17 | wllama | N/A | 226.9 [225.3–232.7] | N/A | N/A | 412.0 [406.8–421.0] | 0.48× |
| 42 → 17 | WebLLM | 64.1 [63.3–65.1] | 64.1 [63.3–65.1] | 88.8 [87.6–89.9] | 0.89× | 244.2 [242.1–247.9] | 0.81× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 166.6 [165.7–166.8] | 166.6 [165.7–166.8] | 78.1 [77.4–80.3] | 1.00× | 371.1 [365.9–372.9] | 1.00× |
| 225 → 17 | wllama | N/A | 448.9 [446.8–466.0] | N/A | N/A | 629.2 [623.0–646.4] | 0.59× |
| 225 → 17 | WebLLM | 178.6 [177.0–180.9] | 178.6 [177.0–180.9] | 62.5 [60.6–63.8] | 0.80× | 434.8 [429.1–443.1] | 0.85× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 39.1 [38.1–39.4] | 39.1 [38.1–39.4] | 98.1 [96.3–101.2] | 1.00× | 528.4 [513.3–537.6] | 1.00× |
| 42 → 49 | wllama | N/A | 227.0 [219.3–227.8] | N/A | N/A | 807.1 [797.3–811.6] | 0.65× |
| 42 → 49 | WebLLM | 64.1 [63.6–72.2] | 64.1 [63.6–72.2] | 84.4 [84.0–84.9] | 0.86× | 633.3 [629.3–643.5] | 0.83× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 38.7 [38.4–39.3] | 100.2 [98.5–102.1] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 205.8 [204.1–209.6] | 81.8 [77.0–82.5] | N/A | 256 | N/A | 18 |
| 42 → 17 | WebLLM | 64.0 [63.2–65.0] | 89.1 [87.9–90.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 166.0 [165.1–166.3] | 78.1 [77.4–80.3] | 2 | 18 | 1 | 17 |
| 225 → 17 | wllama | 435.0 [433.6–444.3] | 82.8 [81.6–85.6] | N/A | 256 | N/A | 17 |
| 225 → 17 | WebLLM | 178.5 [176.9–180.8] | 62.6 [60.7–63.9] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 38.9 [37.9–39.3] | 98.1 [96.3–101.2] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 205.9 [204.4–210.2] | 80.8 [80.0–82.1] | N/A | 737 | N/A | 50 |
| 42 → 49 | WebLLM | 64.0 [63.5–72.1] | 84.6 [84.2–85.2] | 8 | 392 | 1 | 49 |
