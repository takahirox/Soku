# Browser inference benchmarks

Series 3 · [Raw JSON](evidence/compare/2026-12-22T09-58-47.853Z.json) · [Protocol and validation](scaling.md) · [Series 2](benchmarks-series-2.md)

Measured Soku revision `50c57be2b3614200d84afbcde39c5c7fb355ecdb`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.113.

## Short-prompt decode

See [both runs and the scaling conclusion](scaling.md#what-changed-with-model-size) and the
[matched 0.5B regression check](scaling.md#matched-05b-regression-control).

Observed ID delivery after the first prediction, in tokens/s. Each row uses 42 input and 17 generated IDs.

| Model | Soku | WebLLM | Transformers.js | wllama |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 272.6 [258.5–293.3] | 217.0 [213.8–224.5] | 74.7 [73.0–77.8] | N/A |
| 1.5B | 122.6 [104.9–132.7] | 126.0 [116.4–133.9] | N/A | N/A |
| 3B | 70.7 [67.9–74.4] | 71.1 [60.3–78.6] | N/A | N/A |

Soku ID rate divided by WebLLM rate was 0.5B 1.26×, 1.5B 0.97×, 3B 0.99×.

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
| 1.5B | 42 → 17 | Soku | 2.54× | 2.54× | 0.45× | 2.30× |
| 1.5B | 42 → 17 | wllama | N/A | 2.28× | N/A | 1.87× |
| 1.5B | 42 → 17 | WebLLM | 2.16× | 2.16× | 0.58× | 1.81× |
| 1.5B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 225 → 17 | Soku | 2.64× | 2.64× | 0.53× | 2.25× |
| 1.5B | 225 → 17 | wllama | N/A | 2.44× | N/A | 2.06× |
| 1.5B | 225 → 17 | WebLLM | 2.59× | 2.59× | 0.50× | 2.16× |
| 1.5B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 1.5B | 42 → 49 | Soku | 2.55× | 2.55× | 0.45× | 2.27× |
| 1.5B | 42 → 49 | wllama | N/A | 2.22× | N/A | 1.62× |
| 1.5B | 42 → 49 | WebLLM | 2.22× | 2.22× | 0.56× | 1.82× |
| 1.5B | 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 17 | Soku | 5.77× | 5.77× | 0.26× | 4.29× |
| 3B | 42 → 17 | wllama | N/A | 4.35× | N/A | 3.45× |
| 3B | 42 → 17 | WebLLM | 4.72× | 4.72× | 0.33× | 3.37× |
| 3B | 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 225 → 17 | Soku | 6.13× | 6.13× | 0.30× | 4.59× |
| 3B | 225 → 17 | wllama | N/A | 6.10× | N/A | 4.76× |
| 3B | 225 → 17 | WebLLM | 7.51× | 7.51× | 0.25× | 4.98× |
| 3B | 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A |
| 3B | 42 → 49 | Soku | 5.92× | 5.92× | 0.26× | 4.02× |
| 3B | 42 → 49 | wllama | N/A | 3.93× | N/A | 2.76× |
| 3B | 42 → 49 | WebLLM | 5.01× | 5.01× | 0.33× | 3.19× |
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

2026-12-22T09:56:35.076Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.5 [2.1–2.8] | 628.9 [604.6–653.3] | 631.4 [607.4–655.4] | 436,615,688 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 4.8 [4.3–5.3] | 977.8 [761.1–1194.5] | 982.6 [766.4–1198.7] | 468,531,728 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 39.8 [39.4–40.1] | 644.9 [636.3–653.5] | 684.7 [676.4–692.9] | 289,348,724 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 17.1 [16.2–18.0] | 1719.1 [1678.3–1759.9] | 1736.2 [1694.4–1777.9] | 2,659,564,644 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 16.7 [16.1–17.2] | 16.7 [16.1–17.2] | 272.6 [258.5–293.3] | 1.00× | 75.2 [70.6–78.6] | 1.00× |
| 42 → 17 | wllama | N/A | 62.5 [57.6–82.5] | N/A | N/A | 144.2 [133.1–190.3] | 0.52× |
| 42 → 17 | WebLLM | 17.7 [17.4–18.0] | 17.7 [17.4–18.0] | 217.0 [213.8–224.5] | 0.80× | 91.5 [88.7–92.7] | 0.82× |
| 42 → 17 | Transformers.js | 38.3 [37.8–38.8] | 65.8 [64.1–67.4] | 74.7 [73.0–77.8] | 0.27× | 252.9 [243.9–256.9] | 0.30× |
| 225 → 17 | Soku | 74.9 [74.0–75.3] | 74.9 [74.0–75.3] | 178.9 [172.4–186.5] | 1.00× | 164.1 [160.4–167.7] | 1.00× |
| 225 → 17 | wllama | N/A | 105.3 [91.2–118.2] | N/A | N/A | 188.6 [167.6–214.6] | 0.87× |
| 225 → 17 | WebLLM | 37.2 [37.1–37.3] | 37.2 [37.1–37.3] | 170.2 [166.5–172.2] | 0.95× | 131.3 [130.0–133.3] | 1.25× |
| 225 → 17 | Transformers.js | 93.9 [91.1–95.7] | 121.7 [119.6–123.6] | 73.5 [72.7–76.9] | 0.41× | 310.3 [302.1–314.9] | 0.53× |
| 42 → 49 | Soku | 16.9 [16.1–17.1] | 16.9 [16.2–17.1] | 263.7 [249.6–271.0] | 1.00× | 199.0 [193.5–209.4] | 1.00× |
| 42 → 49 | wllama | N/A | 65.9 [56.6–79.4] | N/A | N/A | 332.5 [299.6–379.5] | 0.60× |
| 42 → 49 | WebLLM | 17.8 [17.5–17.9] | 17.8 [17.5–17.9] | 210.3 [206.4–217.2] | 0.80× | 245.9 [238.5–250.5] | 0.81× |
| 42 → 49 | Transformers.js | 38.0 [37.5–38.5] | 65.4 [63.7–74.4] | 74.1 [61.8–75.2] | 0.28× | 685.7 [676.5–814.5] | 0.29× |

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 16.5 [15.9–17.0] | 272.6 [258.5–293.3] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 53.4 [50.7–75.6] | 181.4 [133.7–198.2] | N/A | 170.5 | N/A | 17.5 |
| 42 → 17 | WebLLM | 17.7 [17.3–17.9] | 218.5 [215.1–226.0] | 8 | 136 | 1 | 17 |
| 42 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 225 → 17 | Soku | 74.3 [73.4–74.7] | 178.9 [172.4–186.5] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 94.3 [83.5–110.7] | 179.4 [155.3–195.6] | N/A | 171 | N/A | 17 |
| 225 → 17 | WebLLM | 37.1 [37.0–37.2] | 170.9 [168.0–173.1] | 8 | 136 | 1 | 17 |
| 225 → 17 | Transformers.js | N/A | N/A | 99 | 1683 | 1 | 17 |
| 42 → 49 | Soku | 16.6 [15.9–16.8] | 263.7 [249.6–271.0] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 55.3 [50.6–67.2] | 174.8 [156.7–193.3] | N/A | 491.5 | N/A | 50 |
| 42 → 49 | WebLLM | 17.7 [17.4–17.8] | 211.5 [207.6–218.9] | 8 | 392 | 1 | 49 |
| 42 → 49 | Transformers.js | N/A | N/A | 99 | 4851 | 1 | 49 |

## Qwen2.5-1.5B-Instruct

2026-12-22T09:57:24.771Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 2.4 [2.0–2.8] | 1368.6 [1312.2–1425.0] | 1371.0 [1314.3–1427.7] | 1,090,914,824 |
| wllama | 4.1.0 | GGUF Q4_0 | [91cad51170](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1016.8 | 3.1 [3.0–3.2] | 1316.6 [1309.0–1324.3] | 1319.8 [1312.0–1327.5] | 1,145,347,600 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [9bd564b064](https://huggingface.co/mlc-ai/Qwen2.5-1.5B-Instruct-q4f16_1-MLC/tree/9bd564b064631febf14deadcac492efb761d60c3) | 828.3 | 36.8 [36.8–36.8] | 1362.8 [1345.9–1379.8] | 1399.6 [1382.8–1416.5] | 891,680,116 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [d54957e3af](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct/tree/d54957e3af1be04546436e874a60fe386041b244) | 1165.3 | 17.4 [16.4–18.4] | 2477.6 [2238.5–2716.6] | 2495.0 [2256.9–2733.1] | 3,375,093,860 |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 42.5 [40.4–53.4] | 42.5 [40.4–53.4] | 122.6 [104.9–132.7] | 1.00× | 173.1 [161.0–205.9] | 1.00× |
| 42 → 17 | wllama | N/A | 142.3 [135.0–151.7] | N/A | N/A | 270.1 [258.0–301.5] | 0.64× |
| 42 → 17 | WebLLM | 38.4 [37.4–44.5] | 38.4 [37.4–44.5] | 126.0 [116.4–133.9] | 1.03× | 165.3 [156.9–181.8] | 1.05× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 197.8 [178.4–250.8] | 197.8 [178.4–250.8] | 94.0 [79.4–103.1] | 1.00× | 368.9 [333.6–448.3] | 1.00× |
| 225 → 17 | wllama | N/A | 256.8 [240.8–281.6] | N/A | N/A | 389.5 [367.1–422.1] | 0.95× |
| 225 → 17 | WebLLM | 96.3 [94.0–118.9] | 96.3 [94.1–118.9] | 85.1 [74.2–87.1] | 0.91× | 284.2 [278.0–334.4] | 1.30× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 43.0 [40.6–55.8] | 43.0 [40.6–55.8] | 117.7 [104.7–127.8] | 1.00× | 451.1 [416.2–514.0] | 1.00× |
| 42 → 49 | wllama | N/A | 146.0 [132.0–163.9] | N/A | N/A | 537.5 [518.6–581.5] | 0.84× |
| 42 → 49 | WebLLM | 39.5 [37.8–45.7] | 39.5 [37.8–45.7] | 118.1 [109.4–125.3] | 1.00× | 447.0 [421.5–481.0] | 1.01× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js q4 load failed before trying q4f16 — page.evaluate: Error: Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc
- Transformers.js short excluded — Invalid generation
- Transformers.js long excluded — Invalid generation
- Transformers.js extended excluded — Invalid generation

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 42.3 [40.2–53.2] | 122.6 [104.9–132.7] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 127.4 [120.8–134.6] | 118.6 [100.7–122.6] | N/A | 205 | N/A | 18 |
| 42 → 17 | WebLLM | 38.3 [37.3–44.4] | 127.1 [117.3–134.7] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 197.2 [177.9–250.2] | 94.0 [79.4–103.1] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 243.4 [230.5–271.1] | 112.5 [103.0–118.4] | N/A | 205 | N/A | 17 |
| 225 → 17 | WebLLM | 96.2 [93.9–118.8] | 85.5 [74.6–87.6] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 42.8 [40.4–55.6] | 117.7 [104.7–127.8] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 129.8 [122.8–147.1] | 118.9 [110.4–124.1] | N/A | 590 | N/A | 50 |
| 42 → 49 | WebLLM | 39.4 [37.7–45.6] | 119.2 [110.5–126.4] | 8 | 392 | 1 | 49 |

## Qwen2.5-3B-Instruct

2026-12-22T09:58:47.853Z

| Engine | Version | Format | Revision | Model MiB | Import ms | Load ms | Ready ms | Requested GPU bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 2.6 [2.4–2.9] | 2852.7 [2849.6–2855.8] | 2855.3 [2852.0–2858.7] | 2,030,966,792 |
| wllama | 4.1.0 | GGUF Q4_0 | [7dabda4d13](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | 1905.3 | 3.7 [3.5–4.0] | 2835.2 [2727.0–2943.4] | 2838.9 [2731.0–2946.9] | 2,097,966,096 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [7690aaaa46](https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC/tree/7690aaaa46df36b1be0fe93b9c9abac0497eff6c) | 1655.8 | 38.1 [37.3–38.9] | 2496.1 [2430.1–2562.2] | 2534.2 [2468.9–2599.5] | 1,765,775,732 |
| Transformers.js | 4.3.2 | ONNX q4f16 | [267e258f41](https://huggingface.co/opalitestudios/Qwen2.5-3B-Instruct-ONNX/tree/267e258f417720278c0973b022b5dd3c37a951ac) | 2113.0 | N/A | N/A | N/A | N/A |

### Warm generation

| IDs | Engine | First ID ms | First text ms | ID decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 96.5 [91.0–101.0] | 96.5 [91.0–101.0] | 70.7 [67.9–74.4] | 1.00× | 322.8 [306.4–335.9] | 1.00× |
| 42 → 17 | wllama | N/A | 271.8 [235.7–347.0] | N/A | N/A | 498.2 [415.6–623.9] | 0.65× |
| 42 → 17 | WebLLM | 83.7 [72.3–99.8] | 83.7 [72.3–99.8] | 71.1 [60.3–78.6] | 1.01× | 308.7 [276.0–365.3] | 1.05× |
| 42 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 225 → 17 | Soku | 459.3 [414.8–472.4] | 459.3 [414.8–472.4] | 54.5 [53.8–59.2] | 1.00× | 753.2 [684.9–767.3] | 1.00× |
| 225 → 17 | wllama | N/A | 642.4 [500.9–709.6] | N/A | N/A | 898.3 [697.2–979.0] | 0.84× |
| 225 → 17 | WebLLM | 279.3 [232.5–324.4] | 279.3 [232.5–324.4] | 42.9 [38.1–49.0] | 0.79× | 653.3 [560.0–744.0] | 1.15× |
| 225 → 17 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |
| 42 → 49 | Soku | 99.8 [92.6–104.7] | 99.8 [92.6–104.7] | 68.7 [65.2–72.9] | 1.00× | 799.2 [751.4–840.7] | 1.00× |
| 42 → 49 | wllama | N/A | 259.1 [238.6–313.2] | N/A | N/A | 917.0 [825.5–1035.8] | 0.87× |
| 42 → 49 | WebLLM | 89.3 [71.0–101.6] | 89.3 [71.0–101.6] | 68.9 [60.9–78.8] | 1.00× | 785.1 [680.4–886.8] | 1.02× |
| 42 → 49 | Transformers.js | N/A | N/A | N/A | N/A | N/A | N/A |

- Transformers.js unsupported — page.evaluate: Error: Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(float) and tensor(float16) in node (/model/layers.0/input_layernorm/Add).

### Native counters and GPU activity

| IDs | Engine | Native prefill ms | Native decode tok/s | Submits to ID | All submits | Reads to ID | All reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 → 17 | Soku | 96.2 [90.7–100.8] | 70.7 [67.9–74.4] | 1 | 17 | 1 | 17 |
| 42 → 17 | wllama | 250.7 [213.7–308.9] | 67.9 [54.2–83.2] | N/A | 256.5 | N/A | 18 |
| 42 → 17 | WebLLM | 83.5 [72.2–99.7] | 71.5 [60.5–79.0] | 8 | 136 | 1 | 17 |
| 225 → 17 | Soku | 458.7 [414.2–471.8] | 54.5 [53.8–59.2] | 4 | 20 | 1 | 17 |
| 225 → 17 | wllama | 618.7 [478.6–674.8] | 59.0 [53.5–76.2] | N/A | 256.5 | N/A | 17.5 |
| 225 → 17 | WebLLM | 279.2 [232.4–324.3] | 43.1 [38.2–49.2] | 8 | 136 | 1 | 17 |
| 42 → 49 | Soku | 99.6 [92.4–104.5] | 68.7 [65.2–72.9] | 1 | 49 | 1 | 49 |
| 42 → 49 | wllama | 240.6 [218.2–283.8] | 71.5 [64.6–80.1] | N/A | 736.5 | N/A | 50 |
| 42 → 49 | WebLLM | 89.2 [70.9–101.5] | 69.3 [61.3–79.2] | 8 | 392 | 1 | 49 |
