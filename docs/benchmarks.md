# Browser inference benchmarks

Series 1 · 2026-12-20T10:16:45.097Z · [Raw JSON](evidence/compare/2026-12-20T10-16-45.097Z.json) · [History](evidence/compare/) · [Reproduce or refresh](comparing.md)

Measured Soku revision `ade9e44997427e49c90d1bf4352567a18400962a`.
Apple M4 Max (Mac16,5, 64 GiB), macOS 27.2.1 26B131, headless Chrome 159.0.8154.108.

## Warm generation on Apple WebGPU

Seven interleaved trials per row after warmup. Values are medians [min–max].
Decode ratios divide engine throughput by Soku throughput. Total speed divides
Soku time by engine time. Above 1× means the other engine was faster.

| Prompt IDs | Engine | TTFT ms | Prefill tok/s¹ | Decode tok/s | Decode vs Soku | Total ms | Total speed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | Soku | 94.9 [94.4–104.2] | 443.6 [403.8–445.8] | 299.9 [270.6–304.8] | 1.00× | 148.1 [147.8–163.4] | 1.00× |
| 42 | wllama | 59.9 [55.8–65.0] | 841.1 [778.4–847.9] | 217.8 [167.1–221.1] | 0.73× | 137.4 [128.5–155.7] | 1.08× |
| 42 | WebLLM | 17.3 [17.1–19.4] | 2449.7 [2205.9–2495.5] | 220.8 [205.9–227.0] | 0.74× | 90.4 [87.6–95.1] | 1.64× |
| 42 | Transformers.js | 37.9 [37.5–38.5] | N/A | 76.9 [75.6–81.5] | 0.26× | 245.7 [234.9–250.1] | 0.60× |
| 225 | Soku | 117.7 [115.8–121.2] | 1916.9 [1860.6–1947.5] | 192.8 [179.5–196.9] | 1.00× | 199.9 [198.8–207.0] | 1.00× |
| 225 | wllama | 92.9 [88.5–97.3] | 2727.8 [2606.6–2739.1] | 218.1 [191.3–220.4] | 1.13× | 169.3 [162.0–177.0] | 1.18× |
| 225 | WebLLM | 36.6 [36.1–40.0] | 6231.8 [5673.2–6287.6] | 172.2 [156.0–174.5] | 0.89× | 129.4 [128.4–142.7] | 1.55× |
| 225 | Transformers.js | 91.4 [90.4–97.9] | N/A | 77.1 [59.9–79.8] | 0.40× | 301.9 [292.0–358.7] | 0.66× |

Each request generates 17 tokens greedily. Decode spans 16 intervals between
the first and last token arrivals. TTFT includes tokenization. Total includes
prefill and generation through completion. See [timing boundaries](comparing.md#measurement).

¹ Prefill uses Soku’s internal timer, llama.cpp prompt time or WebLLM’s first
forward and sample. Transformers.js has no separate timer here. These rates
use different boundaries. Use TTFT for cross-engine comparisons.

## Qwen2.5-0.5B-Instruct and local startup

| Engine | Version | Format | Model revision | Model MiB | Import ms | Load ms | Ready ms |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Soku | Production default | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 2.4 | 835.1 | 837.5 |
| wllama | 4.1.0 | GGUF Q4_0 | [9217f5db79](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 408.9 | 5.5 | 714.7 | 720.1 |
| WebLLM | 0.2.89 | MLC q4f16_1 | [32ff081fe7](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC/tree/32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad) | 265.1 | 43.2 | 700.1 | 743.2 |
| Transformers.js | 4.3.2 | ONNX q4 | [22942cb7d7](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) | 749.7 | 18.1 | 2000.7 | 2018.8 |

One cold initialization per engine from verified local files, excluding Internet
downloads. Model sizes count GGUF, MLC weight shards or ONNX graph and weights.
Process memory, JS heap and measured VRAM are N/A. Raw Soku GPU buffer bytes
are requested allocations.

Soku and wllama share the exact GGUF. Successful wllama trials require 25/25
layers offloaded. WebLLM and Transformers.js (ONNX Runtime Web 1.31.0-dev.20260914-8d85527a0)
use different quantization and layouts. Outputs can differ. These are end-to-end
comparisons across implementations. GPU submissions confirm active WebGPU,
while individual operations may still run on CPU. See the raw JSON for device
and offload evidence, token IDs, model revisions and SHA-256 digests.
