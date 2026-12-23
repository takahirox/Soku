# Q4 FFN fusion (#23)

See [batched QKV and FFN fusion](combined.md) for the subsequent prefill changes.

## What changes

Each of the 24 layers projects the same 896 normalized values onto
4,864 gate and up rows. The [word kernel](../src/q4.js) assigns eight
lanes to each row and eight rows to a group. The two matrices keep their
existing Q4 bytes, either split or original GGUF. Each lane loads two
input vectors once per pair of blocks and multiplies them by separately
unpacked gate and up terms. Four FP32 vector accumulators per lane
replace two per projection. The two reductions share two barriers and
use 4 KiB of workgroup storage together, up from 2 KiB per word kernel.
The first lane of each row stores only
`gate / (1 + exp(-gate)) * up`. The down projection consumes that buffer.

| One greedy decode prediction | Unfused | Fused |
| --- | ---: | ---: |
| Gate, up and activation dispatches | 72 | 24 |
| All dispatches, including GPU selection | 297 | 249 |
| Command buffer submissions | 1 | 1 |
| Logical activation traffic in this subgraph, bytes | 2,334,720 | 466,944 |
| Reusable one-row FFN output storage, bytes | 38,912 | 19,456 |

The traffic count covers two writes, two reads and a final write versus
one write, each 24 × 4,864 × 4 bytes. It excludes inputs, weights and
the downstream read. The 1,867,776-byte saving is logical. Physical
traffic, cache hits, register spills and occupancy were not measured.
The isolated timings below include the tradeoff between extra live
accumulators, shared storage, input reuse and fewer dispatches. Decode
still waits for each prediction before submitting the next one.

## Reproduction

Use the [quickstart](../README.md#quickstart) versions on an idle machine
with hardware Chrome and native Dawn. Use a clean source commit.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run models
npm run test:gpu
npm run test:real
npm run test:smoke
npm run test:layout
npm run test:prefill
npm run test:decode
npm run test:q8
npm run test:loading
npm run test:fusion
npm run bench:fusion
```

The [verification](../bench/fusion/verify.js) compares every output
row against independent FP32 arithmetic on the original GGUF bytes,
using zero, block and nibble boundaries, alternating signs and a sine
wave with real layer 0 and 23 weights. It checks both projections, the
unfused activation, the fused result and their difference with tolerance
`2e-4 * (1 + abs(reference))`. The full-model checks compare all logits
on oracle prefixes, high-margin IDs, streamed greedy and seeded output,
GPU selection, counts and a failure injected at the last layer binding.
The [unit tests](../tests/fusion.test.js) cover limits and error handling.

The [paired runner](../bench/fusion/workload.js) forces both layouts
without changing reported adapter identity. Its [switch](../bench/fusion/prepare.js)
uses the existing three dispatches for `unfused` and one for `fused`.
Split already uses the same word arithmetic. GGUF adds a third arm,
`matched`, changing only the two scalar FFN projections to the same
eight-lane word implementation used in fusion. Compare against matched
to isolate fusion, and unfused to evaluate replacing the old graph.
The runner rejects software timing, silent fallback and changes in
adapter or model. It records raw runs and summaries in
`artifacts/{verify-fusion,fusion}-{native,chrome}.json`. Save each run
before repeating.

Each layout has one warmup round and seven measured rounds with reversed
arm order on alternate rounds and rotating matched position. Each arm
reloads the verified official Q4 model and warms both generations and
the isolated graph before measuring. Load time runs from file read to
queue completion, including digest, parsing, upload and setup. Setup
starts at kernel compilation after upload. Selector and lazy batch
setup are separate. Buffer counts are requested GPU bytes, excluding
driver overhead. For isolated timing, run all 24 real gate/up/activation
subgraphs eight times per submission with the same sine input. Report
host submit through queue completion divided by 192, excluding encoding
and readback. No GPU timestamps are used.

The counting prompt has 42 IDs (serial), the repeated-tag prompt 225
(batched). Both use the normal GPU greedy selector, 17 outputs and 16
autoregressive intervals. TTFT includes tokenization. Total generation
includes prefill and streaming, excluding load. Compare IDs, text and
termination across all trials. Early EOS or divergence triggers a
separate paired run feeding the same 16 oracle continuation IDs to
both arms, with EOS suppressed. Never mix the two workloads.

## Hardware results

Apple M4 Max, macOS 27.2.1 (26B131), Chrome 159.0.8154.108,
Node 26.12.1 and Dawn package 0.6.2. Both runtimes reported Metal 3
hardware. All trials used the [official Q4 digest](inference.md#pinned-inputs),
422,782,464 GPU weight bytes and the same Q8 word projection.
All greedy arms produced identical text and IDs through 17 tokens on
both fixtures. No fixed continuation was needed. Each short generation
used 58 submissions, each long generation 24. Chrome recorded zero
inference requests.

The first experiment at `aa04f7be95233fb6cd08bdf04426adc553343dd7`
forced fusion. Raw [Chrome](evidence/fusion/experiment/fusion-chrome.json)
and [Dawn](evidence/fusion/experiment/fusion-native.json) files include
warmup, trial order, times, dispatch counts, IDs, configuration,
minima, medians, maxima and paired wins. The tables use U for unfused,
M for matched GGUF and F for fused. Values below are medians in U → F
or U → M → F order.

| Runtime | Layout | FFN µs/layer | Short tokens/s | Long tokens/s |
| --- | --- | ---: | ---: | ---: |
| Dawn | Split | 21.02 → 15.16 | 279.89 → 293.32 | 182.01 → 189.79 |
| Dawn | GGUF | 57.85 → 23.74 → 18.21 | 201.61 → 248.92 → 259.05 | 147.10 → 167.62 → 174.10 |
| Chrome | Split | 22.40 → 16.15 | 276.34 → 275.86 | 184.76 → 183.70 |
| Chrome | GGUF | 58.85 → 26.56 → 19.79 | 206.45 → 249.22 → 266.22 | 148.01 → 170.94 → 173.54 |

### Integrated repeat

Run `npm run bench:fusion -- --integrated` to leave the F arm at the
shared default and assert that it actually dispatches the fused kernel.
The verification command also uses that default. The repeat at
`a4b9a101a609d6450fd0c800de2696115fa81ad3` used the same controls.
Raw [Chrome](evidence/fusion/integrated/fusion-chrome.json) and
[Dawn](evidence/fusion/integrated/fusion-native.json) records include
all timing spreads and paired comparisons. Rates show median [min–max].
Wins count pairs with faster fused decode against U and, for GGUF, M.

| Runtime | Layout | Arm | Short tokens/s | Long tokens/s | F wins / 7, short | F wins / 7, long |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Dawn | Split | U | 277.47 [257.3–280.4] | 179.27 [172.6–184.6] | 7 | 7 |
| | | F | 292.39 [280.0–297.6] | 186.76 [185.3–196.3] | | |
| Dawn | GGUF | U | 202.31 [196.3–206.1] | 149.65 [148.0–150.2] | 7 | 7 |
| | | M | 250.06 [241.1–252.1] | 169.44 [163.4–170.8] | 7 | 7 |
| | | F | 263.05 [254.8–267.4] | 174.50 [173.8–175.4] | | |
| Chrome | Split | U | 266.67 [247.3–285.7] | 178.37 [167.4–186.3] | 5 | 5 |
| | | F | 272.57 [257.6–290.9] | 181.61 [170.9–188.9] | | |
| Chrome | GGUF | U | 200.50 [199.3–210.2] | 149.25 [146.0–151.1] | 7 | 7 |
| | | M | 253.57 [242.1–262.7] | 170.76 [166.5–171.9] | 5 | 5 |
| | | F | 268.91 [245.0–272.1] | 171.86 [167.9–174.1] | | |

Integrated medians, with each pair of times in milliseconds.

| Runtime | Layout | Arm | FFN µs/layer | Short TTFT / total | Long TTFT / total | Load / setup |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Dawn | Split | U | 21.08 | 100.55 / 158.25 | 117.36 / 207.51 | 411.49 / 7.35 |
| | | F | 15.20 | 95.56 / 150.29 | 117.11 / 202.59 | 407.60 / 7.11 |
| Dawn | GGUF | U | 57.86 | 151.09 / 230.15 | 98.49 / 205.97 | 341.69 / 6.48 |
| | | M | 24.02 | 117.97 / 181.44 | 99.41 / 193.54 | 337.71 / 6.77 |
| | | F | 18.44 | 111.31 / 172.22 | 98.55 / 190.48 | 337.02 / 6.66 |
| Chrome | Split | U | 22.92 | 104.80 / 166.60 | 117.50 / 206.50 | 575.80 / 32.30 |
| | | F | 17.19 | 100.40 / 161.30 | 118.80 / 206.80 | 573.20 / 32.10 |
| Chrome | GGUF | U | 59.37 | 155.50 / 235.30 | 99.80 / 207.00 | 498.10 / 32.20 |
| | | M | 25.00 | 117.10 / 180.20 | 99.50 / 193.00 | 510.60 / 31.80 |
| | | F | 21.88 | 113.40 / 172.90 | 100.20 / 193.30 | 504.30 / 32.00 |

Initial GPU allocation fell from 436,635,144 to 436,615,688 bytes.
With greedy selection and batch buffers it fell from 438,373,184 to
438,353,728. Chrome GGUF median load grew by 6.2 ms, with overlapping
476.3–521.6 and 497.2–541.0 ms ranges. Kernel setup was 0.2 ms faster.
No extra upload or packing step was introduced.

## Decision

Use full fusion on the [supported one-row Q4 graph](inference.md#single-token-ffn).
Every isolated pair favored fusion, including against matched word loads.
Much of the GGUF improvement came from word loads. Fusion alone still
reduced isolated time and improved median decode against M in both runs.
Dawn showed consistent gains for both layouts. Chrome split had clearer
benefits for the isolated operation and short-prompt total time than for
decode alone. Its initial short and long decode wins were 4/7 and 2/7,
then 5/7 and 5/7. The ranges overlap substantially. Treat Chrome split
decode as inconclusive. Long TTFT uses the unchanged batch graph and
varied even between controls. On Chrome split, integrated long total
was 0.3 ms slower at the median despite five paired wins, with ranges
202.2–215.3 and 202.1–212.9 ms. There is no clear long-prompt improvement
on that configuration. These results cover one M4 Max only.

The shared implementation has no vendor filter for fusion. Passing
`false` as the sixth argument to [prepare](../src/qwen.js) preserves
unfused execution for diagnostics and the standalone layout benchmark.
The [validation record](evidence/fusion/validation.md) covers fallback,
correctness and remaining checks.
