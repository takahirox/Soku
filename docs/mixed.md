# Q4 projection experiments for #35

See [batched QKV and FFN fusion](combined.md) for the subsequent prefill changes.

## Acceptance fixed before screening

Use the [scaling reference](scaling.md#correctness-criteria) with unchanged
FP32 checks on the 16 counting steps. Compare full 151936-element vectors
at identical positions, feeding the oracle continuation even on disagreement.
For mixed arithmetic require finite values, RMS ≤ 0.1 and maximum absolute
error ≤ 0.5 **at each step** against expanded llama.cpp FP32, and exact
greedy IDs whenever its margin exceeds 1.0. Apply the same limits after
prefill and on cached decode, including Japanese, arithmetic, English
explanation and long inputs. Record every disagreement. Require valid
Series 3 outputs and matching continuations for generation comparisons.
Review free generations against A and reject material quality loss.
A failed numerical or quality gate disqualifies adoption regardless of time.

## Reproduce

Use the [reference Mac and oracle build](scaling.md#run-the-checks) with a
freshly compiled `tests/reference.cpp`. In addition to the scaling checks,
run these from a clean source tree.

```sh
npm run test:prefill
npm run test:mixed
npm run bench:mixed -- --mode screen
npm run bench:mixed -- --mode final
npm run bench:mixed -- --mode production
node bench/tiles/report.js --mixed artifacts/run-mixed-{final,production}-*.json
npm ci --ignore-scripts --prefix bench/compare
npm run bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
```

Use a fresh artifacts directory for the last two commands or pass just the
three new files to the report. To restrict a run to 3B, pass `-- 3` to
the test or append `--model 3` to a benchmark. Change `--tag run` for
repeats. The verification records are `artifacts/mixed-scaling-*.json`.
The [plans](../bench/mixed/plans.js) freeze the finalists so that new
screening noise cannot silently change what gets verified.

## Arithmetic and scheduling

A is the previous 16 × 32 × 32 FP32 schedule. B changes staging and
weight expansion only. C changes geometry only. D applies B's arithmetic
to C's schedule. R tests a separate change to B, storing a second copy
of normalized activations in FP16 for reuse by Q/K/V and gate/up.
All use 64-ID chunks. No changes to serialized weights, hashes, output
heads, single-row projections, residuals, normalization, attention, KV or
greedy selection. The 0.5B FP16 checkpoint stays serial.

The scale is already binary16. Subtract eight from each code, multiply the
four signed values by that scale in binary16 and stage both halves of
the word. Clamp activations to ±65504 before narrowing. Widen before the
dot product to avoid half product overflow and accumulate in FP32.
This relies on the supported Q4 checkpoints having representable scaled
weights. The independent [operator checks](../tests/panels.js) use
DataView decoding, Math.f16round and Math.fround, including sparse extreme
inputs, both layouts and real matrix dimensions. R adds two conversion
dispatches per layer per chunk and one reusable 64 × width × 2 byte buffer
(114688, 196608 or 262144 bytes). The conversions are included in generation.

The [screen](../bench/mixed/plans.js) tests 64 lanes with four output channels per
lane and one to four tokens. Workgroup storage in bytes is
(tokens + channels) × K × element bytes. A wider K panel reduces the
two barriers per panel from 688 per 3B down projection workgroup at K=32
to 344 or 172, while consuming more workgroup memory at a fixed tile.
Both register use and shared storage can affect occupancy. No occupancy,
physical bandwidth or individual stall counters were measured.
The across variant loads one word across adjacent channels, the other
variants read contiguous words within a channel.

## Measurement boundaries

The screen rebinds the first layer's seven projections at 32 live rows
after a real prefill. Each sample times one pass of 16 dispatches with
WebGPU timestamps divided by 16. Where unavailable the timer spans
encoding through queue completion after draining. Drop one warmup and
retain seven measurements. These are isolated shader costs on resident
buffers. The projection outputs are discarded. Conversion, graph scheduling,
output selection and readback are measured in full generation.

The [runner](../bench/tiles/workload.js) loads a separate verified model per
arm, records setup and first use at 225, then warms each fixture. Rotate
the order and reverse it in the second cycle. Use ten paired rounds for
five arms and eight for A versus production (P). Generate from position
zero on every request. Stop three additional 480-ID requests immediately
after submission and time through queue drain. Verify a fresh short request.
Requested bytes are WebGPU buffer sizes, excluding timestamp diagnostics.
TTFT includes tokenization through first greedy ID, decode spans first to
last ID and total covers the whole call including streaming. Check every
trial against [comparison metrics](../bench/compare/protocol.js) and require
matching IDs within and across backends. Only the separate Series 3 refresh
is a cross-engine comparison.

## Accuracy results

[0.5B](evidence/mixed/mixed-scaling-0.5.json),
[1.5B](evidence/mixed/mixed-scaling-1.5.json) and
[3B](evidence/mixed/mixed-scaling-3.json) passed on Chrome and Dawn at
`7f4699c`. D was loaded through production defaults. Both runtimes
returned identical trial data and reproduced the earlier forced trials
at `ea17c3b`. A and C had
the same errors, as did B, D and R. Values below are the largest
per-step errors against independently expanded llama.cpp FP32 weights.
The A/C counting bound includes the serial control. Agreement counts
cover every compared position, with the high-margin subset in parentheses.

| Size | A/C max | Mixed max | Mixed RMS | Greedy matches |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 0.000108 | 0.025813 | 0.004650 | 36/36 (33/33) |
| 1.5B | 0.000392 | 0.040708 | 0.010822 | 35/35 (34/34) |
| 3B | 0.000332 | 0.034180 | 0.005505 | 35/35 (35/35) |

Each check includes the 16 counting steps, then up to four steps per
additional prompt (stop at EOS). The added prompts ask for Japan’s capital
in Japanese, 17 + 26, an explanation of floating ice, the last color in a
279-ID list and the Series 3 padded counting task. The five 24-token-budget
free generations matched A exactly for every model and arm. The two larger
models correctly identified purple and explained density. The 0.5B model
answered green and gave an incomplete ice explanation in every arm.
All answered Tokyo and 43 correctly. This small sample bounds the claim
to the tested prompts.

On separate 33/63/64/65/225/480/511-ID boundary probes, compare prefill
and one teacher-forced decode to A. C matched exactly. The worst mixed
max/RMS by increasing size were 0.015715/0.003343, 0.041013/0.010888
and 0.034226/0.005652 with zero greedy mismatches. Changing future rows
left the tested prefix unchanged. Cancellation after submission followed
by a fresh prompt reproduced its initial logits, and injecting a graph
setup failure recovered the 16 × 32 × 32 FP32 path. Masking shader-f16
did too. Both recoveries matched A exactly over all 16 counting steps
on every size and backend. These checks supplement
the [unchanged direct GGUF criteria](scaling.md#correctness-criteria).

## Screening results

Raw timestamp data for all eight schedules and both precisions are below.

| Size | Chrome | Dawn |
| --- | --- | --- |
| 0.5B | [screen](evidence/mixed/run-mixed-screen-0.5-chrome.json) | [screen](evidence/mixed/run-mixed-screen-0.5-dawn.json) |
| 1.5B | [screen](evidence/mixed/run-mixed-screen-1.5-chrome.json) | [screen](evidence/mixed/run-mixed-screen-1.5-dawn.json) |
| 3B | [screen](evidence/mixed/run-mixed-screen-3-chrome.json) | [screen](evidence/mixed/run-mixed-screen-3-dawn.json) |

3B Chrome medians in ms per projection at 32 rows illustrate the tradeoff.
At FP32 the down projection took 0.6226 with the original tile, 0.6636
with K=64 alone, 0.6554 with K=64 and across-channel loads, 0.5898 with
16 channels and K=64, and 0.9503 with 16 channels and K=128. The
barrier count alone does not predict the winner. With FP16 staging the
16-channel K=64 tile reduced K projection from 0.0778 to 0.0573 and down
from 0.5202 to 0.4342. For gate, 32 × 32 × 32 reduced 0.2540 to 0.2130.
The 1.5B down projection benefited more from deeper panels, while the
smaller model's gate favored the original shape.

| Size | Q/K/V | Attention output | Gate/up | Down |
| --- | --- | --- | --- | --- |
| 0.5B | 16 × 16 × 64 | 16 × 32 × 32 | 16 × 32 × 32 | 16 × 16 × 64 |
| 1.5B | 16 × 16 × 64 | 16 × 16 × 64 | 32 × 32 × 32 | 16 × 16 × 128 |
| 3B | 16 × 16 × 64 | 16 × 16 × 64 | 32 × 32 × 32 | 16 × 16 × 64 |

These are the C and D finalists (tokens × channels × K). The raw
screen files and [paired results](mixed-results.md) include the measured
revision for each size. The smaller screens used `ff4289a`, their finals
used `487be89`, and the noisy 0.5B Chrome measurement was repeated with
both backends at `206e018`. The 3B screen at `206e018` led to the
64-element down panel tested at `ea17c3b`.

## Decision

Adopt D for supported Q4 graphs on both backends. The [full trial tables](mixed-results.md)
include first use, setup, warm ranges, cancellation, operators, submitted
work and raw records. Use the exact unforced default P for confirmation.
All trials met the existing generation metrics and produced the same ID
sequence for a given size and fixture. The hardware was the Series 3
M4 Max, Chrome 159.0.8154.113 and native Dawn via webgpu 0.6.2.

| 3B 225 → 17 median first ID (ms) | A | B | C | D | R |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chrome | 387.1 | 346.3 | 442.3 | 318.2 | 324.0 |
| Dawn | 447.5 | 410.9 | 494.8 | 387.7 | 388.4 |

D beat A in 9/10 Chrome pairs and 8/10 Dawn pairs, and in 10/10
on each backend at 480. C lost all ten primary pairs on each backend
despite the isolated 32-row wins. Those runs exercise 64-row chunks
and a tail, with different workgroup counts and competing costs across
the graph. Keep A for recovery. Reuse helped R versus B on 3B. D had
similar or lower primary medians without R's extra dispatches and
storage. There is insufficient evidence to add reuse to D. The first
0.5B Chrome 480-ID comparison was noisy (218.0 ms A vs 218.5 D).
The repeat measured 159.5 vs 127.4 and the production confirmation
also favored the new schedule.

### Production confirmation

Eight paired rounds per case at `7f4699c3acfe4eb3d3b8ed721a176270a7bb4db9`.
The runner passed no geometry override for P and checked the effective
shapes, feature, chunk and lack of fallback. Each cell gives A → P median
milliseconds. The two 42-ID columns give TTFT at budgets 17 and 49.

| Size | Backend | 225 TTFT | 480 TTFT | 42 short | 42 extended | 225 total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B | Chrome | 77.9 → 61.4 | 172.1 → 137.0 | 17.7 → 13.7 | 17.2 → 13.6 | 169.9 → 154.1 |
| 0.5B | Dawn | 80.0 → 63.7 | 177.8 → 142.2 | 18.3 → 14.1 | 18.0 → 13.7 | 174.6 → 158.9 |
| 1.5B | Chrome | 218.6 → 169.1 | 480.1 → 373.5 | 49.1 → 41.0 | 48.2 → 40.0 | 402.2 → 353.7 |
| 1.5B | Dawn | 205.7 → 161.3 | 476.5 → 380.3 | 49.0 → 40.8 | 45.2 → 38.9 | 396.6 → 354.8 |
| 3B | Chrome | 402.5 → 353.7 | 888.3 → 687.5 | 80.6 → 71.3 | 81.0 → 70.3 | 668.9 → 623.9 |
| 3B | Dawn | 407.0 → 343.3 | 883.5 → 734.3 | 85.0 → 81.0 | 81.9 → 67.7 | 735.7 → 646.0 |

P won all eight primary and 480-ID pairs on both 3B backends. The 3B
short Dawn win count was only 4/8. Treat that difference as inconclusive.
Median decode durations over all workloads changed by −4.2% to +3.2%.
Median stop drain and first-use TTFT decreased at every size on both
backends. Startup is a single load per arm in fixed order, sensitive to
caches and scheduling. For example, 1.5B Dawn ready time rose from
1758 to 1900 ms while lazy batch setup fell from 16.6 to 15.5 ms.
No startup speedup is claimed. A and P requested the same GPU bytes
(440090560, 1097207744, 2038832576 by increasing size) and the same
dispatch and submission counts. Only workgroup sizes and work per
dispatch changed within these projections. See the [Series 3 refresh](benchmarks.md)
for separate cross-engine results.

Regenerate the archived paired tables from the repository root.

```sh
node bench/tiles/report.js --mixed docs/evidence/mixed/*-{final,production}-*.json > docs/mixed-results.md
```

## Validation record

The production measurements and [Series 3 report](benchmarks.md) use
`7f4699c`. Later changes add documentation and evidence and trim the final blank
line from the mixed report.
On the reference Mac with Node 26.12.1 and npm 11.20.0 the local
workflow checks passed, including `npm ci --ignore-scripts`,
`npm run build`, `npm test` (46 tests) and `npm run test:smoke`.
The two model commands verified all four SHA-256 values.
`npm run test:gpu`, `npm run test:real`, `npm run test:prefill`,
`npm run test:scaling` and `npm run test:mixed` passed. The shader strings
for embedding, gather, one-row and original four-row Q4 operations
matched the upstream revision. Checkpoint definitions, Q8 and Q6_K
output kernels and the original oracle fixture are unchanged.

The Series 3 comparison used the existing protocol and regenerated
byte-for-byte. At 225 → 17 on 3B the median first ID was 348.2 ms for
Soku and 353.9 ms for WebLLM. The ranges overlap. Engine formats,
precision and runtime differences prevent attribution to any single
kernel. The report preserves the earlier archives and shows N/A for
invalid 1.5B Transformers.js output and the unsupported 3B graph.
