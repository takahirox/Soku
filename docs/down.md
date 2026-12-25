# FP32 register tiles and split-K for Q4 prefill

The [subgroup study](subgroups.md) times activation shuffles with the
selected eight-way split and includes the final reduction in each sample.

[Issue #49](https://github.com/takahirox/Soku/issues/49) tests whether
changing the inner arithmetic and distributing a long reduction among
workgroups improves time to the first ID. The comparison with WebLLM
uses different checkpoints. Only the matched Soku trials isolate these changes.

## Schedules and safety

Each lane widens four channel vectors from the same FP16 workgroup
panel. The [register variant](../src/q4.js) transposes their components
into four FP32 vectors across channels. For each owned row it broadcasts
one widened activation at a time and performs four vector FMAs. It can
reuse those transposed weights across rows. The dot control accumulates
four four-element dots. The generator also tests two and four adjacent
K steps per loop iteration. Neither the source instruction nor timing
establishes how Metal lowers dot or FMA. Native instructions, register
counts, cache traffic and physical peak device memory were unavailable.

For P parts and L whole panels, part p owns panels from floor(pL/P)
inclusive to floor((p+1)L/P) exclusive. Adjacent endpoints coincide
and the outer endpoints are 0 and L. Checked shapes divide K, so even
the short ranges end on complete 32-weight blocks. All lanes participate
in both barriers of every local iteration. Group Y encodes row tile
times P plus p. Each lane owns unique vectors in [row, part, channel]
order. Neither bias nor the residual enters a partial. A subsequent
[dispatch](../src/down.js) reads all parts in fixed order, combines
FP32 vectors and finishes each live output once. The screen also tests
a fixed balanced tree. Dispatch ordering in the same pass separates
writers from readers without atomics or a host round trip.

For 3B down (11008 × 2048), K=64 gives 172 panels. Eight parts have
21 or 22 panels and at most 44 barriers per workgroup instead of 344.
The 16-row, 32-channel tile uses 6144 workgroup bytes and 64 lanes,
each computing two rows by four channels. At 32 rows it launches
64 × 16 partial groups followed by 8 × 32 reduction groups. At 64 rows
both Y dimensions double. The original 16 × 16 tile uses 4096 bytes,
one row per lane and 128 × 2 or 128 × 4 groups. At 32 rows both read
an estimated 25,362,432 logical Q4 bytes across row tiles. Logical
activation reads drop from 90,177,536 to 45,088,768 bytes. Partial
writes and reads add 4,194,304 bytes and residual read/write takes
524,288 bytes. These estimates count repeated operands, ignore caches
and assume 18 bytes per block. See each screen record for padded rows,
group counts and byte estimates.

## Reproduce

Use the [reference Mac](scaling.md#series-3-protocol), Node 26.12.1,
npm 11.20.0, llama.cpp build 10566 (bb4caa754), Chrome 159.0.8154.113
and native webgpu 0.6.2. Start with a clean measured checkout, an empty
artifacts directory and an idle GPU. Run serially. The [activity
wrapper](../bench/tiles/quiet.py) samples IOAccelerator client time by
process ancestry every two seconds, waiting for three intervals of at
most 150 ms before launch as in [the reuse study](reuse.md). It can
miss transient clients. Retain the JSON before repeating with another tag.

```sh
npm ci --ignore-scripts
npm run build
npm test
npm run test:smoke
npm run test:gpu
npm run models
npm run models -- 1.5b 3b
mkdir -p artifacts
c++ -std=c++17 -O2 -I/opt/homebrew/include tests/reference.cpp -L/opt/homebrew/lib -lllama -o artifacts/reference
npm run test:real
npm run test:prefill
npm run test:scaling
npm run test:mixed
npm run test:combined
npm run test:attention
npm run test:precision
npm run test:reuse
npm run test:down
python3 bench/tiles/quiet.py artifacts/probe-activity.json bench:down -- --mode screen --tag probe
python3 bench/tiles/quiet.py artifacts/final-activity.json bench:down -- --mode final --model 3
python3 bench/tiles/quiet.py artifacts/repeat-activity.json bench:down -- --mode final --tag repeat
python3 bench/tiles/quiet.py artifacts/production-activity.json bench:down -- --mode production
node bench/tiles/reuse-report.js artifacts/*-down-{final,production}-*.json
npm ci --ignore-scripts --prefix bench/compare
python3 bench/tiles/quiet.py artifacts/compare-activity.json bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
npm run bench:report -- "$(find docs/evidence/compare -name '*.json' | sort | tail -1)"
git diff --exit-code -- docs/benchmarks.md
```

The [resident screen](../bench/tiles/down.js) prefills prefixes of the
verified long fixture and pairs the final layer's retained gated input
with that layer's actual weights. Each timestamp pair surrounds 16
complete operators in one pass, including every reduction. Clearing
the separate residual, query resolution, readback and validation lie
outside. The warmup checks all live outputs. Each series rotates eight
arms through every position. The additional 32-row projection probes
use layer-zero weights on resident slab operands, as in #47. They use
separate outputs for Q, K and V and retain SwiGLU and its FP16 store.

The [generation trials](../bench/tiles/workload.js) load one resident
model per arm, verify identical checkpoint hashes, prompt IDs, full
continuations and dispatch paths, then rotate and reverse arm order
over eight rounds. First use and warmups are separate. Ready time
includes local read, verification, packing, upload, setup and queue
drain. OS and driver caches persist. First use includes lazy batch
setup. Host prefill includes final prediction and readback. TTFT ends
at the first ID. Decode excludes that ID. Total includes streaming.
The 480-ID stop probe aborts after one slab submission, checks no ID
escaped, drains and immediately generates 17 IDs from 42 on the same
model. Separate timestamp replays sum actual slab body passes, excluding
the final copy, output head, selection, readback and host waits.

## AC1 and AC2 — correctness

[Operator records](evidence/down/down-operators.json) cover 384 cases
per backend plus fused projection checks. The [CPU reference](../tests/down.js)
reads signed scales and nibbles from GGUF independently. It rounds staged
operands to half and computes widened products and FP32 sums. A distinct
output channel selects each K block on an all-ones row. Another sums the
entire row exactly, exceeding the range where a half accumulator can
represent unit increments. Tests also cover negative and extreme inputs,
write, bias, residual, both layouts, 35 live rows, uneven partitions,
all screened reduction strategies and untouched tails after reduction.
[Unit tests](../tests/down.test.js) check dispatch shapes and resource limits.

The [3B](evidence/down/down-scaling-3.json),
[1.5B](evidence/down/down-scaling-1.5.json) and
[0.5B](evidence/down/down-scaling-0.5.json) results preserve the
[FP32](scaling.md#correctness-criteria) and
[mixed](mixed.md#acceptance-fixed-before-screening) gates. The counting
and five extra prompts compare all logits against expanded llama.cpp FP32.
Boundary cases compare 33/63/64/65/225/480/511 IDs and one cached step
against the FP32 panel graph. Across arms and sizes the largest RMS was
below 0.01161 and the largest absolute error below 0.05487. Every checked
greedy ID matched. Free generations matched the control. 3B D differed
numerically on all 49 vectors per backend, with worst RMS below 0.00505
and maximum below 0.02573 against the references. Future-token isolation,
abort, fresh request and feature masking passed. Injecting a failure
during reduction setup restored the original 3B plan, buffer count and
exact logits. The allocation and pipeline cache participate in the
existing optional graph transaction.

## AC3 — resident timings

Median µs per complete down operation in the expanded
[Chrome](evidence/down/wide-down-screen-3-chrome.json) and
[Dawn](evidence/down/wide-down-screen-3-dawn.json) screen on `4d52ffd`.
The first [Chrome](evidence/down/run-down-screen-3-chrome.json) and
[Dawn](evidence/down/run-down-screen-3-dawn.json) screens on `823f9c7`
used fewer tail configurations. The screen includes unsplit dot
controls at both widths. The 32-channel tile doubles row reuse per lane
at 64 lanes.

| Rows | Arithmetic | Channels | Parts | Chrome | Dawn |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | dot | 16 | 1 | 409.6 | 409.6 |
| 32 | FMA | 16 | 1 | 401.4 | 401.4 |
| 32 | dot | 32 | 1 | 516.1 | 512.0 |
| 32 | FMA | 32 | 1 | 493.6 | 491.5 |
| 32 | dot | 32 | 8 | 200.7 | 204.8 |
| 32 | FMA | 32 | 8 | 194.6 | 194.6 |
| 64 | dot | 16 | 1 | 546.8 | 548.9 |
| 64 | FMA | 16 | 1 | 528.4 | 532.5 |
| 64 | dot | 32 | 1 | 505.9 | 510.0 |
| 64 | FMA | 32 | 1 | 495.6 | 499.7 |
| 64 | dot | 32 | 8 | 368.6 | 372.7 |
| 64 | FMA | 32 | 8 | 340.0 | 344.1 |

The narrow four-way dot improved 32 rows but lost at 64. A tree
reduction did not recover that loss. Unrolling four steps on the
original tile improved 32 rows and hurt full slabs. With 32 channels,
128 lanes helped unsplit FMA at 32 rows, but 64 lanes and eight parts
won the joint screen at both lengths. With one live row Chrome took
102.4 µs versus 409.6 for the control. At 33 it took 262.1 versus
450.6. All four selected 32/64-row comparisons won eight of eight.

The additional [Chrome](evidence/down/probe-down-screen-3-chrome.json)
and [Dawn](evidence/down/probe-down-screen-3-dawn.json) probes on
`0f02710` compared FMA alone at the existing geometry. On Chrome
QKV went from 112.6 to 106.5 µs (4/8 wins), attention output from
98.3 to 94.2 (6/8), fused gate/up/SwiGLU from 479.2 to 434.2 (8/8).
Dawn wins were 5, 5 and 8 respectively. The fused result warrants
separate generation trials. Only down participated in the end-to-end
factorial, so other projections retain their original kernels.

## AC3 and AC4 — generation and selection

A is the previous production path, B wide unsplit FMA, C wide eight-way
dot and D wide eight-way FMA. A was unforced for the original runs and
is now frozen in the [runner](../bench/tiles/down.js). B, C and D use
32 channels. Differences from A therefore include geometry. Compare
D with C for arithmetic at fixed split geometry and D with B for
partitioning at fixed arithmetic. The table gives median TTFT in ms.

| Run | Backend | IDs | A | B | C | D |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [First](evidence/down/run-down-final-3-chrome.json) | Chrome | 225 | 242.32 | 239.54 | 220.12 | 218.06 |
| First | Chrome | 480 | 493.38 | 477.23 | 444.00 | 432.85 |
| [First](evidence/down/run-down-final-3-dawn.json) | Dawn | 225 | 321.86 | 302.15 | 276.13 | 279.16 |
| First | Dawn | 480 | 609.36 | 579.98 | 548.82 | 537.98 |
| [Repeat](evidence/down/repeat-down-final-3-chrome.json) | Chrome | 225 | 285.39 | 286.16 | 270.40 | 246.01 |
| Repeat | Chrome | 480 | 554.96 | 511.36 | 472.03 | 489.56 |
| [Repeat](evidence/down/repeat-down-final-3-dawn.json) | Dawn | 225 | 321.79 | 295.87 | 276.30 | 292.26 |
| Repeat | Dawn | 480 | 626.75 | 607.88 | 537.17 | 537.58 |

B alone lost on short Chrome prompts. C supplied most of the speedup.
D's incremental gain over C varied, especially on Dawn. D delivered
the fastest resident times and consistently improved both primary
workloads over A. The first generation run used `11b3c9e`, the repeat `0f02710`
with additional operator probes. The [first](evidence/down/final-activity.json)
and [repeat](evidence/down/repeat-activity.json) traces show bursts
of other activity. Treat absolute times, especially repeat loading
and Dawn outliers, with caution.

## AC4 — unforced default against A

**Adopt the wide eight-way FP32 FMA down kernel for 3B only.**
On measured revision `ba873dbb2109fb09950a2f5464fda6b3d6227ec1`,
the first unforced [Chrome](evidence/down/run-down-production-3-chrome.json)
and [Dawn](evidence/down/run-down-production-3-dawn.json) tests lowered
both primary TTFT medians. Dawn's 225-ID total was nearly flat at
510.81 → 512.84 ms. [Activity](evidence/down/production-activity.json)
rose during the run. We therefore repeated both studies on quieter
hardware. To reproduce the additional runs, use the following commands.

```sh
python3 bench/tiles/quiet.py artifacts/quiet-final-activity.json bench:down -- --mode final --model 3 --tag quiet
python3 bench/tiles/quiet.py artifacts/quiet-production-activity.json bench:down -- --mode production --model 3 --tag quiet
```

The [quiet factorial](evidence/down/quiet-final-activity.json) logged
228.52 s of runner time and 0.93 s of other GPU time from the first
runner sample. On [Chrome](evidence/down/quiet-down-final-3-chrome.json)
the 225/480 TTFT medians for A, B, C and D were 275.76/545.10,
276.20/522.70, 247.03/485.69 and 248.71/481.24 ms. On
[Dawn](evidence/down/quiet-down-final-3-dawn.json) they were
272.33/529.18, 262.26/510.07, 243.35/470.59 and 244.45/471.95 ms.
Both split variants won at least seven pairs against A on each primary
case. These data support the combined schedule over A. They leave
the incremental generation advantage of explicit FMA over wide split
dot uncertain.

The [quiet production repeat](evidence/down/quiet-production-activity.json)
logged 114.97 s of runner time and 0.68 s of other GPU time. Medians
below show A → unforced P. Wins count lower first-ID latency out of eight.
GPU body times come from independent replays on the primary prompts.
They can exceed host medians from a different set of samples.

| Backend | IDs | TTFT ms | Wins | GPU body ms | Decode ID/s | Total ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Chrome](evidence/down/quiet-down-production-3-chrome.json) | 225 → 17 | 257.06 → 222.50 | 8 | 259.06 → 227.38 | 63.11 → 62.38 | 508.10 → 481.20 |
| Chrome | 480 → 17 | 530.73 → 461.14 | 8 | 548.63 → 466.45 | 49.15 → 49.98 | 858.66 → 784.73 |
| Chrome | 42 → 17 | 54.13 → 48.56 | 8 | — | 78.70 → 78.95 | 257.34 → 251.11 |
| Chrome | 42 → 49 | 54.49 → 48.60 | 8 | — | 77.18 → 76.54 | 675.52 → 675.28 |
| [Dawn](evidence/down/quiet-down-production-3-dawn.json) | 225 → 17 | 292.74 → 239.75 | 7 | 293.93 → 256.21 | 55.52 → 59.81 | 601.25 → 509.28 |
| Dawn | 480 → 17 | 565.06 → 533.87 | 7 | 603.19 → 531.60 | 45.67 → 44.89 | 950.83 → 924.88 |
| Dawn | 42 → 17 | 59.01 → 54.42 | 6 | — | 74.15 → 73.98 | 278.73 → 272.41 |
| Dawn | 42 → 49 | 59.00 → 54.39 | 7 | — | 66.68 → 65.57 | 790.16 → 791.58 |

Dawn still had outliers, including 699.55 ms to first ID in a 480-ID
trial. No consistent decode penalty emerged. The longer decode budget
dilutes the prefill savings. The quiet runs also checked one-time costs
and cancellation. Times in ms are single observations through first
use, then medians for stop and restart.

| Backend | Ready | Setup | Batch setup | First TTFT | Stop | Restart TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | 2292 → 2117 | 253 → 127 | 9.16 → 4.54 | 253.50 → 219.00 | 68.61 → 58.94 | 63.19 → 55.91 |
| Dawn | 1956 → 1823 | 11.59 → 9.31 | 10.68 → 12.63 | 256.56 → 232.94 | 101.25 → 68.92 | 75.56 → 62.24 |

Load order is fixed. The noisy repeat had Chrome ready time of
3068 → 6626 ms, which did not recur. Weight conversion and upload
are unchanged. The only additional allocation happens during lazy batch
setup. Requested peak model buffers rose from 2,034,343,360 to
2,038,537,664 bytes including 4 MiB of reusable partials. CPU staging
stays at 36 MiB. These totals exclude timing probes and driver overhead.
For 42/225/480 IDs prefill dispatches increased from 301/1180/2352 to
337/1324/2640. Submissions stayed at 1/4/8, plus one per subsequent ID.

[0.5B Chrome](evidence/down/run-down-production-0.5-chrome.json),
[0.5B Dawn](evidence/down/run-down-production-0.5-dawn.json),
[1.5B Chrome](evidence/down/run-down-production-1.5-chrome.json) and
[1.5B Dawn](evidence/down/run-down-production-1.5-dawn.json) compare
the same earlier plan to the unforced smaller defaults. Primary
TTFT medians differed by at most 4.7 ms. Smaller experiments remain
controls. The 1.5B short trials were variable and the study targeted
the 3B contraction. Neither the FP16 checkpoint nor decode uses this
schedule.

## AC5 — browser comparison and validation

The regenerated [Series 3 report](benchmarks.md) and
[raw comparison](evidence/compare/2026-12-25T04-28-34.031Z.json)
use the same runtime revision as the quiet repeats, with no protocol
change. [Activity](evidence/down/compare-activity.json) was sampled
externally. At 225 → 17 Chrome measured 202.7 ms to first ID for Soku
and 179.8 ms for WebLLM. Soku's previous 229.1 ms remains in the
[archive](evidence/compare/2026-12-24T15-18-32.829Z.json).
Transformers.js generated invalid 1.5B output and could not initialize
the 3B ONNX Add node with mixed float and float16 inputs. The report
excludes these results and leaves unsupported counters such as
wllama first-ID timing unavailable. Soku and wllama continuations
matched. Cross-engine timing does not establish the kernel effect.

See the [raw files](evidence/down/) and [local checks](evidence/down/checks.txt).
Hosted CI requires a published head and remains a pre-merge check.
Verify Pages only after merge and Issue closure.
