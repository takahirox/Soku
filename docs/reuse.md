# Q4 packing and grouped-query attention for 3B

[Issue #47](https://github.com/takahirox/Soku/issues/47) asks whether
changing weight order or sharing K/V across query heads helps the current
3B prefill. The browser comparison uses different checkpoint formats.
Only matched runs of Soku can isolate these changes.

**Decision — keep split weights and the four-row, single-head combined
attention kernel.** Packing increased conversion cost and reduced decode
throughput. Cross-head sharing sped up individual attention dispatches
but its first-ID gains varied across prompts, runs and backends. All
candidates remain opt-in. No checkpoint, product, cache, context,
sampling or default selection changes were made.

## What runs

* A loads the unforced default, including the selected combined attention
  kernel, FP16 normalized and gated stores and FP32 products. The
  [frozen plan](../bench/tiles/precision.js) supplies assertions.
* B packs transformer Q4 matrices into 16-channel tiles with 64 weights
  along K. The [operator screen](../bench/tiles/reuse.js) also tests K=32,
  GGUF and split. Each shard has one code plane and one scale plane in
  tile, panel, local channel, block order. Four adjacent lanes read the
  four words of an aligned 16-byte block. K=64 puts both scales for a
  channel in one aligned word. K=32 pairs adjacent channels. Both preserve
  the existing workgroup arrays, dequantization and reduction order.
  The decode kernels address the same bytes. The embedding and output
  shards keep their original layouts. One reusable CPU scratch shard
  suffices, and the GPU holds one copy of each tensor.
* C uses two rows and four heads per workgroup. Each stripe of 16 lanes
  owns a separate causal prefix, maximum, denominator and output.
  Workgroups never cross a KV head. Each group loads up to 16 keys,
  publishes scores, shares exponentials and recycles key space for values.
  Inactive stripes attend every barrier without reading Q or writing
  output. Two FP32 four-vectors per lane accumulate the 128 channels.
  The staged-query variant loads Q once, reusing the first key barrier.
  WGSL storage and lane counts are checked before dispatch. Physical
  register counts and cache traffic are unavailable through WebGPU.
* D combines B and C. In the alternate series B uses K=32 and C uses
  eight heads. The heads-only series compares both C variants with A.
  The smaller-model controls compare the existing
  default with its frozen plan. Serial attention and short-prompt
  selection stay fixed. Optional setup failures use the existing
  transactional rollback and compatible readers for any packed shards.

| Attention plan | Rows | Heads | Lanes | Workgroup bytes | Q |
| --- | ---: | ---: | ---: | ---: | --- |
| combined | 4 | 1 | 64 | 8704 | direct |
| h2 | 2 | 2 | 64 | 8704 | direct |
| h4 | 2 | 4 | 128 | 9216 | direct |
| h8 | 2 | 8 | 256 | 10240 | direct |
| h2r4 | 4 | 2 | 128 | 9216 | direct |
| h4q | 2 | 4 | 128 | 13312 | staged |

## Reproduce

Use the [Series 3 reference machine](scaling.md#series-3-protocol),
llama.cpp build 10566 and the pinned Node and npm versions. Commit the
measurement sources first. Run serially on idle hardware. Use an empty
artifacts directory and retain the JSON files before repeating.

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
node tests/scaling.js --alternate 3
npm run bench:reuse -- --mode screen
npm run bench:reuse -- --mode screen --tag repeat
npm run bench:reuse -- --mode final
npm run bench:reuse -- --mode alternate
npm run bench:reuse -- --mode final --model 3 --tag repeat
npm run bench:reuse -- --mode alternate --tag repeat
npm run bench:reuse -- --mode heads
npm run bench:reuse -- --mode heads --tag quiet
npm run bench:reuse -- --mode production --model 3
npm run bench:reuse -- --mode final --restart-only
npm run bench:reuse -- --mode alternate --restart-only
npm run bench:reuse -- --mode heads --restart-only
npm run bench:reuse -- --mode production --restart-only --model 3
npm run bench:reuse -- --mode final --restart-only --model 3 --tag repeat
npm run bench:reuse -- --mode heads --restart-only --tag repeat
node bench/tiles/reuse-report.js artifacts/*-reuse-{final,alternate,heads,production}-*.json
npm ci --ignore-scripts --prefix bench/compare
npm run bench:compare -- --model all
npm run bench:report -- artifacts/comparison-*.json
npm run bench:report -- "$(find docs/evidence/compare -name '*.json' | sort | tail -1)"
git diff --exit-code -- docs/benchmarks.md
```

The [operator checks](../tests/combined.js) read GGUF nibbles and scales
directly. The [attention reference](../bench/attention/operators.js)
uses scalar double precision and explicit softmax. The
[model checks](../tests/scaling.js) keep the [FP32](scaling.md#correctness-criteria)
and [mixed](mixed.md#acceptance-fixed-before-screening) gates, test
33/63/64/65/225/480/511 IDs, subsequent decode, future-token isolation,
cancellation, fresh requests, masked features and injected setup failure.

The resident screen replays the last 33-row slab at offset 192, with
32 rows for projections. It times 16 dispatches per pass and checks all
live outputs against the selected kernels. It uses separate output
buffers and checks Q, K and V independently. Times exclude packing.
The scalar attention tests also time different absolute prefixes.

The generation runner rotates then reverses arm order for eight paired
rounds after first use and warmup. All arms stay resident and submit
serially. Load includes local reading, hashing, packing, buffer upload
and setup. Packing and mapped-buffer upload are synchronous host
intervals. First use includes lazy batch setup. Neither OS file caches
nor driver caches are flushed. Buffer counts describe Soku allocations
per model, excluding driver internals. The separate timestamp replay
sums the slab body passes, excluding the output head, copies and CPU
waits. Host prefill includes those costs. TTFT ends at the first ID,
decode rate excludes it and total includes stream completion. The stop
probe aborts the 480-token request after the first submission, drains
the queue and checks that no output escaped. Immediately afterwards
the same model generates 17 IDs from the 42-token prompt. The runner
checks that the cancelled slab is still the only submission before
generation resets the counter. It compares every ID with the short
warmup and checks that Chrome and Dawn agree. Timestamp replays follow
all stop/restart pairs. The `--restart-only` runs retain first use,
warmups and the balanced stop schedule, skipping ordinary timed
rounds and timestamp replays.

## Evidence and correctness

All measurements use Apple M4 Max Mac16,5, 64 GiB, macOS 27.2.1
26B131, Chrome 159.0.8154.113, Node v26.12.1 and native webgpu 0.6.2.
The [raw records](evidence/reuse/) include model hashes, device
descriptions and exact source revisions. The initial operator screen
and small controls used `fc2484f`, the two factorial trials and their
repeats used `4125ba6`, and the heads-only comparison used `04f2d3b`.
The corrected restart measurements used `75b2ac4`.
All share source tree `efa1c8bb1f504c67b827c8d40b44be95f21d3fa3`.
The intervening commits added benchmark schedules, reporting and
correctness diagnostics.

* AC1 — [Packed projections](evidence/reuse/reuse-operators.json)
  and [attention](evidence/reuse/attention-operators.json) passed on
  Chrome and Dawn. CPU round trips include every binary16 bit pattern,
  nonzero offsets and a final short shard. The attention tests compare
  every output, check untouched padding, poison future cache entries and
  include finite extreme scores. Unsupported shapes and limits are
  covered by [unit tests](../tests/reuse.test.js).
* AC2 — [K=64 and four heads](evidence/reuse/reuse-scaling-3.json)
  and [K=32 and eight heads](evidence/reuse/alternate-scaling-3.json)
  passed on both backends. Worst RMS and maximum absolute errors across
  counting, additional prompts and boundaries were 0.00810 and 0.04241
  rounded up. Every checked greedy decision matched. C matched A on
  all 49 full vectors per backend. An extra bitwise probe first found a
  0.00002027 difference on cached decode in B. The records retain all
  36 differing vectors' error summaries per packed arm, with maximum
  difference below 0.000056. The additional serial FP32 check on each
  packed layout measured at most 0.000290 versus expanded llama.cpp,
  within 0.001. The original two direct Q4 exceptions remain as
  [documented](scaling.md#correctness-criteria). All generation arms
  produced matching IDs and passed prefix, restart and recovery checks.
  See also the [default Q4 and FP16 checks](evidence/reuse/results.json)
  and [split prefill verification](evidence/reuse/verify-prefill-split-chrome.json).

## AC3 — dispatch timing

Median microseconds per dispatch on the resident 3B screen, in Chrome /
Dawn order. Each row uses the same input buffers across layouts. The
[Chrome](evidence/reuse/repeat-reuse-screen-3-chrome.json) and
[Dawn](evidence/reuse/repeat-reuse-screen-3-dawn.json) records give
workgroup dimensions, schedules, individual times, ranges and paired wins.

| Projection | Split | GGUF | Tile K=32 | Tile K=64 |
| --- | ---: | ---: | ---: | ---: |
| QKV | 102.40 / 116.74 | 106.50 / 116.74 | 104.45 / 122.88 | 104.45 / 124.93 |
| Attention output | 79.87 / 67.58 | 79.87 / 69.63 | 81.92 / 69.63 | 79.87 / 69.63 |
| Gate/up/SwiGLU | 356.35 / 356.35 | 360.45 / 360.45 | 360.45 / 362.50 | 356.35 / 360.45 |
| Down | 413.70 / 417.79 | 434.18 / 436.22 | 425.98 / 430.08 | 428.03 / 430.08 |

Both packed layouts lost all eight down pairs on both backends. At
192 + 33 rows, attention took 90.11 / 90.11 µs for combined, 90.11 /
90.11 for h2, 73.73 / 77.82 for h4, 69.63 / 69.63 for h8, 77.82 /
77.82 for h2r4 and 73.73 / 73.73 for h4q. Both h4 and h8 won 12/12
pairs on each backend. The 256-lane h8 advantage narrowed or reversed
on full slabs in the independently generated operator cases. We took
h4 and h8 forward to evaluate their impact on the entire graph.

## AC3 and AC4 — matched generation

Use the monitored repeats below for the decision. The earlier
[final](evidence/reuse/run-reuse-final-3-chrome.json) and
[alternate](evidence/reuse/run-reuse-alternate-3-chrome.json)
runs and their Dawn counterparts are diagnostic. Initial device
utilization readings were high and the samples varied widely. For the
repeats, sample macOS IOAccelerator AppUsage accumulatedGPUTime every
two seconds, grouping the runner's process tree separately. Wait for
three quiet intervals before starting. We read `ioreg -a -r -c IOAccelerator -l`
and summed nanosecond deltas by IOUserClientCreator PID, using
`ps -Ao pid=,ppid=` for ancestry. Each of the last three two-second
intervals before launch had at most 150 ms of other activity. The [first](evidence/reuse/repeat-final-activity.json)
and [second](evidence/reuse/repeat-alternate-activity.json) repeats
recorded 2.16 and 1.16 seconds of other GPU activity against 211 and
224 seconds for the runner. These sampled counters can miss short-lived
clients. No sustained competing GPU workload was evident.

Tables show medians, with first-ID wins against A in parentheses. The
first four timings are first-ID ms. The raw files include each sample,
minima, maxima, paired deltas, setup, dispatch and submission counts.
Separate GPU replays can run at different clock rates from generation.

### K=64 and four heads

| Run | Arm | 225 ms (wins) | 480 ms (wins) | 42 → 17 ms | 42 → 49 ms | GPU ms 225 / 480 | Total ms 225 / 480 | ID/s 225 / 480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [chrome](evidence/reuse/repeat-reuse-final-3-chrome.json) | A | 241.6 | 484.1 | 65.7 | 65.2 | 223.7 / 467.4 | 478.4 / 782.8 | 67.6 / 53.4 |
| [chrome](evidence/reuse/repeat-reuse-final-3-chrome.json) | B | 247.3 (2) | 495.2 (0) | 66.3 | 66.0 | 227.5 / 476.8 | 498.5 / 806.6 | 63.4 / 51.3 |
| [chrome](evidence/reuse/repeat-reuse-final-3-chrome.json) | C | 239.6 (6) | 475.1 (8) | 65.5 | 66.5 | 221.5 / 456.7 | 478.3 / 773.5 | 67.5 / 53.6 |
| [chrome](evidence/reuse/repeat-reuse-final-3-chrome.json) | D | 247.0 (2) | 481.8 (7) | 67.0 | 68.9 | 224.3 / 463.1 | 497.8 / 797.6 | 63.8 / 50.9 |
| [dawn](evidence/reuse/repeat-reuse-final-3-dawn.json) | A | 268.2 | 518.5 | 68.1 | 69.0 | 253.1 / 532.1 | 546.1 / 830.3 | 60.2 / 51.3 |
| [dawn](evidence/reuse/repeat-reuse-final-3-dawn.json) | B | 293.2 (2) | 528.4 (2) | 67.7 | 69.4 | 254.5 / 549.1 | 571.4 / 853.4 | 57.9 / 49.3 |
| [dawn](evidence/reuse/repeat-reuse-final-3-dawn.json) | C | 278.5 (5) | 536.1 (4) | 65.3 | 67.5 | 257.5 / 519.1 | 537.5 / 868.7 | 62.6 / 49.4 |
| [dawn](evidence/reuse/repeat-reuse-final-3-dawn.json) | D | 272.7 (2) | 528.2 (3) | 67.9 | 68.9 | 256.2 / 525.3 | 548.1 / 857.0 | 58.1 / 49.2 |

### K=32 and eight heads

| Run | Arm | 225 ms (wins) | 480 ms (wins) | 42 → 17 ms | 42 → 49 ms | GPU ms 225 / 480 | Total ms 225 / 480 | ID/s 225 / 480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [chrome](evidence/reuse/repeat-reuse-alternate-3-chrome.json) | A | 258.1 | 505.5 | 68.4 | 67.3 | 263.9 / 540.8 | 503.4 / 808.9 | 64.5 / 52.7 |
| [chrome](evidence/reuse/repeat-reuse-alternate-3-chrome.json) | B | 264.2 (2) | 531.0 (1) | 68.9 | 67.9 | 268.8 / 550.5 | 525.2 / 856.4 | 58.9 / 49.2 |
| [chrome](evidence/reuse/repeat-reuse-alternate-3-chrome.json) | C | 262.8 (4) | 542.7 (5) | 68.1 | 67.7 | 254.9 / 529.8 | 515.6 / 865.2 | 63.3 / 50.6 |
| [chrome](evidence/reuse/repeat-reuse-alternate-3-chrome.json) | D | 262.0 (4) | 505.7 (4) | 69.3 | 70.1 | 260.2 / 536.4 | 533.0 / 833.4 | 58.1 / 48.6 |
| [dawn](evidence/reuse/repeat-reuse-alternate-3-dawn.json) | A | 287.4 | 565.4 | 78.4 | 73.5 | 257.0 / 537.0 | 561.7 / 886.3 | 58.8 / 49.9 |
| [dawn](evidence/reuse/repeat-reuse-alternate-3-dawn.json) | B | 294.3 (2) | 594.6 (1) | 73.3 | 78.0 | 268.9 / 549.5 | 581.6 / 946.5 | 55.0 / 46.1 |
| [dawn](evidence/reuse/repeat-reuse-alternate-3-dawn.json) | C | 288.5 (3) | 576.3 (3) | 80.1 | 75.4 | 259.6 / 536.6 | 566.6 / 922.4 | 58.7 / 45.9 |
| [dawn](evidence/reuse/repeat-reuse-alternate-3-dawn.json) | D | 299.7 (1) | 590.9 (3) | 74.7 | 76.9 | 262.6 / 521.8 | 580.6 / 948.1 | 56.8 / 45.0 |

### Attention alone, twelve pairs per candidate

| Run | Arm | 225 ms (wins) | 480 ms (wins) | 42 → 17 ms | 42 → 49 ms | GPU ms 225 / 480 | Total ms 225 / 480 | ID/s 225 / 480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [chrome](evidence/reuse/run-reuse-heads-3-chrome.json) | A | 255.3 | 503.5 | 56.9 | 60.8 | 242.1 / 497.2 | 512.1 / 815.9 | 63.3 / 51.5 |
| [chrome](evidence/reuse/run-reuse-heads-3-chrome.json) | H4 | 254.1 (6) | 499.9 (9) | 59.9 | 57.3 | 241.8 / 493.5 | 503.9 / 810.2 | 63.0 / 50.2 |
| [chrome](evidence/reuse/run-reuse-heads-3-chrome.json) | H8 | 250.4 (10) | 521.1 (9) | 57.7 | 58.9 | 236.7 / 486.1 | 501.5 / 844.9 | 63.3 / 50.4 |
| [dawn](evidence/reuse/run-reuse-heads-3-dawn.json) | A | 262.1 | 559.9 | 66.8 | 63.3 | 259.4 / 546.2 | 512.3 / 879.8 | 63.7 / 50.0 |
| [dawn](evidence/reuse/run-reuse-heads-3-dawn.json) | H4 | 270.1 (7) | 543.9 (8) | 60.4 | 60.8 | 261.5 / 537.5 | 530.5 / 894.2 | 63.5 / 49.3 |
| [dawn](evidence/reuse/run-reuse-heads-3-dawn.json) | H8 | 272.7 (9) | 525.8 (10) | 65.8 | 64.7 | 257.3 / 540.0 | 525.6 / 846.3 | 61.2 / 49.8 |

The extra comparison rotated and reversed three arms twice with
[GPU activity sampling](evidence/reuse/heads-activity.json). H8 won
10/12 Chrome pairs at 225 and 9/12 at 480, yet its 480 median and
total time rose. Dawn's 225 median rose with both H4 and H8. Reversals
are possible because paired wins count rounds and the medians sort
each arm independently. The Chrome H8 225 range was 228.70–352.66 ms
versus 233.48–338.15 for A. The Chrome H4 480 improvement from the
first monitored repeat came with a Dawn slowdown on that workload.
Neither plan consistently improved both primary requests across backends.

A [second Chrome run](evidence/reuse/quiet-reuse-heads-3-chrome.json)
and [Dawn run](evidence/reuse/quiet-reuse-heads-3-dawn.json) followed
the unusually tight production control below. Other GPU activity was
[0.54 seconds across the run](evidence/reuse/quiet-heads-activity.json).
Both candidates improved both first-ID medians in this repeat. At 480,
A/H4/H8 took 492.94/480.62/477.98 ms on Chrome and 559.11/537.92/551.10
on Dawn. At 225, Chrome improved from 251.33 to 241.60/243.13 ms,
while Dawn improved from 292.29 to 291.06/290.66 ms. Both candidates
took longer overall on Dawn at 225.

Pooling **within-round differences** from each monitored factorial
repeat and both heads-only comparisons gives 32 pairs per tile and
backend. H4 won 27/32 Chrome and 22/32 Dawn first-ID pairs at 480
(median deltas −12.64/−12.67 ms). At 225 it won 19/32 on each,
and Chrome 42 → 17 total latency rose by a paired median 4.43 ms
(12/32 wins). H8 won 25/32 and 22/32 at 480 and 22/32 and 20/32 at
225. Its 225 Dawn total time split 16/32, and 42 → 49 total time
rose by a paired median 9.40 ms on Dawn. The 480 signal is promising.
With the other primary workload changing direction, overlapping ranges,
and those short-request costs, these data do not justify a default
change. No percentage cutoff was used.

For the interaction, take the median of D − B − C + A first-ID ms
within each paired round. At 225 / 480, K=64 and h4 gave +9.31 / −2.30
on Chrome and −12.56 / −20.19 on Dawn. K=32 and h8 gave −8.78 /
−33.74 on Chrome and +10.92 / −23.28 on Dawn. These differences varied
with run order and timing noise. D consistently lost decode throughput
relative to A on the long requests in both monitored series. The
combination gave no repeatable advantage in total latency.

### Loading, cancellation and controls

One load and one first 225-token request per arm in the monitored K=64
run, in ms. Setup is the host interval from kernel compilation through
queue drain. Batch setup is included in first use.

| Runtime | Arm | Ready | Pack | Upload | Setup | Batch setup | First ID |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | A | 2371 | 492 | 121 | 272 | 9.0 | 254.3 |
| Chrome | B | 2392 | 632 | 142 | 139 | 7.1 | 255.0 |
| Chrome | C | 2268 | 523 | 39 | 130 | 3.6 | 245.6 |
| Chrome | D | 2259 | 606 | 35 | 129 | 3.0 | 247.9 |
| Dawn | A | 1823 | 460 | 142 | 11 | 10.0 | 252.8 |
| Dawn | B | 1958 | 619 | 133 | 9 | 9.6 | 257.8 |
| Dawn | C | 1581 | 433 | 130 | 9 | 9.4 | 247.9 |
| Dawn | D | 1738 | 602 | 133 | 9 | 9.7 | 256.6 |

A loads first, so setup and first-use comparisons include cache effects.
K=32 also raised B packing time, from 486 to 617 ms on Chrome and
460 to 667 ms on Dawn. The alternate Chrome C load took 4558 ms,
including 640 ms packing despite the unchanged split layout. This single
observation does not establish a cause. Each 3B graph used 2,034,343,360
Soku GPU buffer bytes and one 37,748,736-byte peak packing scratch.
At 42, 225 and 480 IDs the prefill dispatch/submission counts were
301/1, 1180/4 and 2352/8. Each additional generated ID costs one
submission.

With no change selected for smaller models, A and the frozen graph P
ran eight pairs. At 225 tokens on [0.5B Chrome](evidence/reuse/run-reuse-final-0.5-chrome.json)
and [Dawn](evidence/reuse/run-reuse-final-0.5-dawn.json), A/P took
47.83/47.44 and 46.93/46.89 ms. On [1.5B Chrome](evidence/reuse/run-reuse-final-1.5-chrome.json)
and [Dawn](evidence/reuse/run-reuse-final-1.5-dawn.json) the corresponding
medians were 123.72/123.68 and 127.14/126.75 ms.

### First request after cancellation

The earlier `reset` records followed GPU timestamp replays. In each
eight-round series, 16 full prefills per arm intervened between
cancellation and the short request. Those records remain in the archive
but the report excludes their restart timings. The corrected runs pair
each drained cancellation with its own short request. Each `reset`
record includes the stop round, drain time and submission count before
the restart. The report checks the pairings against `stopSchedule`.

Stop is median time from abort initiation through drain. Restart is
median time from the fresh request to its first ID, with minimum and
maximum in parentheses. All times are in ms. Wins count faster
restarts than A in the same round. Each series has its own A.

| Series | Arm | Chrome stop | Chrome restart | Wins | Dawn stop | Dawn restart | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K=64 + h4 | A | 70.58 | 52.19 (51.76–52.69) | — | 69.26 | 54.78 (52.48–55.04) | — |
| K=64 + h4 | B | 64.52 | 53.01 (52.89–53.61) | 0/8 | 64.40 | 55.73 (53.83–56.14) | 0/8 |
| K=64 + h4 | C | 63.69 | 51.99 (51.67–52.52) | 5/8 | 64.25 | 54.29 (52.90–70.75) | 5/8 |
| K=64 + h4 | D | 58.50 | 52.94 (52.75–56.29) | 0/8 | 58.74 | 55.89 (54.66–250.75) | 0/8 |
| K=64 repeat | A | 69.55 | 52.67 (51.68–53.80) | — | 71.14 | 54.24 (53.17–58.20) | — |
| K=64 repeat | B | 65.60 | 54.16 (52.84–55.21) | 0/8 | 66.71 | 54.91 (53.45–60.20) | 2/8 |
| K=64 repeat | C | 63.69 | 52.93 (51.36–53.58) | 7/8 | 67.11 | 55.34 (51.96–59.53) | 3/8 |
| K=64 repeat | D | 58.00 | 53.62 (52.57–54.63) | 0/8 | 62.88 | 56.71 (54.09–58.62) | 0/8 |
| K=32 + h8 | A | 69.85 | 51.80 (51.71–51.97) | — | 69.14 | 56.78 (52.63–64.06) | — |
| K=32 + h8 | B | 63.45 | 52.97 (52.92–53.14) | 0/8 | 72.54 | 58.22 (54.00–69.18) | 1/8 |
| K=32 + h8 | C | 62.83 | 51.70 (51.58–51.79) | 8/8 | 69.08 | 56.62 (51.96–67.78) | 2/8 |
| K=32 + h8 | D | 58.39 | 52.94 (52.84–53.47) | 0/8 | 70.71 | 59.02 (53.21–67.84) | 1/8 |
| Heads | A | 59.21 | 52.10 (51.63–57.38) | — | 92.13 | 65.67 (61.66–70.53) | — |
| Heads | H4 | 57.82 | 52.32 (51.66–57.36) | 6/12 | 72.79 | 65.89 (63.19–128.72) | 6/12 |
| Heads | H8 | 57.53 | 52.96 (51.68–57.41) | 6/12 | 73.51 | 65.95 (61.25–91.27) | 5/12 |
| Heads repeat | A | 66.09 | 56.86 (52.27–60.74) | — | 56.93 | 52.06 (51.83–61.92) | — |
| Heads repeat | H4 | 65.28 | 56.62 (51.81–60.77) | 6/12 | 55.79 | 52.00 (51.84–53.70) | 6/12 |
| Heads repeat | H8 | 61.99 | 57.31 (51.78–60.32) | 9/12 | 55.63 | 51.98 (51.73–52.29) | 9/12 |
| Default | A | 55.86 | 51.69 (51.36–52.92) | — | 57.87 | 53.62 (52.10–63.27) | — |
| Default | P | 55.90 | 51.72 (51.46–53.15) | 4/8 | 57.22 | 53.67 (51.97–59.87) | 5/8 |
| 0.5B | A | 10.89 | 10.29 (10.09–10.37) | — | 10.46 | 10.15 (10.05–10.51) | — |
| 0.5B | P | 10.92 | 10.37 (10.18–10.44) | 2/8 | 10.47 | 10.13 (10.09–10.28) | 5/8 |
| 1.5B | A | 29.65 | 30.24 (29.78–30.66) | — | 28.68 | 29.58 (29.41–30.01) | — |
| 1.5B | P | 29.59 | 30.13 (29.71–30.62) | 7/8 | 28.46 | 29.57 (29.44–29.75) | 4/8 |

| Raw samples | Chrome | Dawn | GPU activity |
| --- | --- | --- | --- |
| K=64 + h4 | [Chrome](evidence/reuse/restart-run-reuse-final-3-chrome.json) | [Dawn](evidence/reuse/restart-run-reuse-final-3-dawn.json) | [Log](evidence/reuse/restart-final-activity.json) |
| K=64 repeat | [Chrome](evidence/reuse/restart-repeat-reuse-final-3-chrome.json) | [Dawn](evidence/reuse/restart-repeat-reuse-final-3-dawn.json) | [Log](evidence/reuse/restart-repeat-final-activity.json) |
| K=32 + h8 | [Chrome](evidence/reuse/restart-run-reuse-alternate-3-chrome.json) | [Dawn](evidence/reuse/restart-run-reuse-alternate-3-dawn.json) | [Log](evidence/reuse/restart-alternate-activity.json) |
| Heads | [Chrome](evidence/reuse/restart-run-reuse-heads-3-chrome.json) | [Dawn](evidence/reuse/restart-run-reuse-heads-3-dawn.json) | [Log](evidence/reuse/restart-heads-activity.json) |
| Heads repeat | [Chrome](evidence/reuse/restart-repeat-reuse-heads-3-chrome.json) | [Dawn](evidence/reuse/restart-repeat-reuse-heads-3-dawn.json) | [Log](evidence/reuse/restart-repeat-heads-activity.json) |
| Default | [Chrome](evidence/reuse/restart-run-reuse-production-3-chrome.json) | [Dawn](evidence/reuse/restart-run-reuse-production-3-dawn.json) | [Log](evidence/reuse/restart-production-activity.json) |
| 0.5B | [Chrome](evidence/reuse/restart-run-reuse-final-0.5-chrome.json) | [Dawn](evidence/reuse/restart-run-reuse-final-0.5-dawn.json) | [Log](evidence/reuse/restart-final-activity.json) |
| 1.5B | [Chrome](evidence/reuse/restart-run-reuse-final-1.5-chrome.json) | [Dawn](evidence/reuse/restart-run-reuse-final-1.5-dawn.json) | [Log](evidence/reuse/restart-final-activity.json) |

All 432 restarts had one prior submission and matched all 17 IDs.
Across the six monitored runs we sampled 222.81 seconds of runner
GPU activity and 0.96 seconds of other activity. The first K=64 and
heads-only runs had unusually long Dawn restarts for D (250.75 ms)
and H4 (128.72 ms). We repeated both series. The corresponding maxima
fell to 58.62 and 53.70 ms. These samples do not establish a cause.

In the three factorial runs, B and D each lost all 24 Chrome restart
pairs. On Dawn, B won three and D won one. The heads-only restart
medians stayed within 1 ms of A on each backend in both runs. Stop
times varied across runs, including for A. These results leave the
decision to retain the current defaults unchanged.

### Unforced default confirmation

The unchanged default A versus the frozen pre-study plan P at
`04f2d3b` gave 229.49/229.91 ms at 225 and 471.45/470.61 at 480 on
[Chrome](evidence/reuse/run-reuse-production-3-chrome.json). On
[Dawn](evidence/reuse/run-reuse-production-3-dawn.json) the respective
medians were 230.65/230.58 and 471.34/471.29. All continuations matched.
The [activity log](evidence/reuse/production-activity.json) covers both
backends. Differences across experiments are much larger than these
within-run control differences.

## AC5 — Series 3 and validation

The [regenerated comparison](benchmarks.md) and
[three-size raw archive](evidence/compare/2026-12-24T15-18-32.829Z.json)
measure `04f2d3b32294ad1a6089a06e96d9c3bd851e6ee1`. Later changes
cover the restart benchmark, evidence and documentation. The comparison
and inference sources are unchanged. The [previous archive](evidence/compare/2026-12-24T09-11-24.440Z.json)
is unchanged. On 3B at 225 → 17, Soku/WebLLM first-ID medians moved
from 229.8/178.1 to 229.1/178.5 ms. At 42 → 17 Soku still returned
the first ID earlier (52.4 versus 64.0 ms). This comparison cannot
identify the bottleneck. wllama exposes text chunks without per-ID
events. Transformers.js on 1.5B failed q4 allocation and returned
invalid generations with q4f16. The 3B graph failed ONNX type checking
on an Add with different operand types. These cases retain N/A.

The model suites above ran separately for 0.5, 1.5 and 3, using the
size arguments accepted by each runner. All passed. See the raw
[scaling](evidence/reuse/scaling-3.json),
[mixed](evidence/reuse/mixed-scaling-3.json),
[combined](evidence/reuse/combined-scaling-3.json),
[attention](evidence/reuse/attention-scaling-3.json) and
[precision](evidence/reuse/precision-scaling-3.json) results, with the
same filenames ending in `-0.5.json` and `-1.5.json` for the controls.
Regenerating from the new archive produced identical report bytes.
The local CI commands passed, including 60 unit tests and smoke tests.
Hosted CI still needs to pass on the eventual PR head before merge.
Publication checks follow merge and Issue closure.
