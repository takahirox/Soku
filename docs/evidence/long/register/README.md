# Register tiling and KV storage (#75)

[Raw session index](sessions.md) · [Monitored retries](recheck/README.md) · [Long-context report](../../../long-context.md)

## Experiment

The input tree matches `c000e10` after #74. The first measured commit
`4d0eaf2` adds the kernels, precision tests and timing arms. `47a3088`
extends prefix replay to 2,048 IDs. `6dc62cf` supports running and checking
one complete interleaved round at a time. These revisions use identical
inference code. The machine was an AC-powered Apple M4 Max with 64 GiB,
macOS 27.2.1 (26B131), Metal, Chrome 159.0.8154.113 and native Dawn via
webgpu 0.6.2 on Node 26.12.1. See the raw system, adapter, limits and plan
fields and the [GGUF pins](../../../../src/artifacts.js).

All four [arms](../../../../bench/long/plans.js) use 128-row chunks,
the tuned projection and FFN tiles, fused epilogues and final-layer
pruning. Control means Group16 for 7B and Group8 for 14B, distinct
from the historical 64-row arm named main. Cache changes only K/V
storage. Reg4x16 changes only attention arithmetic. Reg4x16half combines
both. All arms retain FP32 logits and accumulate in FP32. The combined
short kernel handles slabs below 64 rows including the last-layer query.
The same cache buffers serve full slabs, tails, pruned K/V writes and
serial decode. RoPE precedes the saturating half conversion. A failed
wide half-cache setup retries with FP32 bindings for both graphs.

The pinned TVM [prefill loop](https://github.com/apache/tvm/blob/cfe3d98b48ac710d593b4dc2198a4a6fb9ce69da/python/tvm/relax/frontend/nn/llm/_prefill_kernels.py#L285-L379)
stages Q, K and V and alternates tiled score and output GEMMs with
a causal state update. Its [schedule](https://github.com/apache/tvm/blob/cfe3d98b48ac710d593b4dc2198a4a6fb9ce69da/python/tvm/relax/frontend/nn/llm/_kernel_common.py)
vectorizes loads and unrolls local tiles. Here the portable 16 KiB
workgroup budget favors recycling the K panel for V. Each workgroup
covers a whole group of five or seven heads. Each stripe owns a pair
of rows at one head. A lane reuses each K vector in two four-way
unrolled FP32 FMA chains and each V vector in two output rows.
One invocation per query rescales its denominator and overwrites the
scores with weights. Its scale and total become visible at the V-load
barrier. This removes the separate weight array and per-lane state
traversals without adding barriers. No subgroup assumption is needed.
Scores stay local to the panel. The 32-key arm uses half panel storage
and widens before arithmetic.

### Operator screening

[Raw operators](groups.json) and [activity](groups-trace.json) cover
both backends, odd rows, partial panels, poisoned suffixes, extreme
scores and ends up to 8,192. Comparison is against a scalar FP64
reference using the values representable by each cache. Timings below
are **excluded diagnostics** (98/105 intervals above 150 ms).
Each number is median GPU ms per dispatch for 64 rows ending at 7,936,
eight interleaved samples with two dispatches per sample. Each register
column gives FP32 / FP16 cache. The file also records 3,840 and tails.

| Shape | Backend | Control / cache | 2×8 | 2×16 | 4×16 | 2×32 half |
|---|---|---:|---:|---:|---:|---:|
| 7B | Dawn | 4.47 / 4.36 | 8.13 / 8.01 | 5.14 / 4.93 | 4.67 / 4.49 | 4.80 |
| 7B | Chrome | 6.37 / 6.21 | 10.31 / 10.57 | 7.03 / 6.77 | 5.95 / 5.95 | 6.44 |
| 14B | Dawn | 8.81 / 8.32 | 13.57 / 13.45 | 8.59 / 8.04 | 7.65 / 7.88 | 8.03 |
| 14B | Chrome | 8.95 / 8.31 | 13.88 / 13.47 | 8.34 / 8.24 | 7.82 / 7.73 | 7.83 |

Four rows and 16 keys led the FP32 register candidates at both lengths
on both models and backends, so that layout advanced to model trials.
The larger half panel also trailed 4×16 half in all eight screens.
The cache-only contrast includes conversion and bandwidth together.
WebGPU timestamps cannot isolate softmax from QK and PV within this
dispatch. Splitting it would change synchronization and memory traffic.

## Fidelity

The [CPU reference](../../../../tests/reference.cpp) uses llama.cpp
bb4caa754, FP32 K/V and disabled flash attention. Each arm checks eight
independently recomputed short steps and 256 long decisions. The first
two long decisions use fresh full prefixes. The CPU then appends one
token at a time to the second prefix. Soku consumes the CPU winners
throughout and compares all 152,064 logits at every step. A separate
free greedy generation starts from position zero and fills the 256-ID
budget. Each backend gave the same results below. Entries are **maximum
step RMS / maximum absolute error / count of greedy disagreements**
against the teacher over the 256 long decisions.

| Model, capacity | Control | Cache | Reg4x16 | Reg4x16half |
|---|---|---|---|---|
| 7B 4096 | .221 / .886 / 8 | .234 / .877 / 7 | .220 / .889 / 8 | .231 / .877 / 7 |
| 7B 8192 | .189 / .940 / 7 | .204 / .937 / 7 | .192 / .939 / 7 | .200 / .937 / 7 |
| 14B 4096 | .261 / 2.699 / 4 | .259 / 2.646 / 4 | .266 / 2.753 / 4 | .264 / 2.745 / 4 |
| 14B 8192 | .172 / 1.003 / 8 | .168 / 1.004 / 9 | .173 / 1.008 / 8 | .164 / .963 / 9 |

All disagreements had oracle margin ≤0.239 (required match above 1).
RMS stayed ≤0.5 and max ≤3. All free long continuations matched the
control for all 256 IDs. At 2,048 input IDs on 7B the cache-only arm
changed free decision 63. [Chrome](7-prefix/chrome.json) and
[Dawn](7-prefix/dawn.json) replayed the 62 common tokens. The CPU
chose 323 by 0.0753574, matching cache alone. The other arms chose 448.

The reset test poisons the suffix of a 513-ID prefix and replays it
with 31-row chunks. The separate cached test compares a serial append
with fresh batch evaluation. These values are RMS reset / cached and
were identical at both capacities.

| Model | Control | Cache | Reg4x16 | Reg4x16half |
|---|---|---|---|---|
| 7B | .01427 / .00248 | .03075 / .00249 | .02632 / .00288 | .04263 / .00266 |
| 14B | .01814 / .00333 | .09242 / .00436 | .01289 / .00332 | **.12870** / .00397 |

**Reject the combined 14B candidate.** Both 14B endurance commands
return nonzero because this arm exceeded the existing 0.1 reset RMS
limit on both backends. The four records retain every arm and the
failure. The test changes chunking, so this discrepancy alone cannot
identify stale data as the cause. The boundary checks also consume
the final legal position, reject overflow, cancel and restart.

## Timing protocol

The [runner](../../../../bench/long/tune.js) creates a fresh device and
model graph per arm, warms generation and a 256-ID prefill, then starts
each measured request at zero. Token hashes, weights, capacity, greedy
settings and 128-ID budgets match within cells. Each arm runs once in
each of forward, reverse and rotated order. The tables show medians,
with GPU percentage change and speedup computed within rounds
(candidate/control − 1 and control/candidate). Negative time change
means faster. GPU timestamps sum the prefill slab bodies. TTFT and total
are wall times. Stage timings separately replay just the last 128-row
slab. They cannot be used as whole-prompt shares. GPU bytes are requested
buffers, excluding driver overhead. The cancellation probe aborts
after starting prefill, then repeats a fresh 42-ID request.

The [monitor](../../../../bench/tiles/quiet.py) requires three consecutive
two-second samples with ≤150 ms of outside GPU activity before launch.
The report excludes bounded diagnostic starts, sustained activity
(three consecutive excesses), incomplete traces and thermal or performance
warnings. Correctness sessions have no timing role.

### Initial performance sessions

All initial primary arms completed three measured rounds per backend.
Only the first 7B primary sessions qualified for the timing tables. Two successive
outside activity spikes affected the 4K session and timing spread at 8K
includes a Chrome regression. FP16 also cost decode throughput on 7B.
Keep all candidates experimental. See the [summary](../../../long-context.md#register-tiling-and-fp16-kv-75).

After the initial 14B sessions failed the monitor, separate engine
retries and further 4K repeats also encountered sustained outside
activity. Even 13 individually monitored attempts at the first 14B
4K Dawn round were excluded. Their session names end in 0-1 through
0-13. They contribute zero valid pairs. The last trace still showed
over 1,300 ms of outside GPU time per two seconds at the end.
No outlier removal or pooling across attempts was used.

The [recheck at `7fc2220`](recheck/README.md) qualified three independent
rounds of the 3B controls per backend. Both arms selected the same plan,
requested 2,309,824,200 GPU bytes and generated identical IDs. At 512,
1,024 and 2,048 input IDs, median paired GPU time changes were −0.42%,
−0.27% and +0.06% on [Chrome](recheck/3-4096-chrome-controls/table.md)
and +0.17%, 0.00% and 0.00% on [Dawn](recheck/3-4096-dawn-controls/table.md).
Every range crossed zero. These controls show the variability of the
unchanged 3B plan and do not establish a threshold for the larger models.

Six additional 14B attempts at the same checkpoint passed the quiet
start but encountered sustained activity. Two attempts each at 4K
Dawn, 4K Chrome and 8K Dawn yielded zero valid rounds. All six had
clear thermal records. The [availability checks](recheck/README.md#availability-checks)
include a full quiet minute after waiting ten minutes. Contention
returned during the next round. The final two attempts had 169/170
and 184/193 high samples after launch. None contributes to selection.
After further waits of ten, fifteen and three minutes, the monitor
recorded 30/30, 28/30 and 30/30 high samples. No check had the three
consecutive quiet samples needed to resume.

### Qualified repeats and selection

At `510580b` we collected [36 qualifying rounds](repeat/README.md)
across all primary and short workloads. Ten further rounds were excluded
in full. Both 7B WebLLM sessions qualified. The [updated selection
report](../../../long-context.md#register-tiling-and-fp16-kv-75)
keeps the initial and repeat measurements separate. Register tiling
helped at 7,936 IDs but regressed on shorter requests. FP16 cache
saves memory but slows 7B decode. The combined 14B plan still fails
the reset test. Keep Group16 on 7B, Group8 on 14B and FP32 KV.

## Reproduction

Follow the [model, build and oracle setup](../../../long-context.md#reproduction).
Use a clean measured revision. Save the new timestamped files together
with each matching trace before starting another session.

```sh
python3 bench/tiles/quiet.py artifacts/groups-trace.json --bounded bench:groups
arms=control,cache,reg4x16,reg4x16half
for size in 7 14; do
  for cap in 4096 8192; do
    python3 bench/tiles/quiet.py "artifacts/$size-$cap-check.json" --bounded bench:long -- "$size" "$cap" dawn,chrome endurance "$arms"
    python3 bench/tiles/quiet.py "artifacts/$size-$cap.json" --bounded bench:long -- "$size" "$cap" dawn,chrome matrix "$arms"
  done
  python3 bench/tiles/quiet.py "artifacts/$size-controls.json" --bounded bench:long -- "$size" 4096 dawn,chrome controls "$arms"
done
python3 bench/tiles/quiet.py artifacts/3-controls.json --bounded bench:long -- 3 4096 dawn,chrome controls main,current
npm run bench:long -- 7 4096 dawn,chrome prefix "$arms" docs/evidence/long/register/7-controls/chrome.json 2048
for cap in 4096 8192; do
  python3 bench/tiles/quiet.py "artifacts/mlc-$cap.json" --bounded bench:long -- 7 "$cap" webllm
done
dir=docs/evidence/long/register/7-4096
node bench/long/tuning-report.js "$dir/trace.json" "$dir/chrome.json" "$dir/dawn.json"
```

For single-backend retries replace dawn,chrome with dawn or chrome.
For independently monitored rounds append 0, 1 and 2 respectively
after the arms argument to matrix or controls and omit --bounded.
Pass `--rounds` and three trace/record pairs in order to
`node bench/long/tuning-report.js`. Retry entire excluded rounds with
the same arm order. Keep the first qualifying round for each slot.

## Browser context and regressions

The pinned [WebLLM fixture](../../../../bench/long/mlc.json) uses
q4f16_1 MLC weights. With matching 7B prompt hashes and 128 output IDs,
the [4K](mlc-4096/webllm.json) and [8K](mlc-8192/webllm.json) medians
over three warm generations were 13.54 / 34.38 s TTFT, 9.05 / 5.08
decode IDs/s and 27.57 / 59.34 s total. Both initial sessions were excluded
for contention. The [qualified comparison](repeat/README.md#pinned-7b-webllm-comparison)
uses the same pins and prompt hashes. The [prior measurements](../tuning/README.md#webllm)
provide separate context. WebLLM 0.2.89 has no matching 14B fixture.
No cross-format speedup is inferred.

At `47a3088` the smoke, GPU, real-model, browser, prefill, scaling and
wide npm suites passed, as did `node tests/epilogue-gpu.js` and
`node tests/large.js`. The bundled browser and CLI records cover
[3B](entry-3b-local.json), [7B](entry-7b-local.json) and
[14B](entry-14b-local.json). The report tests check the archived
logits, the rejected reset, exact cache savings, generated IDs and
timing eligibility. The 3B production plan and browser baseline are
unchanged.
