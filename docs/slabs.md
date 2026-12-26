# Prefill slab size and Q4 workgroup ordering (#61)

## Protocol fixed before screening

Use the [reference Mac and pinned oracle](scaling.md#run-the-checks).
Keep the [FP32](scaling.md#correctness-criteria) and
[mixed](mixed.md#acceptance-fixed-before-screening) gates. Compare against
the unforced post-#59 graph. Reject software adapters, unexpected plans,
invalid clocks, different prompt or generated IDs, and incomplete trials.
Use the [#59 activity protocol](epilogue.md#protocol-fixed-before-screening)
including three quiet startup samples, inspection of spikes and repeats
after three consecutive outside-GPU samples above 150 ms or a thermal
warning. Keep all samples and report exclusions.

Screen isolated operators with eight warmed paired rotations per live
length and eight repeats per timestamp interval. Use the last FFN's
resident activations and weights after a real prefill at capacity 256.
Replay gate/up/SwiGLU and split down with the 128-lane fused epilogue
(using the preceding fusion's norm weight). Clear destinations outside
the pass. Down adds eight times to a zero residual. Check the live gate
and residual vectors against original ordering. These are resident
throughput probes. Evaluate numerical quality on full generations.

Screen capacity independently with the original order. Compare full
64/128/256 chunks, 256 capacity capped at 64, and a length-aware cap of
64 through 128 IDs, 128 through 256, then 256. Compare TTFT, total and
stop cost before choosing a larger finalist. Prefer 128 if gains are
ambiguous due to smaller allocation and shorter in-flight work. Choose
the most promising alternative order on both backends across 64 and
larger slabs. Freeze before three fresh processes. Use A and P as
independent default loads, B capacity only, C order only, D both.
Rotate and reverse for ten paired rounds. Compare within-round changes
and wins to P minus A and check consistency across sessions, shorter
prompts, decode, setup, memory, cancellation and restart. Retain defaults
unless practical gains are repeatable and outweigh regressions.

## Graph and mapping

The [graph builder](../src/qwen.js) checks activation and grid limits
and computes split scratch for each capacity. The 3B eight-way allocation
is 65,536 bytes per row, or 4/8/16 MiB. One buffer serves every layer.
The optional transaction shares uploaded weights, constructs serial and
batch with a common FP32 cache, and retries at 64 on a healthy failure.
The step uniform holds live length and absolute start. Only the last live
residual enters prediction. The [gate](../src/gate.js) builds the guarded
8/16-row tails at every possible 32-row prefix. Larger remainders use
the original guarded 32-row kernel. The down grid rounds up to whole
16-row tiles. Reduction reads only live rows.

[Ordering](../src/ordering.js) leaves dispatch dimensions unchanged.
For X channel tiles, T token tiles and K partitions the grid is X by TK.
Original y is token times K plus partition. The alternatives enumerate
one partition at a time. Within each band of 2, 4 or all T tokens, visit
tokens before channels in x-fastest linear ID order. Divide the local
index by the actual band height for the channel, taking the remainder
for the token. This includes the short last band without padding. The
logical y restores the original partition and token convention before
any loads or stores. Only independent workgroups move. The same ordered
reduction dispatch consumes all partials. Neither execution order nor
cache residency is guaranteed. No cache or traffic counters are inferred.

## Reproduction

Build the [reference executable](scaling.md#run-the-checks) and verify
the pinned files first. Run the checks from the issue, including the
[head](head.md) and [epilogue](epilogue.md) suites. Use a clean source
commit and a quiet machine. Each timing command runs Chrome then Dawn.

```sh
npm run test:slabs
python3 bench/tiles/quiet.py artifacts/screen-activity.json bench:slabs -- --mode screen --tag screen
python3 bench/tiles/quiet.py artifacts/capacity-activity.json bench:slabs -- --mode capacity --tag capacity
```

Each generation file includes the schedules, actual plans, first use,
warmup grid counts by pipeline and x/y/z, all samples and paired
summaries. Separate timestamp replays time the prefill bodies without
prediction. Stop times start just after submitting the first slab of
480 IDs. Each reset record measures the very next short generation.
