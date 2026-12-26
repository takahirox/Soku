# Q6_K and adaptive prefill evaluation

## Protocol fixed before timing

Use hardware Chrome and Dawn on the reference Mac serially. A is unforced
production after #56. Keep all runs. Use the existing two-second GPU activity
monitor and its three quiet startup intervals. Flag a session for repetition
if background GPU time exceeds 150 ms for three consecutive intervals during
the run, a thermal warning occurs, or another GPU benchmark overlaps it.
Inspect isolated spikes and ranges too. Reject fallback, mismatched IDs,
invalid clocks or incomplete trials as evidence. No post-hoc trimming.

Screen the unchanged GGUF head with 8, 16 and 32 lanes on both widths.
Prefer the lowest typical GPU time across backends on 3B. Compare tiled
and subgroup attention on real final slabs. Check short tails separately.
Screen absolute end thresholds 128 through 384 in steps of 64 against
always tiled and always subgroup. Favor broad wins on both backends at
225 and 480 without short-prompt losses. Freeze one candidate before
testing neighboring lengths and three fresh primary sessions.

B changes only the head, C only attention, D both. P repeats unforced A
on another load. Use within-round differences, direction across sessions,
A/P variation, actual first ID, prefill, decode rate and total time. Require
repeatable practical improvements distinguishable from that variation,
including repeat trials for ambiguous outcomes. Keep A when unresolved.
Apply the existing FP32 and mixed quality gates throughout.

## Design

[Q6_K](../src/q6.js) keeps 210-byte GGUF blocks, including odd blocks
starting in the high half of a word. A lane extracts sixteen weights.
Two low words pair planes 0/2 and 1/3, one high word serves all four
planes, and two scale words supply the four signed bytes. The trailing
half is unpacked from its original bits. Four FP32 vector products
accumulate locally. A 64-thread group uses 256 bytes of shared storage
and a tree reduction within each row. The three geometries produce 8,
4 or 2 rows per group. No repack, second upload, or persistent scratch
is required. All five shard bindings must succeed before use. The
existing scalar path can use the same bytes on setup failure. The
logit buffer, greedy reduction and seeded CPU sampler are unchanged.

[Attention](../src/attention.js) chooses between existing combined
(16 × ceil(rows/4) groups, 8704 workgroup bytes) and subgroup
(16 × rows groups, zero workgroup bytes) shaders. The policy tests the
exclusive absolute end and live count once per slab. Both bindings
share Q, K, V, output and uniform. On 3B that adds one compute pipeline
and 36 bind groups. There are no new GPU buffers, readbacks, passes or
submissions. Only the optional graph requests subgroups. The existing
minimum-width check chooses 32 or 16 lanes, otherwise tiled. Healthy
setup failure discards the whole optional batch graph before retry.
Device loss propagates. Decode and every non-attention layer use the
control graph.

## Resident screening

Replay the last layer's real Q and KV or the normalized final activation
and five output shards. Replace destinations and compare every output
against A on warmup (maximum absolute error divided by one plus the
reference magnitude at most 0.002). GPU timestamps bracket the compute
pass. Use eight rotations after warmup. Head passes contain three full
projections, with one on first use. Chrome's initial one-dispatch
attention warmup returned a zero interval and aborted before saving a
trial file. The repeat uses 64 dispatches per attention pass including
warmup. Times below are milliseconds per operator.

| Model and backend | Scalar | 8 lanes | 16 lanes | 32 lanes |
| --- | ---: | ---: | ---: | ---: |
| 1.5B Chrome | 2.119 | 0.470 | 0.481 | 0.524 |
| 1.5B Dawn | 2.119 | 0.459 | 0.470 | 0.524 |
| 3B Chrome | 2.840 | 0.623 | 0.623 | 0.677 |
| 3B Dawn | 2.862 | 0.634 | 0.612 | 0.677 |

Select 8 lanes for 1.5B and 16 for 3B. On both backends subgroup
attention won all eight pairs at each of 12 lengths including one live
row at 385. Keep the minimum live count at one. At 480 the final slab
saved a paired median 81 µs in Chrome and 78 µs in Dawn.

## Freeze after the crossover screen

Use **192 positions, one or more live rows** for independent validation.
T192 was the earliest threshold with lower paired median 480-ID TTFT
on both backends (Chrome −11.055 ms, Dawn −9.377 ms, 5/7 wins each).
At 225 it saved 4.665 ms in Chrome and cost 0.583 ms in Dawn.
T128 cost 33.224 ms at 480 in Dawn. T384 won all seven Chrome 480
pairs but just four in Dawn. At 225 even T384 appeared to improve
TTFT despite executing only tiled attention. Seven rounds, extreme
ranges and this control variation preclude a decision from the screen.
Use fresh loads and the following independent trials for adoption.

## Discarded generation attempt

The first generation harness requested packed Q6_K but the tensor's
explicit null layout suppressed the override. This left B on A and D
on C. The zero differences in the oracle log prompted the source audit.
Keep the [discarded runs](evidence/head/discarded/) for provenance.
Do not use them as Q6_K measurements. The isolated screen built its own
five pipelines directly and the crossover used only scalar heads. Neither
depended on that override. The correction gives the explicit layout
priority and requires the compiled WGSL to exist in the pipeline map.
The frozen candidate and acceptance gates did not change.

## Numerical checks

The [fixture](../tests/q6.js) encodes logical columns into independently
indexed GGUF bytes. The [CPU test](../tests/head.test.js) checks exact
coverage and signed extraction. Chrome and Dawn decoded 98,304 and
131,072 synthetic weights exactly per width and compared all 151,936
logits for each geometry and a forced fifth-shard failure (lane count
zero in the log). Maximum absolute error was below 0.00019. Both ran
89 CPU/GPU greedy cases including ties across shards and invalid values.

The [scaling harness](../tests/scaling.js) compares all logits with
llama.cpp's independent FP32 expansion on 35 steps per arm, plus an
FP32 WebGPU control at 23 lengths and their next cached steps. For
3B the maximum per-step RMS and absolute errors against the independent
oracle were 0.005215 and 0.032836 (rounded up). The 1.5B bounds were
0.010822 and 0.040708. All high-margin decisions and free continuations
matched. The packed head differed from A on all 81 vector comparisons
on each backend, consistent with a different FP32 reduction order.
The checks include seeded sampling, CPU versus GPU greedy selection,
future-token changes, cancellation, fresh requests, feature masking
and injected optional shader setup failure. The existing subgroup
operator test checks both lane widths, distinct heads and queries,
extreme scores, poisoned future tokens and writes past live rows.
