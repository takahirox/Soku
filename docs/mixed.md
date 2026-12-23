# Q4 projection experiments for #35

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

The [screen](../src/panels.js) tests 64 lanes with four output channels per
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
