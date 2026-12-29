# Long-context checks after the tokenizer change

Measured on 2026-12-29 at GitWeave checkpoint
`64964216ed565b099075235f955ecf9aa2c35279`. Its entire tracked tree
(`05919f47ca527da1ba72733e02799a5ed2db7a34`) matches
[PR revision 3edb661](https://github.com/takahirox/Soku/commit/3edb661b38d9c071a23de7c7c74a217910c5c103).
Only evidence and reporting changed afterward. The hardware was an AC-powered
64 GiB M4 Max on macOS 27.2.1, Chrome 159.0.8154.113, Node v26.12.1 and
webgpu 0.6.2. See the [download and SHA-256 log](shards.jsonl).
Downloads used the pinned URLs. Their wall times include network variability.

## Prompt IDs and smaller checkpoints

Each Q4_0 tokenizer matched llama.cpp `bb4caa754` on all eight templated
prompts (42, 225, 480, 512, 1024, 2048, 3840 and 7936 IDs), plus runs of
16,384 and 30,007 letters and 65,536 spaces. All five sets of eight
SHA-256 hashes and budgets match the [pre-change record](../long-14-8192-tokens-2026-12-29T01-38-26.392Z.json).
Each size also matched its earlier seven 4096-capacity inputs.

| Model | Prompt oracle | 512 scaling | Greedy matches per backend | Worst logit error vs expanded FP32 |
|---|---|---|---:|---:|
| 0.5B | [11/11](tokens-0.5.json) | [Both](scaling-0.5.json) | 16/16 | 0.0000865 |
| 1.5B | [11/11](tokens-1.5.json) | [Both](scaling-1.5.json) | 16/16 | 0.0001313 |
| 3B | [11/11](tokens-3.json) | [Both](scaling-3.json) | 16/16 | 0.0003319 |
| 7B | [11/11](tokens-7.json) | See below | | |
| 14B | [11/11](tokens-14.json) | See below | | |

The [scaling precision control](../../../scaling.md#precision-control-added-after-the-first-3b-check)
requires at most 0.001 absolute error against the expanded weights.
The direct 3B comparison again exceeded its original bounds at decisions
4 and 7 (maximum errors 5.158 and 3.374). Both decisions matched, and
both passed the separate precision control. Every control stopped at
three IDs and reproduced its 16-ID stream after restart in each runtime.

## Full-context checks

The [verification workload](../../../../bench/long/workload.js) used the
short prompt for the eight-step full-vocabulary comparison against the
pinned Q4_0 CPU oracle with FP32 KV. Both engines agreed on all eight
greedy IDs in each row. The table gives worst errors across engines.
Reset compares the prefix after a poisoned suffix and 31-row chunks.
Cached compares one incremental step with fresh prefill. The last ID is
the greedy prediction after a cached step at position capacity − 1,
using the repeated control. Each run rejected a position, input and
generation budget one past capacity, aborted prefill, and reproduced
eight IDs on restart.

| Model | Capacity | Raw checks | Max absolute | Worst RMS | Reset RMS | Cached RMS | Last ID | Requested GPU bytes |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 4096 | [Dawn](long-0.5-4096-dawn.json) · [Chrome](long-0.5-4096-chrome.json) | 0.73050 | 0.13964 | 0 | 0.00152 | 872 | 526,925,760 |
| 1.5B | 4096 | [Dawn](long-1.5-4096-dawn.json) · [Chrome](long-1.5-4096-chrome.json) | 0.71625 | 0.13956 | 0 | 0.00251 | 14880 | 1,300,434,880 |
| 3B | 4096 | [Dawn](long-3-4096-dawn.json) · [Chrome](long-3-4096-chrome.json) | 1.74648 | 0.31388 | 0.01270 | 0.00469 | 872 | 2,309,824,200 |
| 7B | 4096 | [Dawn](long-7-4096-dawn.json) · [Chrome](long-7-4096-chrome.json) | 0.58660 | 0.12086 | 0 | 0.00264 | 872 | 4,905,336,256 |
| 14B | 4096 | [Dawn](long-14-4096-dawn.json) · [Chrome](long-14-4096-chrome.json) | 0.60832 | 0.12354 | 0 | 0.00328 | 33975 | 10,133,040,576 |
| 7B | 8192 | [Dawn](long-7-8192-dawn.json) · [Chrome](long-7-8192-chrome.json) | 0.58660 | 0.12086 | 0 | 0.00264 | 198 | 5,375,098,304 |
| 14B | 8192 | [Dawn](long-14-8192-dawn.json) · [Chrome](long-14-8192-chrome.json) | 0.60832 | 0.12354 | 0 | 0.00328 | 198 | 11,743,653,312 |

For each large model the 7936-ID incident prompt produced all 128 requested
IDs on both backends, identical to the earlier runs. At 4096 the 14B
benchmark also matched all 15 output sequences between backends and
against the earlier 14B benchmark. The durations in these records are
excluded. See the activity traces for [7B at 4096](verify-7-4096.json),
[7B at 8192](verify-7-8192.json), [14B at 4096](activity-14-4096.json)
and [14B at 8192](verify-14-8192.json).

## Bundled entry points

[The entry test](../../../../tests/large.js) checked the same 42 prompt
IDs and 16 generated IDs in the CLI and local Chrome demo after stopping
a browser request. Both entry points requested identical GPU bytes at
each selection. The 3B default and both larger models reproduced their
earlier 16-ID continuations at both capacities.

| Model | Default context | Explicit override |
|---|---|---|
| 0.5B | [512](entry-q4_0-local.json) | |
| 1.5B | [512](entry-1.5b-local.json) | |
| 3B | [512](entry-3b-local.json) | [4096](entry-3b-local-4096.json) |
| 7B | [4096](entry-7b-local.json) | [512](entry-7b-local-512.json) |
| 14B | [4096](entry-14b-local.json) | [512](entry-14b-local-512.json) |

The one-click tests for [7B](entry-7b-download.json) and
[14B](entry-14b-download.json) used fresh temporary Chrome disk profiles.
Each downloaded every shard, verified it, stopped generation, restarted,
then repeated the checks after a cached reload with no new model request.
The prompt and output IDs, verified hashes and requested GPU bytes matched
the local CLI on both loads. These tests used the local Pages path.
Deployed verification follows merge and Issue closure.

The build, 99 unit tests, smoke, native GPU and [real-model](results.json)
checks passed. Prefill passed in both layouts on Dawn
([GGUF](verify-prefill-gguf-native.json), [split](verify-prefill-split-native.json))
and Chrome ([GGUF](verify-prefill-gguf-chrome.json), [split](verify-prefill-split-chrome.json)).

## Reproduction

Follow the [setup and checks](../../../long-context.md#reproduction).
Run `node tests/large.js q4_0 1.5b` for the two extra local controls.
For the prompt checks, use `npm run bench:long -- SIZE 8192 tokens verify`
for each size. The 14B 4096 benchmark includes the same correctness
checks as verify mode. The other large-model checks used verify mode.

The driver normally enables logit and boundary checks only for split
models. For the three single-file controls, enable the same oracle in
an untracked copy of the driver and resolve imports from its new location.
The inference code, fixtures, workload and assertions stay unchanged.

```sh
mkdir -p artifacts/controls
sed -e "s#'../compare/session.js'#'../../bench/compare/session.js'#" \
    -e "s#from './#from '../../bench/long/#" \
    -e "s/checkpoint.files.length > 1/mode === 'verify'/" \
    bench/long/run.js > artifacts/controls/run.js
for size in 0.5 1.5 3; do
  node artifacts/controls/run.js "$size" 4096 dawn,chrome verify
done
```
