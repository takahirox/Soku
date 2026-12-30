# Qualified long-context repeats for #75

On December 31, 2026 JST, all eight primary cells and four short-control
cells qualified on the [reference M4 Max](../README.md#experiment).
GitWeave checkpoint `510580b0555d6f9aec3284919badb28af66a2c9a` and
PR #76 head `5c82244a64fe85a71e123dbcdfbe23c1dd065b9a` share tree
`a9722e9ecec62b00e8d311d5ff409a1fb46451cc`. The benchmark, inference
code and weights are unchanged. See the [selection report](../../../../long-context.md#register-tiling-and-fp16-kv-75)
and the earlier [3B controls](../recheck/README.md#sessions).

## Qualified rounds

Each session name gives model size, capacity, backend and workload.
Follow it for the three-round table. Each cell links the raw record by
round-attempt and its trace by high/total two-second intervals **after**
launch. The generated tables count the entire trace, including the wait
for three consecutive intervals with at most 150 ms of outside GPU time.
All runs used AC power with clear thermal and performance readings before
and after measurement.

| Session | Forward | Reverse | Rotated |
|---|---|---|---|
| [14-4096-chrome-controls](14-4096-chrome-controls/table.md) | [0-1](14-4096-chrome-controls/0-1/chrome.json) · [0/136](14-4096-chrome-controls/0-1/trace.json) | [1-1](14-4096-chrome-controls/1-1/chrome.json) · [0/135](14-4096-chrome-controls/1-1/trace.json) | [2-1](14-4096-chrome-controls/2-1/chrome.json) · [0/135](14-4096-chrome-controls/2-1/trace.json) |
| [14-4096-chrome-matrix](14-4096-chrome-matrix/table.md) | [0-1](14-4096-chrome-matrix/0-1/chrome.json) · [0/133](14-4096-chrome-matrix/0-1/trace.json) | [1-1](14-4096-chrome-matrix/1-1/chrome.json) · [0/135](14-4096-chrome-matrix/1-1/trace.json) | [2-1](14-4096-chrome-matrix/2-1/chrome.json) · [9/132](14-4096-chrome-matrix/2-1/trace.json) |
| [14-4096-dawn-controls](14-4096-dawn-controls/table.md) | [0-1](14-4096-dawn-controls/0-1/dawn.json) · [6/86](14-4096-dawn-controls/0-1/trace.json) | [1-2](14-4096-dawn-controls/1-2/dawn.json) · [1/87](14-4096-dawn-controls/1-2/trace.json) | [2-1](14-4096-dawn-controls/2-1/dawn.json) · [0/86](14-4096-dawn-controls/2-1/trace.json) |
| [14-4096-dawn-matrix](14-4096-dawn-matrix/table.md) | [0-2](14-4096-dawn-matrix/0-2/dawn.json) · [0/82](14-4096-dawn-matrix/0-2/trace.json) | [1-2](14-4096-dawn-matrix/1-2/dawn.json) · [0/83](14-4096-dawn-matrix/1-2/trace.json) | [2-1](14-4096-dawn-matrix/2-1/dawn.json) · [0/78](14-4096-dawn-matrix/2-1/trace.json) |
| [14-8192-chrome-matrix](14-8192-chrome-matrix/table.md) | [0-2](14-8192-chrome-matrix/0-2/chrome.json) · [1/198](14-8192-chrome-matrix/0-2/trace.json) | [1-1](14-8192-chrome-matrix/1-1/chrome.json) · [0/194](14-8192-chrome-matrix/1-1/trace.json) | [2-1](14-8192-chrome-matrix/2-1/chrome.json) · [0/195](14-8192-chrome-matrix/2-1/trace.json) |
| [14-8192-dawn-matrix](14-8192-dawn-matrix/table.md) | [0-3](14-8192-dawn-matrix/0-3/dawn.json) · [0/143](14-8192-dawn-matrix/0-3/trace.json) | [1-1](14-8192-dawn-matrix/1-1/dawn.json) · [0/148](14-8192-dawn-matrix/1-1/trace.json) | [2-1](14-8192-dawn-matrix/2-1/dawn.json) · [0/140](14-8192-dawn-matrix/2-1/trace.json) |
| [7-4096-chrome-controls](7-4096-chrome-controls/table.md) | [0-1](7-4096-chrome-controls/0-1/chrome.json) · [6/72](7-4096-chrome-controls/0-1/trace.json) | [1-1](7-4096-chrome-controls/1-1/chrome.json) · [3/72](7-4096-chrome-controls/1-1/trace.json) | [2-2](7-4096-chrome-controls/2-2/chrome.json) · [0/69](7-4096-chrome-controls/2-2/trace.json) |
| [7-4096-chrome-matrix](7-4096-chrome-matrix/table.md) | [0-1](7-4096-chrome-matrix/0-1/chrome.json) · [0/65](7-4096-chrome-matrix/0-1/trace.json) | [1-1](7-4096-chrome-matrix/1-1/chrome.json) · [0/65](7-4096-chrome-matrix/1-1/trace.json) | [2-1](7-4096-chrome-matrix/2-1/chrome.json) · [0/65](7-4096-chrome-matrix/2-1/trace.json) |
| [7-4096-dawn-controls](7-4096-dawn-controls/table.md) | [0-1](7-4096-dawn-controls/0-1/dawn.json) · [0/44](7-4096-dawn-controls/0-1/trace.json) | [1-1](7-4096-dawn-controls/1-1/dawn.json) · [0/44](7-4096-dawn-controls/1-1/trace.json) | [2-1](7-4096-dawn-controls/2-1/dawn.json) · [2/44](7-4096-dawn-controls/2-1/trace.json) |
| [7-4096-dawn-matrix](7-4096-dawn-matrix/table.md) | [0-1](7-4096-dawn-matrix/0-1/dawn.json) · [0/39](7-4096-dawn-matrix/0-1/trace.json) | [1-1](7-4096-dawn-matrix/1-1/dawn.json) · [0/39](7-4096-dawn-matrix/1-1/trace.json) | [2-1](7-4096-dawn-matrix/2-1/dawn.json) · [0/38](7-4096-dawn-matrix/2-1/trace.json) |
| [7-8192-chrome-matrix](7-8192-chrome-matrix/table.md) | [0-2](7-8192-chrome-matrix/0-2/chrome.json) · [1/95](7-8192-chrome-matrix/0-2/trace.json) | [1-2](7-8192-chrome-matrix/1-2/chrome.json) · [0/97](7-8192-chrome-matrix/1-2/trace.json) | [2-1](7-8192-chrome-matrix/2-1/chrome.json) · [0/97](7-8192-chrome-matrix/2-1/trace.json) |
| [7-8192-dawn-matrix](7-8192-dawn-matrix/table.md) | [0-1](7-8192-dawn-matrix/0-1/dawn.json) · [0/69](7-8192-dawn-matrix/0-1/trace.json) | [1-2](7-8192-dawn-matrix/1-2/dawn.json) · [0/69](7-8192-dawn-matrix/1-2/trace.json) | [2-1](7-8192-dawn-matrix/2-1/dawn.json) · [0/69](7-8192-dawn-matrix/2-1/trace.json) |

The first qualifying attempt for each slot supplies all four arms.
All 36 rounds used the pinned GGUF shards and full 128-ID output budgets.
Within each workload, each arm repeated its generated IDs on both
backends. The only cross-arm difference was cache alone on the 2,048-ID
7B control at decision 63, already checked against the
[CPU oracle](../README.md#fidelity). Each record includes the requested
GPU bytes, selected plan, timing of individual slabs, final 128-row
stage replay and cancellation and restart timings.

## Pinned 7B WebLLM comparison

The [pinned q4f16_1 fixture](../../../../../bench/long/mlc.json) used
WebLLM 0.2.89 with a fresh temporary Chrome profile and OPFS per capacity.
After the 42-ID warmup, each session ran three warm requests with the
matching prompt hash and 128 output IDs. Both traces passed with zero
high intervals. Metrics are medians. Startup bytes count requested GPU
buffers during initialization. The Soku rows use the 7B Q4_0 control from
the corresponding Chrome tables. The formats differ and the sessions
were separate, so these results give context only. There is no matching
14B fixture.

| Input | Backend | TTFT ms | Decode IDs/s | Total ms | Requested GPU bytes |
|---:|---|---:|---:|---:|---:|
| 3840 | [Soku](7-4096-chrome-matrix/table.md) | 6682.13 | 18.22 | 13652.82 | 4922113736 |
| 3840 | [WebLLM](7-4096-webllm-benchmark/0-1/webllm.json) · [trace](7-4096-webllm-benchmark/0-1/trace.json) | 8184.24 | 11.32 | 19389.90 | 4537625716 |
| 7936 | [Soku](7-8192-chrome-matrix/table.md) | 17171.37 | 10.28 | 29495.39 | 5391875784 |
| 7936 | [WebLLM](7-8192-webllm-benchmark/0-1/webllm.json) · [trace](7-8192-webllm-benchmark/0-1/trace.json) | 20609.22 | 6.06 | 41571.07 | 4772508788 |

## Excluded attempts

After a ten-minute wait the [one-minute availability check](preflight-20261230-161322.json)
had six quiet intervals and 24 high ones. The actual monitor guarded
each launch independently. Ten attempts started quietly but later had
at least three consecutive high intervals. We waited between five and
twenty minutes before repeating the same slot. No measurements from
these attempts enter the qualified tables.

| Session | Record · high after launch | High over full trace | Longest high streak after launch |
|---|---|---:|---:|
| 14-4096-dawn-controls | [1-1](14-4096-dawn-controls/1-1/dawn.json) · [6/86](14-4096-dawn-controls/1-1/trace.json) | 6/89 | 3 |
| 14-4096-dawn-matrix | [0-1](14-4096-dawn-matrix/0-1/dawn.json) · [12/101](14-4096-dawn-matrix/0-1/trace.json) | 79/174 | 5 |
| 14-4096-dawn-matrix | [1-1](14-4096-dawn-matrix/1-1/dawn.json) · [12/87](14-4096-dawn-matrix/1-1/trace.json) | 12/90 | 3 |
| 14-8192-chrome-matrix | [0-1](14-8192-chrome-matrix/0-1/chrome.json) · [12/199](14-8192-chrome-matrix/0-1/trace.json) | 12/202 | 4 |
| 14-8192-dawn-matrix | [0-1](14-8192-dawn-matrix/0-1/dawn.json) · [19/148](14-8192-dawn-matrix/0-1/trace.json) | 19/151 | 3 |
| 14-8192-dawn-matrix | [0-2](14-8192-dawn-matrix/0-2/dawn.json) · [209/215](14-8192-dawn-matrix/0-2/trace.json) | 209/218 | 100 |
| 7-4096-chrome-controls | [2-1](7-4096-chrome-controls/2-1/chrome.json) · [6/73](7-4096-chrome-controls/2-1/trace.json) | 6/76 | 3 |
| 7-8192-chrome-matrix | [0-1](7-8192-chrome-matrix/0-1/chrome.json) · [154/156](7-8192-chrome-matrix/0-1/trace.json) | 154/159 | 154 |
| 7-8192-chrome-matrix | [1-1](7-8192-chrome-matrix/1-1/chrome.json) · [8/97](7-8192-chrome-matrix/1-1/trace.json) | 8/100 | 4 |
| 7-8192-dawn-matrix | [1-1](7-8192-dawn-matrix/1-1/dawn.json) · [19/81](7-8192-dawn-matrix/1-1/trace.json) | 19/84 | 19 |

## Reproduce and verify

Follow the [setup and arm definitions](../README.md#reproduction).
Run one backend and round at a time without `--bounded`. For example,
the following commands measure the first 14B 4K Dawn round and regenerate
the archived table from the qualifying attempts.

```sh
arms=control,cache,reg4x16,reg4x16half
python3 bench/tiles/quiet.py artifacts/trace.json bench:long -- 14 4096 dawn matrix "$arms" 0
d=docs/evidence/long/register/repeat/14-4096-dawn-matrix
node bench/long/tuning-report.js --rounds \
  "$d/0-2/trace.json" "$d/0-2/dawn.json" \
  "$d/1-2/trace.json" "$d/1-2/dawn.json" \
  "$d/2-1/trace.json" "$d/2-1/dawn.json"
```

Save each trace and the matching timestamped backend JSON together
before the next command. Repeat for rounds 1 and 2, both engines and
capacities, and both sizes. Use `controls` at 4096 for the short inputs.
For WebLLM use `bench:long -- 7 4096 webllm` or `bench:long -- 7 8192 webllm`
under the same monitor. Each command includes all three warm requests.
Run `node --test tests/register.test.js` to reproduce the archived tables
and verify the WebLLM records.
