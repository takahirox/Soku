# Monitored timing retry for #70

The [measured source tree](README.md) matches `3edb661`. This rerun
attempted every combination in the [serial matrix](../../../long-context.md#reproduction)
on 2026-12-29. The results below preserve the original idle classification.
See the [balanced diagnostic trials](../paired/README.md) for the follow-up
under contention. [Series 3](../../../benchmarks.md) remains the baseline.

## Coverage

| Size | Soku 512 | Soku 4096 | Soku 8192 | Competitors at 4096 |
|---|---|---|---|---|
| 0.5B | Eligible with interference | No start | Outside matrix | Series 3 only |
| 1.5B | No start | No start | Outside matrix | Series 3 only |
| 3B | No start | Excluded | Outside matrix | Series 3 only |
| 7B | No start | Excluded | No start | wllama and WebLLM did not start |
| 14B | No start | Excluded twice | No start | wllama did not start |

For the competitor runs, the startup gate failed before inference.
This provides no new evidence of engine performance or memory limits.
The [earlier fixture checks](../../../long-context.md#timing-protocol)
still apply. WebLLM 0.2.89 lacks the matching 14B library, and neither
size has a verified compatible Transformers.js q4 or q4f16 fixture.
The 7B WebLLM weights use a different format. The previous diagnostic
records cannot supply timed comparison rows.

## Timing checks

The [report generator](../../../../bench/long/report.js) accepted the
0.5B Q4_0 512-token control. The trace had three over-limit intervals
after launch, at most two consecutive. The 1785.64 ms interval ended
during Chrome setup. A 1497.29 ms interval ending at 03:14:57.534 UTC
overlapped Chrome inference. Treat those figures as noisy and avoid
ranking the backends. Each backend generated the same 17 IDs per
workload in both warm rounds. Cold refers to local model loading and the
first request. Network transfer is separate. Warm rows average the two
requests, with GPU prefill timed separately. See the
[metric definitions](../../../long-context.md#timing-protocol).

Both engines used 64-row chunks and requested 438,845,376 GPU bytes.
Maximum sampled host memory was 1,140,233,432 bytes for Node RSS and
357,333,945 bytes for Chrome JS heap. Their scopes differ.

### Load and first request

| Model | Engine | Capacity | Load ms | Verify ms | Upload ms | Setup ms | First input | First TTFT ms | First total ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q4_0 | chrome | 512 | 6154.8 | 5652.3 | 35.2 | 371.5 | 42 | 24.7 | 89.0 |
| q4_0 | dawn | 512 | 743.3 | 285.7 | 41.2 | 365.2 | 42 | 39.3 | 101.3 |

### Repeated requests

| Model | Engine | Capacity | Input | Output | TTFT ms | GPU prefill ms | GPU IDs/s | Decode IDs/s | Total ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q4_0 | chrome | 512 | 42 | 17 | 12.2 | 9.1 | 4610.6 | 261.8 | 73.3 |
| q4_0 | chrome | 512 | 225 | 17 | 54.9 | 44.1 | 5101.4 | 154.4 | 158.5 |
| q4_0 | chrome | 512 | 480 | 17 | 125.2 | 100.3 | 4787.1 | 108.8 | 272.6 |
| q4_0 | dawn | 512 | 42 | 17 | 10.6 | 9.0 | 4644.0 | 279.5 | 67.9 |
| q4_0 | dawn | 512 | 225 | 17 | 47.8 | 44.0 | 5116.6 | 182.9 | 135.4 |
| q4_0 | dawn | 512 | 480 | 17 | 107.6 | 100.3 | 4787.1 | 122.5 | 238.3 |

## Activity and raw records

Each trace starts at the linked UTC time. A failed startup observation
ended after 30 two-second samples without three consecutive intervals
at or below 150 ms of outside GPU time. The monitor did not launch
those benchmarks. For each launched session, sampling continued through exit.
The last two numeric columns count over-limit samples and the longest
consecutive streak after startup. Three consecutive over-limit samples
exclude the entire session. All completed entries include `completedAt`.
All had clear thermal and performance checks at both ends.

The two 14B sessions and the 7B session at 4096 completed the cold
request and both rounds. Even when the first engine ran quietly, the
full trace governed both engines. No intervals were removed.

The final attempt isolated 7B Dawn at 4096. Outside GPU time was
1839.68–2029.02 ms per interval across all 30 startup samples.

| Model | Capacity | Engine | Trace | Samples | Above limit after start | Longest streak | Result |
|---|---:|---|---|---:|---:|---:|---|
| 0.5B | 512 | dawn + chrome | [01:59:02](startup-1.json) | 30 | — | — | No start |
| 0.5B | 512 | dawn + chrome | [02:01:37](activity-0.5-512.json) | 30 | — | — | No start |
| 7B | 4096 | dawn + chrome | [02:06:06](activity-7-4096.json) | 30 | — | — | No start |
| 14B | 4096 | [chrome](long-14-4096-chrome.json) · [dawn](long-14-4096-dawn.json) | [02:16:11](activity-14-4096.json) | 481 | 421 | 160 | Excluded |
| 7B | 4096 | [chrome](retry-7-4096-chrome.json) · [dawn](retry-7-4096-dawn.json) | [02:48:52](retry-7-4096.json) | 175 | 17 | 6 | Excluded |
| 14B | 4096 | [chrome](retry-14-4096-chrome.json) · [dawn](retry-14-4096-dawn.json) | [02:54:51](retry-14-4096.json) | 437 | 333 | 165 | Excluded |
| 14B | 4096 | competitors | [03:09:46](engines-14.json) | 30 | — | — | No start |
| 7B | 4096 | competitors | [03:10:48](engines-7.json) | 30 | — | — | No start |
| 7B | 512 | dawn + chrome | [03:11:49](activity-7-512.json) | 30 | — | — | No start |
| 14B | 512 | dawn + chrome | [03:12:51](activity-14-512.json) | 30 | — | — | No start |
| 0.5B | 512 | [chrome](retry-0.5-512-chrome.json) · [dawn](retry-0.5-512-dawn.json) | [03:13:52](retry-0.5-512.json) | 34 | 3 | 2 | Eligible |
| 0.5B | 4096 | dawn + chrome | [03:15:01](activity-0.5-4096.json) | 30 | — | — | No start |
| 1.5B | 512 | dawn + chrome | [03:16:03](retry-1.5-512.json) | 30 | — | — | No start |
| 1.5B | 4096 | dawn + chrome | [03:17:04](activity-1.5-4096.json) | 30 | — | — | No start |
| 3B | 512 | dawn + chrome | [03:18:06](retry-3-512.json) | 30 | — | — | No start |
| 3B | 4096 | [chrome](activity-3-4096-chrome.json) · [dawn](activity-3-4096-dawn.json) | [03:19:07](activity-3-4096.json) | 123 | 95 | 80 | Excluded |
| 7B | 8192 | dawn + chrome | [03:23:18](activity-7-8192.json) | 30 | — | — | No start |
| 14B | 8192 | dawn + chrome | [03:24:20](activity-14-8192.json) | 30 | — | — | No start |
| 7B | 4096 | dawn | [03:46:15](solo-7-dawn.json) | 30 | — | — | No start |

## Recheck eligibility

From the repository root, pass each trace and only its linked raw
records together. For example, these commands reproduce the control
and the 7B exclusion.

```sh
d=docs/evidence/long/3edb661
node bench/long/report.js "$d/retry-0.5-512.json" "$d/retry-0.5-512-chrome.json" "$d/retry-0.5-512-dawn.json"
node bench/long/report.js "$d/retry-7-4096.json" "$d/retry-7-4096-chrome.json" "$d/retry-7-4096-dawn.json"
```

## Historical measurements under contention

The diagnostic path recovers the completed [7B](retry-7-4096.md),
[14B](activity-14-4096.md) and [14B retry](retry-14-4096.md) observations.
It counts all trace intervals including startup. The eligibility table
above counts over-limit intervals only after startup. These older sessions
loaded each engine once, checked prompt IDs in the runner and saved the
expected hashes. They cannot establish independent baseline variability.
At 3840 + 128, Dawn 14B total times ranged from 95.4 to 107.6 seconds in
the first session and 43.6 to 46.8 seconds in the retry. Neither session
supports a speedup claim.

```sh
d=docs/evidence/long/3edb661
for size in 7 14; do
  node bench/long/report.js --diagnostic "$d/retry-$size-4096.json" "$d"/retry-$size-4096-*.json
done
node bench/long/report.js --diagnostic "$d/activity-14-4096.json" "$d"/long-14-4096-*.json
```

Under [the updated guidance](https://github.com/takahirox/Soku/issues/70#issuecomment-8172319688),
use monitored paired diagnostics when idle qualification is unavailable.
Retry incomplete blocks or invalid observations after correcting their
cause. A quieter interval is useful for a future qualified comparison.
