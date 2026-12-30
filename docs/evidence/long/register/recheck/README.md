# Monitored retries for #75

The measured GitWeave checkpoint `7fc2220831eec611045a7b1d397e0783a2dddbb1`
and PR head `54e8859409d8626fa48c90bd38279ef78a0a8074` have the same Git
tree (`a776a16a40894fc02c58b09b8219afca538c3896`). The new records use
the [original reference environment](../README.md#experiment). The
timestamp, verified weights, input hashes, start and end thermal readings
are in each backend record. All activity links open complete traces.

## Reading the results

The first number in a folder name such as `0-1` is the round (forward,
reverse or rotated, numbered from zero). The second is the attempt, starting
at one for this checkpoint. We ran one backend at a time, without
`--bounded`, following the [retry protocol](../README.md#reproduction).
Each rejected run keeps its original trace and measurements. The monitor's
`excluded` flag describes a diagnostic **start**. The final decision
also checks activity after launch, coverage and thermal records.

The activity column counts two-second samples above 150 ms over all
samples, then separately over the samples after the three consecutive
quiet intervals that triggered launch. A streak of three high samples
after launch excludes the entire round. Session links open tables for
complete sets of three qualifying rounds. For example, from the repo root
regenerate the 3B Dawn table with

```sh
d=docs/evidence/long/register/recheck/3-4096-dawn-controls
node bench/long/tuning-report.js --rounds \
  "$d/0-1/trace.json" "$d/0-1/dawn.json" \
  "$d/1-1/trace.json" "$d/1-1/dawn.json" \
  "$d/2-1/trace.json" "$d/2-1/dawn.json"
```

## Sessions

| Session | Round and attempt | Outside activity | Record | Result |
|---|---|---|---|---|
| 14-4096-chrome-matrix | 0-1 | [50/135](14-4096-chrome-matrix/0-1/trace.json) (50/132 after launch) | [chrome](14-4096-chrome-matrix/0-1/chrome.json) | excluded |
|  | 0-2 | [169/173](14-4096-chrome-matrix/0-2/trace.json) (169/170 after launch) | [chrome](14-4096-chrome-matrix/0-2/chrome.json) | excluded |
| 14-4096-dawn-matrix | 0-1 | [14/81](14-4096-dawn-matrix/0-1/trace.json) (14/78 after launch) | [dawn](14-4096-dawn-matrix/0-1/dawn.json) | excluded |
|  | 0-2 | [17/77](14-4096-dawn-matrix/0-2/trace.json) (17/74 after launch) | [dawn](14-4096-dawn-matrix/0-2/dawn.json) | excluded |
| 14-8192-dawn-matrix | 0-1 | [129/175](14-8192-dawn-matrix/0-1/trace.json) (127/170 after launch) | [dawn](14-8192-dawn-matrix/0-1/dawn.json) | excluded |
|  | 0-2 | [315/329](14-8192-dawn-matrix/0-2/trace.json) (184/193 after launch) | [dawn](14-8192-dawn-matrix/0-2/dawn.json) | excluded |
| [3-4096-chrome-controls](3-4096-chrome-controls/table.md) | 0-1 | [1/34](3-4096-chrome-controls/0-1/trace.json) (1/31 after launch) | [chrome](3-4096-chrome-controls/0-1/chrome.json) | qualified |
|  | 1-1 | [4/33](3-4096-chrome-controls/1-1/trace.json) (4/30 after launch) | [chrome](3-4096-chrome-controls/1-1/chrome.json) | qualified |
|  | 2-1 | [5/35](3-4096-chrome-controls/2-1/trace.json) (4/30 after launch) | [chrome](3-4096-chrome-controls/2-1/chrome.json) | qualified |
| [3-4096-dawn-controls](3-4096-dawn-controls/table.md) | 0-1 | [3/20](3-4096-dawn-controls/0-1/trace.json) (3/17 after launch) | [dawn](3-4096-dawn-controls/0-1/dawn.json) | qualified |
|  | 1-1 | [30/52](3-4096-dawn-controls/1-1/trace.json) (0/17 after launch) | [dawn](3-4096-dawn-controls/1-1/dawn.json) | qualified |
|  | 2-1 | [25/49](3-4096-dawn-controls/2-1/trace.json) (2/17 after launch) | [dawn](3-4096-dawn-controls/2-1/dawn.json) | qualified |

## Availability checks

These one-minute checks used the same `quiet.py` GPU counters and
two-second deltas with no benchmark running. They track availability
between attempts, independently of the actual launch and timing gates.
The links include start and end thermal records. All checks were on
AC power with no thermal or performance warnings.

| Start (UTC) | Above 150 ms | Outside GPU ms (min…max) | Three consecutive quiet samples |
|---|---:|---:|---|
| [2026-12-30 14:03:08](preflight-20261230-140308.json) | 5/30 | 37.40…338.99 | Yes |
| [2026-12-30 14:48:59](preflight-20261230-144859.json) | 30/30 | 1831.88…1964.95 | No |
| [2026-12-30 15:00:06](preflight-20261230-150006.json) | 0/30 | 56.95…92.82 | Yes |
| [2026-12-30 15:37:16](preflight-20261230-153716.json) | 30/30 | 1024.32…1293.84 | No |
| [2026-12-30 15:53:18](preflight-20261230-155318.json) | 28/30 | 75.31…1756.58 | No |
| [2026-12-30 15:57:23](preflight-20261230-155723.json) | 30/30 | 998.52…1349.82 | No |
