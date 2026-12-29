### 3b · 4096 · chrome · screen · quiet

Revision `45ebbd08c5f954f20c4d6bdf0025836277c6e76b`. Outside GPU time exceeded 150 ms in 0/31 intervals.

| Input | Arm | GPU ms | GPU IDs/s | Paired GPU time Δ % (min…max) | TTFT ms | Decode IDs/s | Total ms | Last slab QKV / output / gate / down / attention ms | GPU bytes | Cancel / restart ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | main | 313.59 | 1632.71 | 0.00 (0.00…0.00) | — | — | — | 6.23 / 5.24 / 38.40 / 21.10 / 11.60 | 2309824200 | 74.41 / 38.71 |
| 512 | current | 313.72 | 1632.02 | 0.04 (-0.04…0.08) | — | — | — | 6.23 / 5.18 / 38.34 / 21.30 / 11.67 | 2309824200 | 74.39 / 38.80 |

### 3b · 4096 · dawn · screen · quiet

Revision `45ebbd08c5f954f20c4d6bdf0025836277c6e76b`. Outside GPU time exceeded 150 ms in 0/31 intervals.

| Input | Arm | GPU ms | GPU IDs/s | Paired GPU time Δ % (min…max) | TTFT ms | Decode IDs/s | Total ms | Last slab QKV / output / gate / down / attention ms | GPU bytes | Cancel / restart ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | main | 314.25 | 1629.30 | 0.00 (0.00…0.00) | — | — | — | 6.36 / 5.24 / 39.06 / 20.97 / 11.53 | 2309824200 | 74.84 / 40.17 |
| 512 | current | 314.44 | 1628.28 | 0.02 (-0.02…0.06) | — | — | — | 6.29 / 5.24 / 38.93 / 21.17 / 11.47 | 2309824200 | 74.70 / 40.32 |
