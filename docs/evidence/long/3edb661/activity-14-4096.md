## 14B at 4096 capacity — diagnostic under contention

Excluded from qualified comparisons. Measured at `64964216ed565b099075235f955ecf9aa2c35279`.
Outside GPU time was 11.02–2087.91 ms per interval, with 447/481 above 150 ms.
Thermal or performance warnings or unclear readings occurred at 0/4 endpoints.

Historical single loads. Warm pairs show forward / reverse requests. Prompt IDs were checked at runtime only.

### Serial load order and conditions

| Block | Slot | Start UTC | Above 150 ms | Mean outside ms | Thermal start / end | Requested GPU bytes | Host sample bytes |
|---:|---|---|---:|---:|---|---:|---:|
| — | dawn | 02:17:24 | 236/248 | 1334.1 | clear / clear | 10133040576 | 9799178200 |
| — | chrome | 02:25:50 | 185/198 | 344.7 | clear / clear | 10133040576 | 607222170 |

### Local load and first request (42 + 17)

| Engine | Load ms | Verify ms | Upload ms | Setup ms | First TTFT ms | First total ms |
|---|---:|---:|---:|---:|---:|---:|
| dawn | 13036.3 | 6432.7 | 613.1 | 6499.0 | 381.3 | 855.9 |
| chrome | 110736.4 | 104308.6 | 507.1 | 6274.3 | 321.0 | 790.6 |

### Warm requests

| Engine | Input | Output | TTFT ms | GPU prefill ms | GPU IDs/s | Decode IDs/s | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| dawn | 42 | 17 | 271.2 / 374.1 | 464.1 | 90.5 | 31.7 / 25.8 | 775.7 / 993.1 |
| dawn | 225 | 17 | 1247.7 / 2003.2 | 1877.2 | 119.9 | 30.5 / 26.1 | 1773.0 / 2616.3 |
| dawn | 480 | 17 | 2491.6 / 3682.1 | 3657.1 | 131.3 | 23.2 / 23.8 | 3182.3 / 4355.6 |
| dawn | 512 | 128 | 2706.8 / 3869.7 | 3697.7 | 138.5 | 22.5 / 19.8 | 8353.0 / 10299.9 |
| dawn | 1024 | 128 | 9499.4 / 7260.1 | 7061.4 | 145.0 | 5.7 / 18.8 | 31948.2 / 14019.8 |
| dawn | 2048 | 128 | 18138.2 / 29311.1 | 15588.5 | 131.4 | 4.1 / 7.9 | 49487.8 / 45399.2 |
| dawn | 3840 | 128 | 51182.6 / 65631.4 | 32816.1 | 117.0 | 2.9 / 3.0 | 95422.4 / 107591.0 |
| chrome | 42 | 17 | 272.4 / 340.6 | 360.1 | 116.6 | 33.9 / 30.7 | 744.5 / 861.4 |
| chrome | 225 | 17 | 1252.0 / 1540.6 | 1624.4 | 138.5 | 30.4 / 28.3 | 1777.6 / 2106.2 |
| chrome | 480 | 17 | 2495.7 / 3269.3 | 3098.5 | 154.9 | 26.9 / 25.3 | 3091.4 / 3901.2 |
| chrome | 512 | 128 | 2669.8 / 3292.1 | 3277.4 | 156.2 | 25.7 / 23.9 | 7606.1 / 8604.8 |
| chrome | 1024 | 128 | 5596.4 / 6069.6 | 6905.5 | 148.3 | 20.6 / 19.9 | 11747.5 / 12440.8 |
| chrome | 2048 | 128 | 12558.5 / 12283.1 | 15189.7 | 134.8 | 15.0 / 15.0 | 21025.0 / 20744.6 |
| chrome | 3840 | 128 | 27421.2 / 26725.3 | 32704.6 | 117.4 | 10.2 / 10.2 | 39919.0 / 39212.8 |
