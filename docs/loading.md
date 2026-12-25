# Loader overlap experiment (#11)

## Predeclared protocol

Compare the serial loader at `e8da824a754be9c1fa7fc1a5d267431182145c42`
with A (background OPFS persistence), B (early device) and AB together.
Run all four in one interleaved session to detect interactions. Discard
one warmup per arm. Rotate arm order and reverse in the second half of
seven pairs. For each arm use the same Chrome profile and loopback
origin. Clear and check OPFS, click Load, stream the official Q4_0 file
over loopback, generate immediately and wait for commit. Reload and
repeat from the cache without transfer. Reload and select the same file.
Also alternate native baseline and B on that file in each round.

Require **at least 5% lower median and five of seven paired wins** against
baseline on last byte to Ready for A, cached click or manual change to
Ready for B. For AB require both improvements and independently eligible
components. Reject unexplained median Ready or time-to-first-token (TTFT)
regressions over 5% on other workloads, material memory/copy costs,
inference regressions or correctness/lifecycle failures. Missing evidence
blocks a decision. Retain the serial path for any unproven change.

## Reproduction

On a clean checkout with the [quickstart prerequisites](../README.md#quickstart),
Google Chrome, OPFS storage and a hardware WebGPU adapter, run the following.

```sh
npm ci --ignore-scripts
npm run build
npm run models -- q4_0 1.5b 3b
npm run test:loading
npm run bench:loading
```

The lifecycle suite covers all three sizes. The experiment explicitly selects
0.5B for the original paired workloads.

The [runner](../bench/loading/run.js) saves the warmup, paired observations
in execution order, fixed configuration and revision in
`artifacts/loading/raw.json`. The [summary](../bench/loading/report.js)
reports min, median, max, strict paired wins and percent change of medians
for each timing. A negative delta means faster. The shorter
`npm run bench:loading -- --trial` only exercises warmup.

The [private bundles](../bench/loading/build.js) instrument the same app,
loader and GPU modules. The [serial reference](../bench/loading/serial.js)
uses the original blocking write. [B](../bench/loading/early.js) starts
the normal high-performance connection when load begins. The page's
existing support probe runs before timing in all arms. B observes a
connection error immediately, cancels interruptible I/O and disposes of
unclaimed devices even when the read fails first. The regular loader
takes ownership only after parsing, validation and tokenizer creation.
Neither experimental code nor the [loopback server](../bench/loading/browser.js)
ships in the browser bundle.

The private page limits connections to its own origin. A no-store HTTP
response streams the real 428,730,208-byte file from disk. The full
SHA-256, GGUF, tokenizer, OPFS, repacking, upload, pipeline creation and
generation paths run each time they apply. Only first load may request
the file. No OS file or driver cache flush. The separate
`npm run test:download` uses the production CSP and real upstream transfer.

All timings are milliseconds. Browser Ready runs from the capture phase
of click or file change through the DOM update after GPU preparation.
The final progress callback marks receipt of the last byte before hashing.
Commit is measured from click through close (serial) or publication by
rename (A). Write measures persistence itself. I/O covers the reader,
including cache lookup, through the header check. Parse includes tokenizer
construction, upload includes repacking and yields, and setup includes
pipelines and GPU error checks. Overlapping durations cannot be summed.
Native timing starts at the shared loader call in one Node process.

An observer starts generation in the Ready microtask. TTFT starts at
generation entry. Total generation runs from Ready through the result
event or native return. Each run uses the same 42-token counting prompt,
greedy sampling and 16 new tokens. The sampler checks every logit for
finiteness. The harness checks the first three high-margin
[oracle](../tests/oracle.json) IDs (16, 11, 220), all prompt IDs, both
packed matvec dispatches and identical predictions within each runtime.

## Selection run

[Raw observations](evidence/loading/raw.json) and
[all phase statistics](evidence/loading/summary.json) come from
`8106b0a45ab474b4395053a9e162f26eb798d829`. The runner was an Apple M4 Max
on macOS 27.2.1, Chrome 159.0.8154.108 headless, Node 26.12.1 and
webgpu 0.6.2. Both adapters reported Apple Metal 3, non-fallback,
134,217,728-byte maximum binding. Chrome masked the device field.
The Q4_0 digest was
`7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.

Ready and last-byte columns give median [min, max] and wins out of seven.
Inference and commit columns give medians. The linked statistics include
their ranges and wins as well.

| First load | Click to Ready | Last byte to Ready | Write | Commit | Pending at Ready | TTFT | Total |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Serial | 967.8 [962.7, 982.9] | 846.0 [833.1, 853.3] | 372.3 | 654.9 | 0 | 117.4 | 181.2 |
| A | 613.6 [604.1, 617.7] 7 | 497.6 [475.5, 526.0] 7 | 613.6 | 886.0 | 7 | 114.1 | 180.0 |
| B | 958.0 [952.4, 969.4] 6 | 839.4 [825.7, 853.9] 5 | 371.3 | 653.5 | 0 | 117.9 | 182.9 |
| AB | 616.5 [561.2, 630.2] 7 | 489.2 [467.0, 511.5] 7 | 613.3 | 899.9 | 7 | 114.0 | 179.1 |

| Path | Arm | Ready | TTFT | Total |
| --- | --- | --- | ---: | ---: |
| Cached | Serial | 606.6 [590.0, 665.2] | 117.5 | 182.4 |
| Cached | A | 595.4 [585.6, 647.0] 5 | 117.9 | 182.5 |
| Cached | B | 593.6 [583.6, 661.2] 4 | 117.2 | 181.3 |
| Cached | AB | 589.4 [579.8, 652.8] 7 | 117.7 | 181.7 |
| Manual | Serial | 601.4 [546.8, 636.7] | 116.6 | 181.1 |
| Manual | A | 624.8 [542.0, 632.0] 3 | 116.0 | 180.8 |
| Manual | B | 602.5 [537.5, 629.6] 4 | 118.9 | 183.6 |
| Manual | AB | 619.0 [538.9, 631.9] 4 | 115.6 | 178.7 |
| Native | Serial | 389.7 [384.8, 395.9] | 112.3 | 174.3 |
| Native | B | 391.2 [382.7, 401.3] 4 | 110.0 | 173.5 |

**Adopt A.** Last byte to Ready fell 41.2% with seven wins. A's manual
median rose 3.9%, cached TTFT rose 0.34% and first-load TTFT fell 2.8%.
The main cost is later durability. The chunked write competed with GPU
setup and took 241.3 ms longer. It committed 260.9–281.7 ms after Ready,
after the entire short generation in all seven pairs. A user leaving
immediately can lose the opportunity for a cache hit on the next visit.

**Reject B and AB.** B saved 2.1% cached and cost 0.18% manual with
four wins each. Median serial cached adapter and device times were
only 0.7 and 1.0 ms. Native Ready rose 0.39%. AB saved 42.2% after
download but only 2.8% cached and cost 2.9% manual. B did not qualify
independently. A affects browser persistence only.

All arms kept the split layout, 422,782,464 weight bytes and 436,635,144
requested GPU bytes. Host memory estimate from code inspection excludes
browser internals, driver allocations and garbage collection. A keeps
the original download alive until the write finishes, adds no full JS
copy and submits at most one 8 MiB subarray at a time to OPFS. Even
if the browser snapshots that view, the extra concurrent payload during
upload is at most one chunk at the API boundary. The existing 15.75 MiB
repack scratch and Web Crypto input are unchanged. B holds an idle
device earlier without allocating weight buffers. These measurements
cover one machine and storage configuration.

## Integrated repeat

After moving A into the app and keeping the serial path in the harness,
the [second session](evidence/loading/integrated.json) on
`359d1616c888f3e9c1715716f2ad55dc19163603` independently met the same
gate. See the [repeat summary](evidence/loading/integrated-summary.json)
for full spreads, wins and phase timings. A won all seven last-byte
pairs again (845.1 to 499.4 ms, **40.9% lower**). Click to Ready went
from 969.1 to 619.7 ms. TTFT went from 115.6 to 113.1 ms and generation
from 180.5 to 179.3 ms. All seven writes were pending at Ready and
committed successfully (median 902.8 ms from click). Cached Ready moved
from 602.7 to 605.0 ms and manual from 598.7 to 594.5 ms. B again missed
both primary targets (+1.8% cached, +1.0% manual). AB improved the
last-byte median by 41.6% but saved only 1.2% cached and cost 0.8% manual.

The browser lifecycle suite passed on this hardware, including a stalled
writer across real navigation, cleanup and explicit retry. A short
response, wrong digest, cancellation and failed device request left no
live device or uploaded buffers. Injected permission, quota and truncated
write failures left inference available with no committed entry.
