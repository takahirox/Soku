# Short-prompt prefill validation

## Source Issue

Refs #29, targeting `main`. Hosted CI is outstanding.

## Changes

The shared [generation policy](../../../../src/model.js) selects the existing
32-row graph from 16 formatted IDs on capable Q4 devices. The
[decision and raw data](../../../prefill.md#short-prompt-decision-for-29)
cover startup costs, repeated generation and the smaller threshold tested
before adoption. The [Series 2 comparison](../../../benchmarks.md) retains
the previous protocol and pinned competitors.

## Mandatory pre-merge validation

Validated implementation head `2e49d19e88771a4ab91b109b4bc2a1d5ba8460e1`.
The verification and first comparison at
`aefe5dc6d32844092fe5c7858b9decfac04f3a96` used the same production tree
`1099bb767a4517b24c05e1ade2e9c14be791cb89`. The intervening commit added
three repeat lengths only. Later changes archive evidence and documentation.

| Criterion | Command or inspection | Expected result | Actual result and evidence |
| --- | --- | --- | --- |
| AC1 | `npm test`, `npm run test:prefill` | Check numerical agreement, boundary selection, fallback and cancellation | 36 unit tests passed. [Dawn GGUF](verify-prefill-gguf-native.json), [Dawn split](verify-prefill-split-native.json), [Chrome GGUF](verify-prefill-gguf-chrome.json) and [Chrome split](verify-prefill-split-chrome.json) passed. Maximum absolute logit error below 0.000042. High-margin decisions, greedy IDs, injected setup rollback, reset and counts passed. |
| AC2 | `npm run bench:prefill` with `-- --probe`, full sweep and `-- --repeat` | Seven alternating fresh and warm pairs, both runtimes and layouts, matching output | [Results and threshold decision](../../../prefill.md#selecting-a-threshold) on the M4 Max. The counting prompt used 594 dispatches and two submissions through first ID. The final policy avoids the eight-ID first-use completion regression on Dawn. |
| AC3 | `npm ci --ignore-scripts`, `npm run build`, `npm test`, `npm run models` and `npm run test:` with each suffix below | Preserve Q4, FP16, selection, decode, streaming and load behavior | Locked install, build, both digests and tests passed. See local checks below. |
| AC4 | `npm ci --ignore-scripts --prefix bench/compare`, `npm run bench:compare`, `npm run bench:report` | Refresh Series 2 on the same hardware with unchanged competitors | [Updated comparison](../../../benchmarks.md) and [analysis](../../../comparing.md#series-2-results) on Chrome 159.0.8154.108. All eight measured trials per engine and workload completed. GGUF outputs matched. |
| AC5 | Review scoped diff, `git diff --check main...HEAD`, inspect hosted `check` | Documentation current, clean diff, no secrets or weights, hosted check passes | Local checks passed. Hosted check pending. Local `main` at `1a91dd4` predates the assigned start `31682eb`, which has the same tree as upstream `7da3b66`. Reviewed the scoped diff from the assigned start separately. |

### Local checks

- `test:gpu` passed operator and causal checks. `test:layout` verified
  169 matrices in 173 shards and the original GGUF prefill.
- `test:real` passed Q4 and FP16 on Dawn and the production Chrome demo
  with Q4. It checked streaming, eight-byte greedy readbacks, interruption
  after one submission, reset, 35- and 225-ID tags and offline inference.
- `test:decode`, `test:q8` and `test:fusion` passed the GPU and CPU
  selection, seeded sampling, output projection and fused FFN checks.
- `test:smoke`, `test:loading` and `test:download` passed. The live
  one-click load took 40,493 ms including network transfer. Verified cache
  reuse took 711 ms with no transfer. Inference made zero requests.
  Corrupt cache rejection, cancellation and quota fallback passed.

## Remaining work

Record the final reviewed head and hosted check result on the PR.

## Blockers

Hold merge on AC5 until the Build, test and deploy Pages workflow's
`check` job passes on that head. The local worktree has no hosted run.
Recheck when the workflow completes.

## Post-publication checks

After merge and Issue closure, check the [deployed demo](https://takahirox.github.io/Soku/)
on hardware WebGPU. Record revision and adapter, first and cached loads,
short and long prompts, first and repeated TTFT, selected path, output,
streaming and stop/reset. File linked publication defects for failures.
