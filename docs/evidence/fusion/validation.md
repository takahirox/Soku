# FFN fusion validation record

## Source Issue

Refs #23, targeting `main`. Hold merge pending hosted CI.

## Changes

Use a single shared WebGPU kernel for one-row Q4 gate, up and SwiGLU.
Keep the original fallback, weight layouts, FP16 and batch graph.
The [report](../../fusion.md) describes the kernel, controls and decision.

## Mandatory pre-merge validation

The regression suite and integrated benchmarks ran at
`a4b9a101a609d6450fd0c800de2696115fa81ad3`. The only source change
since that run snapshots and checks dispatch counts in the fusion runner.
`npm run test:fusion` passed again at
`6f0e8b638d15caa8becab48f5159db6b7fbf4f89` on Chrome and native Dawn.
The digest below covers this corrected source.

```sh
git ls-files --stage src scripts web tests bench .nvmrc .github/workflows package.json package-lock.json |
  shasum -a 256 -c docs/evidence/fusion/source.sha256
```

| Criterion | Command or inspection | Expected result | Actual result and evidence |
| --- | --- | --- | --- |
| AC1 | `npm run test:fusion` and binding inspection | All 4,864 rows within tolerance, atomic fallback, no separate intermediate vectors | Both layouts passed. One normalized input, two weights and one activation binding. Late setup failure restored 297 dispatches, successful fusion used 249. See [native](integrated/verify-fusion-native.json) and [Chrome](integrated/verify-fusion-chrome.json). |
| AC2 | [Install, build and regression commands](../../fusion.md#reproduction) | Both verified models, finite logits, matching selection, streaming, reset and cache behavior | See [local checks](checks.txt). The 16-token Chrome integration counted 13,865 WebGPU calls. The 57 native one-row passes dispatched 1,368 fused Q4 kernels. FP16 used 1,368 standalone SwiGLU calls. The 225-ID prefill retained 192 standalone SwiGLU dispatches. |
| AC3 | `npm run bench:fusion` and `npm run bench:fusion -- --integrated` | Warmup and seven interleaved hardware pairs per fixture and layout in both runtimes | [Measurements and raw trials](../../fusion.md#hardware-results) include the GGUF matched control. Identical 17-token sequences, 16 intervals, one submission per decode step. Recomputed trial medians, extrema and wins from the raw records. |
| AC4 | Check default selection and repeat with `--integrated` | Practical benefit with safe fallback and no material unexplained regressions | [Decision](../../fusion.md#decision) covers consistent isolated wins, improved Dawn and GGUF decode and mixed Chrome split results. Repeated through default setup on both runtimes. |
| AC5 | Check docs, scoped diff, `git diff --check main...HEAD`, `git ls-files '*.gguf*'` and hosted CI | Clean changes, no assets or secrets, hosted `check` passes | Local diff checks passed. No tracked model files, checkpoint changes, secrets or cache changes. Hosted CI passed on the previously reviewed `e496e41` and needs confirmation on the updated PR head. |

The new check reproduced the long-prompt overcount before the fix.
After oracle replay and seeded generation, all 28 saved dispatch totals
equaled `prefillDispatches + (predictions - 1) * dispatchesPerDecode`.
For both runtimes and layouts, the 225-ID prompt used 2,352 prefill
dispatches and 16 decode steps. Fusion used 6,336 dispatches in total,
including 384 fused FFN calls. Unfused, matched (GGUF) and injected
failure runs used 7,104 each. Per-kernel counts matched all seven
integrated benchmark rounds, using unfused as the failure control.
Greedy, seeded and oracle replay IDs matched the previous reports.

The worktree started at `e527fc25f295379091a90fb6f60ea4de3be4bf4a`
with the same tree as `74406cc`. Local `main` at `1a91dd4` predates
the upstream greedy and Q8 work. The scoped diff was also inspected
against the assigned start.

All 13 local commands in the regression sequence exited zero, including
28 unit tests. The largest absolute fused activation error was 1.20e-6
or less against independent FP32 calculations and 1.50e-7 or less
against unfused GPU results. The largest fused logit difference against
the original graph was 3.30e-5 or less. Greedy and seeded sequences
matched their controls. All high-margin oracle IDs matched. At long
prefix step 15 every arm chose 476 versus llama.cpp's 13, the same
[previously observed difference](../../decode.md) at margin 0.0177155.
The replay supplied the oracle prefix again for subsequent comparisons.
The browser tests covered streaming, stop, reset, offline generation,
cache retry and device cleanup.

## Remaining work

Refresh the validation record against the PR head and confirm hosted CI.

## Blockers

For #23 AC5, the local head has no hosted PR check. After PR #24 is updated,
verify that the `check` job of [ci.yml](../../../.github/workflows/ci.yml)
passed on the reviewed SHA. Keep the Issue open until that evidence is
available and all criteria pass.

## Post-publication checks

After merge and closure, test the [deployed demo](https://takahirox.github.io/Soku/)
on hardware WebGPU. Record the revision, adapter, one-click and cached
loads, greedy IDs, fused counts, TTFT, decode throughput, streaming,
stop/reset and runtime errors on the Issue or PR. File linked Issues
for publication defects.
