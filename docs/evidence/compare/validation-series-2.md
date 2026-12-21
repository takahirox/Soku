# Series 2 browser comparison validation

## Source Issue

Refs #27, targeting `main`. The required hosted check is outstanding.

## Changes

The [comparison](../../benchmarks.md) separates ID delivery, visible text,
full requests and native counters. The [protocol and findings](../../comparing.md)
cover the configuration choices and both runs. Series 1 evidence is intact.

## Mandatory pre-merge validation

Validated implementation and report head `6ccbbe09a7ed0beaf2ed4ef45bbbb80e70825e35`.
Both primary runs measured `fc239ef65397db5f7be431c0d431491217edac56`.
The follow-up changed only documentation, evidence paths and test assertions.
The production tree `7cc0b27e3f41d0e1be52210e7f7e59b99ea4daaa` matches
the assigned start `73be396` and upstream `716368f`. Local `main` at
`1a91dd4` predates both. Inspect the scoped change from the assigned start.

| Criterion | Command or inspection | Expected result | Actual result and evidence |
| --- | --- | --- | --- |
| AC1 | Inspect pinned APIs, run `npm run bench:compare -- --audit` and `--resident` | Evaluate offload, threads, FlashAttention, ONNX variants and residency | [Audit](../compare-controls/audit-2026-12-21T05-31-56.498Z.json) verified 25/25 GPU layers, no prompt reuse and matching GGUF IDs in six configurations. Selected eight threads with FlashAttention off. q4f16 echoed and stopped early, q4 passed. [Resident control](../compare-controls/resident-2026-12-21T05-33-46.512Z.json) changed median totals by at most 1.8%. |
| AC2 | `npm test` and `npm run test:compare` | Reject invalid counts, timing and fallback. Omit incomparable ratios. | 35 tests passed including the buffered-final-chunk regression and independent median and ratio checks. All four GPU adapters passed all three workloads. |
| AC3 | `npm run bench:compare` twice | Two local hardware runs with matching prompts and GGUF outputs | [First](2026-12-21T05-35-21.023Z.json) and [repeat](2026-12-21T05-36-12.737Z.json) each contain 48 warmups and 96 measured requests on Apple metal-3, eight per case, no inference network requests. All budgets and GGUF outputs matched. wllama timed ID delivery is unavailable. |
| AC4 | [Report reproduction command](../../comparing.md#run-on-the-reference-mac) and `git diff --exit-code -- docs/benchmarks.md` | Latest table regenerated exactly, earlier evidence retained | Byte-identical report from the repeat. Both new archives validate. Series 1 raw file unchanged. |
| AC5 | Locked root and nested installs with `--ignore-scripts`, `npm run build`, `npm test`, `npm run test:smoke`, `git diff --check main...HEAD` and scoped diff review | Local and hosted checks pass, only benchmark changes | Local checks passed. No production changes, model weights, dependencies or credentials added. Hosted CI remains unconfirmed. |

## Remaining work

Record the final PR head and its hosted check result in the PR.

## Blockers

Hold merge on AC5 until the GitHub Actions `check` job in Build, test and
deploy Pages succeeds on the reviewed head. Recheck when that run completes.

## Post-publication checks

None.
