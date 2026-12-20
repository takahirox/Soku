# Initial browser comparison validation

## Source Issue

Refs #25, targeting `main`. Hosted CI remains pending.

## Changes

The [runner](../../../bench/compare/run.js) benchmarks four local browser
engines. The [latest report](../../benchmarks.md) and
[refresh procedure](../../comparing.md) cover series 1.

## Mandatory pre-merge validation

Measured head `ade9e44997427e49c90d1bf4352567a18400962a` contains the
runner and adapters. The follow-up adds the archive, model revision links
in the report, regression tests and guidance. The production source tree
`7cc0b27e3f41d0e1be52210e7f7e59b99ea4daaa` matches upstream `055135a`.
Local `main` at `1a91dd4` predates that revision. Check the scoped diff
against the assigned start `4aee3f9`, which has the same tree as `055135a`.

| Criterion | Command or inspection | Expected result | Actual result and evidence |
| --- | --- | --- | --- |
| AC1 | Root and nested installs, build, `node --test tests/compare.test.js`, `npm run test:compare` | Isolated, pinned local adapters and validated inputs | All four ran. Verified SHA-256 on 19 local files, including one shared GGUF. No inference requests. Demo still contains only app.js, index.html and style.css. |
| AC2 | `npm run bench:compare` on the reference Mac | Hardware WebGPU, balanced trials and at least one external comparison | [Raw data](2026-12-20T10-16-45.097Z.json) records Apple metal-3 with fallback false, GPU submissions on all 64 requests, eight warmups and 56 measured generations. All matched 42 or 225 input IDs and emitted 17 tokens. wllama offloaded 25/25 layers with zero cached prompt tokens. |
| AC3 | `npm run bench:report -- docs/evidence/compare/2026-12-20T10-16-45.097Z.json` and arithmetic tests | Same table from archived data, medians and ratios consistent | Reproduced byte for byte. Independently checked first-to-last rates, total times and ratios. Soku and wllama matched on both outputs. All four matched on counting. The two other formats gave different long responses. |
| AC4 | Inspect README, development flow, PR template and CI | Repeatable refresh and explicit skip policy | Links resolve. Guidance preserves historical evidence and Issue-specific hardware gates. The normal workflow needs no model download or GPU. |
| AC5 | `npm ci --ignore-scripts`, `npm run build`, `npm test`, `npm run test:smoke`, `git diff --check main...HEAD`, scoped diff and tracked file review | Local checks and hosted check pass, no production or downloaded assets | Local checks passed including 33 tests. No tracked model weights, dependencies, credentials or production changes. Hosted check still required on the PR head. |

## Remaining work

Record the final PR head and its hosted check status in the PR.

## Blockers

Hold merge on AC5 until the ordinary GitHub Actions `check` job passes
for that head. Recheck the run when it completes. The initial hardware
comparison is complete.

## Post-publication checks

None.
