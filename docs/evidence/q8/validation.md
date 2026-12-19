# Q8 validation record

## Source Issue

Refs #21, targeting `main`. Hold merge pending hosted CI.

## Changes

Use four signed bytes per word in each of the five Q8 output projections.
Keep original GGUF bytes and the scalar fallback. Retain the aligned
layout in the [experiment](../../q8.md) only.

## Mandatory pre-merge validation

Validated source head `429f8c51813087cc954ea31f557242bd750aec0c`.
The evidence follow-up changes documentation only. Verify the source
digest from a clean checkout and refresh the checks for the PR head.

```sh
git ls-files --stage src scripts web tests bench .nvmrc .github/workflows package.json package-lock.json |
  shasum -a 256 -c docs/evidence/q8/source.sha256
```

| Criterion | Command or inspection | Expected result | Actual result and evidence |
| --- | --- | --- | --- |
| AC1 | `npm run test:q8` | Lossless packing and exact unpack, bounded matvec and full-logit error, correct selection | All five shards passed. Maximum matvec error 2.07e-7 against independent arithmetic and 1.49e-7 against scalar. Maximum logit delta 7.63e-6. Greedy and seeded streams matched. See [Dawn](integrated/verify-q8-native.json) and [Chrome](integrated/verify-q8-chrome.json). |
| AC2 | [Install through loading commands](../../q8.md#reproduction) | Both builds, verified checkpoints, CPU, GPU, Chrome and lifecycle checks pass | All passed, including 26 lightweight tests, both Q4 layouts, FP16, serial and batch, default and fallback, stop/reset and zero inference requests. See [check excerpts](checks.txt). |
| AC3 | `npm run bench:q8` and raw record inspection | Hardware, seven pairs per case, matching workloads, measured costs and variation | See [paired results](../../q8.md) and raw [Chrome](integrated/q8-chrome.json) and [Dawn](integrated/q8-native.json) data. |
| AC4 | Compare A/B/C and repeat the integrated default | Repeatable practical benefit without material regressions | B uses the shared production setup. The runner checks group counts for every shard to detect fallback. See the [decision](../../q8.md#integrated-decision). |
| AC5 | Inspect changes, `git diff --check main...HEAD`, `git ls-files '*.gguf*'`, verify hosted check | Clean scoped diff and CI success | Local diff check passed. No tracked weights, credentials, changed checkpoint or cache format. Hosted check unavailable on the local worktree. |

The local `main` ref was at `1a91dd4`, so the comparison included
earlier #19 changes. The assigned start `d02b45d` had the same tree as
`e59f0b8`. The node diff was reviewed against that start separately.

Both selectors agreed on every replay. At the 15th long-prompt prefix
all three arms chose 476 versus llama.cpp's 13, margin 0.0177155.
This [existing difference](../../decode.md) is below the one-logit
oracle cutoff and independent of Q8 layout. All higher-margin IDs
matched. The additional Chrome cache check used the loading harness's
loopback stream of the pinned file, followed by reload and OPFS reuse.
Both runs generated identical 16-token streams, with zero model requests
on reuse. Upstream CDN behavior was outside that check.

## Remaining work

Confirm hosted CI on the reviewed PR head and refresh the evidence if
the source digest changes.

## Blockers

For #21 AC5 the local head has no PR check run. Once a PR exists, verify
that the `check` job in [ci.yml](../../../.github/workflows/ci.yml)
passed on the reviewed SHA. A local pass alone leaves this blocker open.

## Post-publication checks

After merge and Issue closure, verify the [deployed demo](https://takahirox.github.io/Soku/)
on hardware WebGPU at the deployed revision. Confirm one-click and cache
loads, greedy streaming, stop/reset, TTFT and decode speed. Inspect
`matvec.q8_0` dispatch sizes (four 4,096-group shards and one 2,608-group
tail per prediction). Record adapter, revision and results on the Issue
or PR and link any publication defects.
