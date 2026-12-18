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
