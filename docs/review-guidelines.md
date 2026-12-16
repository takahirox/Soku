# Review guidelines

## Check the current head

Read the source Issue and identify the scope the PR claims to deliver.
Record the reviewed head SHA and inspect its diff against `main`. Run or
inspect each applicable mandatory check and compare the result with the
Issue's expectation and the evidence for that SHA. For an external dependency,
verify that the requested decision or evidence came from the specified source.

Check the [Issue reference](development-flow.md#open-a-pull-request). A
complete PR must meet every mandatory criterion before using `Closes #N`.
For a partial PR, verify that `Refs #N` keeps the Issue open and that the PR
lists the remaining criteria. Leave [publication-only checks](development-flow.md#verify-after-publication)
until after the complete merge and Issue closure.

## Report findings

Block merge for a defect, missing required evidence, or an unmet requirement
within the agreed scope. Keep preferences and unrelated suggestions separate
and non-blocking. For each blocker, record the following on the PR.

- Identify the Issue number, requirement or criterion ID, and reviewed head SHA.
- Cite the affected file and line, failing check, or missing input. Include
  reproduction steps, expected and observed results, and the impact.
- Give a command or inspection to verify the correction and the result that
  would clear the blocker.

## Retry blocked work

When review, merge, or publication is blocked, record the step, head SHA,
reason, and precise condition for resuming on the PR or Issue. Name any
pending check or exact external input needed. Retry only after a relevant
change, such as a fix or the requested decision, or when the pending check
finishes. An unrelated commit alone does not resolve a blocker.

On retry, confirm the latest head, verify the finding again, rerun affected
checks, and confirm that other evidence still applies. Record the new results.
Approve only when the evidence supports the agreed scope and all blockers
are resolved. Follow the [merge and closure steps](development-flow.md#review-and-merge).
