# Development flow

Use English for repository guidance, Issues, pull requests (PRs), reviews,
and commit messages. Contributors and ProjectWeave follow the same steps.

## Define the Issue

Use the [task template](../.github/ISSUE_TEMPLATE/task.md). Describe the
intended outcome, what belongs in the change, and what stays out of scope.

- Give each mandatory pre-merge criterion an ID, a command or inspection the
  agent can perform, and an observable result. For example, check that each
  local Markdown link resolves to an existing file and any named heading.
- If a decision or evidence is essential and the agent cannot obtain it
  independently, specify exactly what is needed, who can supply it, why it
  matters before merge, and what response will resolve the dependency.
- List checks that require a published result separately. A pending required
  CI run still counts as a pre-merge check.

## Implement and validate

Start from `main` and keep the diff within the Issue's scope. Inspect the diff
and run the applicable checks. Write concise commits explaining what changed
and why, with a plain Issue reference such as `#12`.

For changes that may affect loading, memory use or inference performance,
[run the browser comparison](comparing.md) on the reference Mac when available.
Commit the new raw evidence and [latest table](benchmarks.md) or link a
relevant recorded run in the PR. Give the measured revision and explain any
differences from the PR head. Review regressions against the same series.

Non-performance changes need no refresh. If the Mac is unavailable, explain
the skipped comparison in the PR when relevant and preserve the last valid
table, date, revision and raw evidence. This routine skip alone does not
block merging or closing an Issue. Hardware evidence explicitly required by
the source Issue remains mandatory. Hosted CI runs the lightweight tests only.

## Open a pull request

Use the [PR template](../.github/pull_request_template.md) and target `main`.
Identify the head commit SHA. For each criterion, record the method, expected
result, actual result, and supporting evidence. Explain any failures, pending
checks, or checks you did not run.

| State | How to reference the Issue |
| --- | --- |
| Complete | Use `Closes #N` once the entire scope is delivered, every mandatory criterion passes, and all blockers are resolved. |
| Intentionally partial | Use `Refs #N`. Describe the delivered subset and list the work and criteria left on the open Issue. |
| Blocked | Use `Refs #N`. Record the blocker and [when to retry](review-guidelines.md#retry-blocked-work). Hold the merge. |

Mark the PR ready for review when the declared scope is implemented and
supported by evidence. Even for a partial PR, a failed, pending, or missing
required check for the delivered scope blocks merge. Update the Issue
reference if the PR's status changes.

## Review and merge

Follow the [review guidelines](review-guidelines.md). Address findings,
rerun affected checks, and refresh the evidence for each new head. Before
merging into `main`, confirm the current head is the approved commit, all
required checks for the agreed scope pass, and no blockers remain.

After a complete merge, confirm that the Issue closed. If it remains open,
close it with a link to the merged PR. After a partial merge, keep the Issue
open and record the remaining work there.

## Verify after publication

Publication-only checks do not delay merge or Issue closure. After the complete
PR merges and the Issue closes, run them against the published result when
available. Record the URL or revision, steps, and actual outcomes on the PR
or source Issue. Open a separate Issue for each defect and link it to that
record. Keep the original Issue closed.
