# Working on Soku

Contributors and ProjectWeave follow the [development flow](docs/development-flow.md)
and [review guidelines](docs/review-guidelines.md). Use English for repository
guidance, Issues, pull requests (PRs), reviews, and commit messages.

- Work from the source Issue, target `main`, and record validation results for
  the current PR head.
- Use `Closes #N` only for complete work that meets all mandatory pre-merge
  criteria and has no blockers. Use `Refs #N` for partial or blocked work
  and explain what remains.
- [Retry blocked work](docs/review-guidelines.md#retry-blocked-work) when the
  relevant condition changes or a pending check finishes.
- Run publication-only checks after the complete PR merges and the Issue closes.
