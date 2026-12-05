# polars-api-migration

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/polars-api-migration)

**Contributor record** — xDroid (owen8877).

## What the review observed

The full pipeline passed on the specified Polars version, while the pilot raised an indexing error and the grader accepted stale output from a failed run.

## Changes to check

- The supplied pilot is too small for several requested indexing operations. Run the entire exercise on a representative pilot, or specify how each operation should handle short groups.
- Require the submitted pipeline to finish successfully and produce fresh output for the run being graded. Exercise it on another input and reconcile the instructions with the checks the grader actually performs.
