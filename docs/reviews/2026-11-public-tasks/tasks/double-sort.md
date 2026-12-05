# double-sort

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/double-sort)

**Contributor record** — Mingjun Sun.

## What the review observed

Using the reference's sorting convention, the reviewer reproduced the monthly returns from the full input panel. The grader accepted that portfolio and rejected an incorrect return. Reproducing the grouping required details missing from the instructions.

## Changes to check

- The instructions omit the required size of the dependent-sort grid and how to allocate observations at boundaries or ties. Specify the number of groups in each sort, the ranking rule and the identifier tie-break.
