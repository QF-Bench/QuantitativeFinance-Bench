# smith-tail-index

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/smith-tail-index)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

Independent curvature calculations agreed with the reference standard errors, yet the grader also accepted incorrect uncertainty estimates.

## Changes to check

- Check likelihood support and derive uncertainty estimates from the fitted model. Recalculate both sets of confidence intervals, the comparison summary and the selected threshold from the submitted tables.
