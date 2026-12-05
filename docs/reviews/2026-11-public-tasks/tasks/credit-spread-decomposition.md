# credit-spread-decomposition

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/credit-spread-decomposition)

**Contributor record** — Wenqi Shi (wshi83).

## What the review observed

Independent regression and uncertainty estimates agreed with the reference across the rolling windows, yet incorrect spread components, test statistics and variance shares passed.

## Changes to check

- Validate the regression coefficients, HAC inference and covariance contributions for every rolling window. Recompute the membership and values of the low-fit dates from the same results.
