# etf-cross-asset-lead-lag

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/etf-cross-asset-lead-lag)

**Contributor record** — Xin (Shane) Lan (xinlan-technology).

## What the review observed

Independent calculations checked the lag matrices and regression fits, but the grader accepted incorrect first-lag results throughout the output.

## Changes to check

- Selecting the largest correlation across dependent lags changes the interpretation of the nominal two-sided Fisher test. Label the result as a screening heuristic or calibrate its significance using a null model that accounts for both time dependence and lag selection.
- A majority of retained signs is a descriptive measure and does not establish predictive persistence. Define its denominator and present the residual and raw sign counts so readers can interpret the comparison.
- The current checks cover only part of the requested lag matrices and market-model estimates. Reconstruct the lagged correlations and regressions from the input returns and reconcile each pair and its summary.
