# standard-var-methods

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/standard-var-methods)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

The instructions give a horizon-scaling rule for VaR but leave the ten-day expected-shortfall convention unspecified. The grader accepted materially incorrect ten-day expected-shortfall estimates.

## Changes to check

- Several expected-shortfall estimates and the ten-day historical VaR lack an independent numerical check. Recompute the requested methods and horizons from the data and reconcile the summaries and backtest statistics.
- The instructions request ten-day expected shortfall but specify horizon scaling only for parametric VaR. State the intended scaling approximation, empirical quantile and weighted-tail conventions, and how the EWMA calculation treats the mean.
