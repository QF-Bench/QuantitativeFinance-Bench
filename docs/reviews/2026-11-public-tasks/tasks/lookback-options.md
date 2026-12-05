# lookback-options

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/lookback-options)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

Numerical integration confirmed the continuous-monitoring prices, while all daily-monitored simulation comparisons fell outside the stated sampling-error band.

## Changes to check

- Daily monitoring can introduce a pricing bias that increasing the number of Monte Carlo paths will not remove. State the monitoring convention and allow the comparison to show that bias, or validate an estimator for continuous monitoring.
- Check the analytical prices across the full option grid. Recalculate the reported differences from those prices and assess the Monte Carlo uncertainty under the stated monitoring method.
