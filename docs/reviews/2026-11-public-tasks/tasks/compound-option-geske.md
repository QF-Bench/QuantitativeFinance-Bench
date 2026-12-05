# compound-option-geske

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/compound-option-geske)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

Independent quadrature showed that the reference valued the opposite outer payoff for the put-on-put and disagreed with the chooser valuations. The grader gave full credit to incorrect prices and exercise thresholds.

## Changes to check

- The reference values the outer option on a put with the opposite exercise direction from the requested put-on-put. Check the outer payoff and valuation against an independent calculation, then refresh the affected prices and summary.
- The chooser reference applies the wrong maturity and transformation to the put component and misreports the underlying put. Verify the component prices, decision-time convention and how the chooser value changes with a later choice date.
- The Monte Carlo setup conflicts with the stated dividend treatment and path count. Specify one simulation contract, including the volatility estimator, then check that the implemented risk-neutral dynamics and sample size agree with it.
- Positive prices and self-reported parity or simulation checks do not establish valuation accuracy. Compare critical roots and prices with an independent valuation and derive parity, errors and summaries from the underlying results with appropriate sampling tolerances.
