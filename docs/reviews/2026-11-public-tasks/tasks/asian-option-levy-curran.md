# asian-option-levy-curran

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/asian-option-levy-curran)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

Independent discrete-monitoring calculations exposed discrepancies in the geometric-average price and the number of observations. The grader accepted a price surface that disagreed with the independent valuations.

## Changes to check

- The geometric Asian pricing formula applies an extra volatility shift to the normal arguments. Recheck the closed form against the lognormal moments and the European option limit with one observation.
- The reference treats the stated number of monitoring observations as an annual frequency at some maturities. Align the analytic prices, simulation dates and reported counts with the monitoring schedule in the instructions.
- The instructions and reference describe different approximations for Curran pricing, and neither correctly implements conditioning on the geometric average. Specify the intended approximation and verify its prices against an independent benchmark across the monitoring schedules.
- Recompute the deterministic geometric, Lévy and Curran prices for the stated contracts, and check that the grid and summaries use those contracts. Allow for sampling uncertainty when comparing Monte Carlo arithmetic prices with analytic bounds.
