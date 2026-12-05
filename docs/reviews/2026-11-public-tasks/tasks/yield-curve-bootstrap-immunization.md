# yield-curve-bootstrap-immunization

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/yield-curve-bootstrap-immunization)

**Contributor record** — Hanwen (Hudson) Xing (harvenstar).

## What the review observed

A Svensson fit with lower squared fitting errors was rejected solely on its parameter values. The grader also accepted risk measures that disagreed with the curve.

## Changes to check

- The reference combines spot-discounted cash-flow weights with yield-to-maturity scaling for modified duration. Define the interest-rate change the measure represents and verify it by repricing, or explicitly describe it as a summary measure.
- A permitted multistart yield-curve fit achieved a smaller pricing residual yet failed checks on individual fitted parameters. Verify parameter admissibility, the fitted curve and fit quality so that comparably good solutions are accepted.
- Reprice the bond cash flows to check duration, convexity, key-rate durations and stress results. Reconcile the portfolio sensitivities with its allocations while accepting alternative feasible long-only hedges.
