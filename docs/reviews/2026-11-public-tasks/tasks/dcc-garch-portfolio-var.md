# dcc-garch-portfolio-var

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/dcc-garch-portfolio-var)

**Contributor record** — Hanwen (Hudson) Xing (harvenstar).

## What the review observed

The grader accepted invalid volatility parameters and incorrect correlations, yet penalized a valid alternative bootstrap on its filtered historical simulation summaries.

## Changes to check

- The GARCH variance intercept is reported in squared percentage returns, while the task requests decimal-return units throughout. Reconcile the fit and output units and label the reported intercept accordingly.
- The current checks give little assurance about the fitted variance intercept or the time path of correlations. Verify the reported parameters and correlations against the fitted recursion, check that the correlation matrices are positive semidefinite, and reconcile portfolio volatility with daily VaR.
- A stationary bootstrap can follow the stated sampling law and seed yet produce a different filtered historical simulation estimate because draws are consumed in a different order. Document the draw order if exact reproducibility matters, or test the method with tolerances justified by its sampling uncertainty.
