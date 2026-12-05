# bs-greeks-pde

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/bs-greeks-pde)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

Independent finite differences verified the reference Greeks across the surface, yet the grader also accepted incorrect theta and rho values.

## Changes to check

- Gamma need not peak exactly at the at-the-money point across the task's moneyness grid. Qualify the assertion and compare the reported maximum for each maturity with the theoretical and grid maxima.
- Compute the Greeks independently and recalculate the PDE and parity residuals from the submitted surface. Use those residuals to verify each summary.
