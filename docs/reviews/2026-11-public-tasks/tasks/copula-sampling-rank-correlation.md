# copula-sampling-rank-correlation

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/copula-sampling-rank-correlation)

**Contributor record** — Polak collection (individual author unverified).

## What the review observed

The grader accepted a sample with no variation and tail statistics that did not reflect the dependence model. Independent calculations also showed the difference between finite-threshold joint exceedance and asymptotic tail dependence.

## Changes to check

- Check that the simulated copula samples have approximately uniform margins and the requested rank dependence. Verify the reported tail coefficients at each threshold using tolerances that reflect sampling variability.
- The Frank copula flag describes dependence at a finite threshold, while its name suggests a property in the asymptotic limit. Label the flag as a finite-threshold diagnostic and distinguish it from asymptotic tail independence.
