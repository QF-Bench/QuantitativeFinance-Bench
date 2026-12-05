# implied-vol-approximations

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/implied-vol-approximations)

**Contributor record** — Individual author unverified (imported by Zhikang Dong).

## What the review observed

The grader accepted incorrect prices and volatility estimates, and correcting the at-the-money limit alone did not establish the formula away from the money.

## Changes to check

- The Corrado–Miller/Hallerbach approximation has an incorrect at-the-money limit. Identify the intended published variant and check both its limit and its behavior away from the money before updating the reference.
- The grader can accept row-level option prices and approximation estimates that contradict the summary. Recompute the quantities for every required grid point and verify that undefined values, errors, and summary statistics follow the declared method.
- The approximation names alone do not uniquely identify their equations, normalizations, or valid domains. Cite the intended equations and state how to handle at-the-money inputs, numerical roundoff, and nonfinite estimates in the summary.
