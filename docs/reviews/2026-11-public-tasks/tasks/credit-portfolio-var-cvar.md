# credit-portfolio-var-cvar

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/credit-portfolio-var-cvar)

**Contributor record** — Jacqueline J. PANG (pangjacque).

## What the review observed

The review independently simulated portfolio losses and calculated the granularity adjustment, while the grader accepted incorrect concentration indices on the same task version.

## Changes to check

- The reference omits a derivative term from the stated Gordy granularity adjustment. Verify the adjustment for the chosen conditional loss model and replace the fixed magnitude bound with a check against that calculation.
- Total allocations and rankings alone cannot establish that individual exposures, concentration and loss contributions are correct. Reconcile weights and concentration with the supplied exposures and compare contributions with the simulated losses using appropriate sampling uncertainty.
