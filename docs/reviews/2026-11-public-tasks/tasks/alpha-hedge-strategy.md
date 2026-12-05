# alpha-hedge-strategy

**November audit · Changes requested.** [Reviewed task files at `d2fc28b`](https://github.com/QF-Bench/QuantitativeFinance-Bench/tree/d2fc28b3492f2d73d192fa7eabadf150a19a62fb/tasks/alpha-hedge-strategy)

**Contributor record** — Ginkgo Gao (GinkgoGao).

## What the review observed

The review independently reproduced the strategy's daily returns and factor regression. The grader accepted a market exposure inconsistent with that regression.

## Changes to check

- The prescribed position weights exceed the stated per-position cap. Choose a consistent cap and weighting rule, then check that the instructions, reference portfolio and grader implement it.
- Signal aggregation, missing-data treatment and the first rebalance can change the return path. Specify these choices, including the rebalance calendar and how weights evolve between rebalances, or allow financially valid alternatives.
- The checks can accept materially different factor exposures. Recalculate exposure from an independently reconstructed return path and use labels and tolerances that distinguish economically different results.
